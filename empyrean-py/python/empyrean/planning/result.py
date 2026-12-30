"""Observation-planning configuration and result types.

Mirrors the Rust wrapper's ``empyrean::PlanningConfig`` /
``empyrean::PlanResult`` field-for-field. ``PlanningConfig()`` defaults
match ``PlanningConfig::default()`` on the Rust side, so a
default-constructed config round-trips through the C ABI as a no-op.

A plan answers one question: for an orbit that already carries a
covariance, how much would each candidate follow-up observation tighten
it? :class:`PlanMetrics` brackets the campaign with a prior and a
posterior row, and :class:`PlanCandidates` carries the per-observation
marginal gain.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as pc
import quivr as qv

from empyrean.coordinates.epoch import Epochs
from empyrean.orbits.joint import CovarianceKind, ExpansionIndex, PackedJoints
from empyrean.propagation.config import (
    ForceModelTier,
    UncertaintyMethod,
    UncertaintyMethodLike,
    _uncertainty_method_to_wire,
)
from empyrean.propagation.warnings import PropagationWarnings

if TYPE_CHECKING:
    from empyrean.od.result import WeightingConfig

# pyarrow's compute functions are generated at runtime into the
# ``pyarrow.compute`` module namespace, so the bundled type stubs do not
# declare them. Bind the ones we use to precisely-typed module-level
# aliases via the module ``__dict__`` (the alias is the same function
# object; runtime behavior is unchanged) so every call site gets a real
# signature.
_is_in: Callable[..., pa.BooleanArray] = pc.__dict__["is_in"]

# JSON-like value type for the wire dicts marshaled across the C ABI
# boundary (str / numeric / bool / None leaves, plus nested dicts and
# lists of the same).
WireValue: TypeAlias = str | int | float | bool | list["WireValue"] | dict[str, "WireValue"] | None


# ── Enums ────────────────────────────────────────────────────


class PlannedObservationKind(str, Enum):
    """What a :class:`PlannedObservation` would measure."""

    OPTICAL = "optical"
    """RA/Dec astrometry from a registered observatory."""
    RADAR = "radar"
    """Delay (range) and/or Doppler (range-rate) from a radar dish."""


class RadarMode(str, Enum):
    """Which radar observable(s) a candidate would measure."""

    DELAY = "delay"
    """Round-trip delay only: a range measurement."""
    DOPPLER = "doppler"
    """Doppler shift only: a range-rate measurement."""
    BOTH = "both"
    """Both delay and Doppler."""


class RadarStation(str, Enum):
    """A radar dish the planner can schedule against."""

    GOLDSTONE_DSS14 = "goldstone_dss14"
    """Goldstone DSS-14, the 70 m transmit/receive antenna."""
    GREEN_BANK = "green_bank"
    """The Green Bank Telescope, receive-only; pair it with a
    transmitting dish for a bistatic observation."""
    ARECIBO = "arecibo"
    """Arecibo. Collapsed in 2020; accepted only so a historical plan can
    be described, and rejected if you try to schedule it."""


class LogDetWithheld(str, Enum):
    """Why a :attr:`PlanMetrics.log_det` is NaN: the nonlinear transport
    that made the absolute determinant ill-posed, named rather than left
    as a bare NaN.

    Member names mirror ``empyrean_core::planning::LogDetWithheld`` (plus
    :attr:`NONE` for the delivered case). :attr:`PlanMetrics.log_det` is a
    real number exactly when this is :attr:`NONE`; the two are
    complementary.
    """

    NONE = "none"
    """``log_det`` is delivered: a finite number, nothing withheld."""
    SECOND_ORDER_MOMENT = "second_order_moment"
    """Withheld past a closed-form second-order moment transport."""
    SAMPLED_MOMENT = "sampled_moment"
    """Withheld past a sampled (SigmaPoint / MonteCarlo) transport; the
    sampled kind is on :attr:`PlanMetrics.log_det_withheld_method`."""
    MIXTURE_MOMENT = "mixture_moment"
    """Withheld past a Gaussian-mixture moment transport. Not produced by
    this planning surface, but named so the vocabulary is complete."""


# Keyed by both the enum member and its bare wire string so a raw string
# works everywhere an enum does.
_KIND_TO_INT: dict[PlannedObservationKind | str, int] = {
    PlannedObservationKind.OPTICAL: 0,
    PlannedObservationKind.RADAR: 1,
    "optical": 0,
    "radar": 1,
}

_RADAR_MODE_TO_INT: dict[RadarMode | str, int] = {
    RadarMode.DELAY: 0,
    RadarMode.DOPPLER: 1,
    RadarMode.BOTH: 2,
    "delay": 0,
    "doppler": 1,
    "both": 2,
}

_RADAR_STATION_TO_INT: dict[RadarStation | str, int] = {
    RadarStation.GOLDSTONE_DSS14: 0,
    RadarStation.GREEN_BANK: 1,
    RadarStation.ARECIBO: 2,
    "goldstone_dss14": 0,
    "green_bank": 1,
    "arecibo": 2,
}

# Inverse maps for the tags that come BACK from the engine. Without
# them, an unrecognized tag would have to be coerced to some default,
# silently relabelling the row rather than surfacing the mismatch.
_INT_TO_KIND: dict[int, str] = {0: "optical", 1: "radar"}

# -1 is the engine's "not a radar candidate" sentinel and maps to None,
# never to a mode.
_INT_TO_RADAR_MODE: dict[int, str] = {0: "delay", 1: "doppler", 2: "both"}

# Why log_det was withheld, by wire code. An unrecognized code is refused
# rather than coerced to "delivered", so a NaN never arrives unexplained.
_INT_TO_LOG_DET_WITHHELD: dict[int, str] = {
    0: "none",
    1: "second_order_moment",
    2: "sampled_moment",
    3: "mixture_moment",
}

# ── Campaign-stage labels ────────────────────────────────────
#
# Stable text labels for the ``stage`` column of :class:`PlanMetrics`.
# They line up with the ``prior`` / ``posterior`` wording used
# throughout the planning surface, so a caller can filter with
# ``metrics.select("stage", STAGE_POSTERIOR)``, or the
# :meth:`PlanMetrics.posterior` helper, without an extra mapping step.

STAGE_PRIOR = "prior"
STAGE_POSTERIOR = "posterior"


def _enum_value(v: Enum | str) -> str:
    """Accept either an Enum or a bare string; return a string."""
    return str(v.value) if isinstance(v, Enum) else str(v)


def _nan_to_null(arr: npt.NDArray[np.float64]) -> pa.Array:
    """Convert a float64 numpy array with NaN sentinels to a nullable
    pyarrow array: quivr nullable columns expect arrow nulls, not NaN,
    for downstream consumers (pandas, polars, joins, …)."""
    mask = np.isnan(arr)
    return pa.array(arr, mask=mask)


# ── Inputs ───────────────────────────────────────────────────


#: The star catalogue a planned optical observation states unless told
#: otherwise: the engine's own default.
DEFAULT_PLANNED_CATALOG = "Gaia3"


@dataclass
class PlannedObservation:
    """One candidate observation: when it would be taken and what it
    would measure.

    Tagged-union shape: the active fields depend on :attr:`kind`, and
    fields belonging to the *other* kind must be left at their defaults.
    Setting an inapplicable field raises ``ValueError`` at construction
    rather than being silently ignored. Prefer the
    :meth:`optical` / :meth:`radar` constructors, which set the
    discriminator for you.

    Mirrors ``empyrean::PlannedObservation``.
    """

    epoch: Epochs
    """Planned epoch as a single-row :class:`~empyrean.Epochs` (the *receive*
    epoch for radar), a scale-carrying input (converted to TDB at the FFI),
    mirroring the Rust ``PlannedObservation.epoch: Epoch``. Build one with
    ``Epochs.from_mjd(value, scale="tdb")`` (or ``scale="utc"``)."""
    kind: PlannedObservationKind = PlannedObservationKind.OPTICAL

    # ── Optical fields ─────────────────────────────────────────
    optical_code: str = ""
    """Registered MPC observatory code (e.g. ``"F51"``)."""
    optical_sigma_arcsec: tuple[float, float] = (1.0, 1.0)
    """Assumed 1σ (RA·cosδ, Dec) astrometric uncertainty in arcsec."""
    optical_catalog: str | None = DEFAULT_PLANNED_CATALOG
    """The star catalogue the observation will be reduced with, as its ADES
    ``astCat`` code (``"Gaia3"``, ``"UCAC4"``). The station rules of the
    weighting read it: a Gaia row at 568 is floored at 0.1 arcsec, a row of
    another catalogue is not. ``None`` states no catalogue and the candidate is
    weighted as a fit weights a row that states none. A code the MPC's list does
    not name is refused by name."""
    optical_program: str | None = None
    """The MPC program code the observation is taken under, two characters
    (``"02"``). ``None`` states none. A station rule confined to some program
    codes covers the candidate only when it states one of them."""

    # ── Radar fields ───────────────────────────────────────────
    radar_transmit_station: RadarStation = RadarStation.GOLDSTONE_DSS14
    """Transmitting dish."""
    radar_receive_station: RadarStation = RadarStation.GOLDSTONE_DSS14
    """Receiving dish. Equal to the transmit station = monostatic."""
    radar_mode: RadarMode = RadarMode.BOTH
    """Which observable(s) to measure."""
    radar_bandwidth_hz: float = 0.0
    """Waveform bandwidth (Hz): sets the delay (range) σ. Must be
    positive for :attr:`RadarMode.DELAY` or :attr:`RadarMode.BOTH`."""
    radar_freq_resolution_hz: float = 0.0
    """Doppler frequency resolution (Hz): sets the range-rate σ. Must be
    positive for :attr:`RadarMode.DOPPLER` or :attr:`RadarMode.BOTH`."""
    radar_snr: float | None = None
    """Effective SNR as a **linear power ratio, not dB**.

    ``None``, the default, means *derive it from the link budget* over
    the ``radar_target_*`` properties and
    :attr:`radar_integration_s`. That is a different request, not a
    missing value: supply a number and the link budget is not consulted
    at all. Whatever the link budget had to assume comes back on
    :attr:`PlanCandidates.radar_provenance`, so a derived SNR is never
    silent."""
    radar_target_h_mag: float | None = None
    """Link-budget target absolute magnitude :math:`H` (mag). ``None`` =
    not known."""
    radar_target_visual_albedo: float | None = None
    """Link-budget target visual geometric albedo :math:`p_V`. ``None`` =
    not known."""
    radar_target_radar_albedo: float | None = None
    """Link-budget target radar (OC) albedo. ``None`` = not known."""
    radar_target_diameter_km: float | None = None
    """Link-budget target effective diameter (km). ``None`` = not
    known."""
    radar_target_spin_period_hours: float | None = None
    """Link-budget target rotation period (hours); caps the coherent
    integration time. ``None`` = not known."""
    radar_integration_s: float = 0.0
    """Coherent integration time (s) for the link budget. Read only when
    :attr:`radar_snr` is ``None``."""

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        """Raise ``ValueError`` for any field this candidate's kind does
        not read, or any value the engine would reject.

        Called from :meth:`__post_init__` and again from
        :func:`evaluate_plan` on every candidate it was handed: this
        dataclass is mutable by design, so a field assigned after
        construction would otherwise skip the construction-time check and
        surface from a layer below as a different exception class (or,
        for an inapplicable field, not at all).
        """
        # An out-of-domain `kind` used to match neither branch below, so
        # the object was built with NO validation at all and failed much
        # later as a KeyError in the wire lowering. Coerce first, so the
        # arms are exhaustive and the refusal is the documented class.
        try:
            self.kind = PlannedObservationKind(_enum_value(self.kind))
        except ValueError:
            accepted = ", ".join(repr(k.value) for k in PlannedObservationKind)
            raise ValueError(
                f"PlannedObservation: kind must be one of {accepted} (or the "
                f"matching PlannedObservationKind member), got {self.kind!r}."
            ) from None
        if len(self.epoch) != 1 or not math.isfinite(float(self.epoch.to_numpy()[0])):
            raise ValueError(
                f"PlannedObservation: epoch must be a single-row Epochs with a "
                f"finite MJD, got {self.epoch!r}."
            )
        if self.kind == PlannedObservationKind.OPTICAL:
            # An optical candidate reads none of the radar slots; a value
            # here would be silently inert engine-side.
            inert: list[str] = []
            if self.radar_transmit_station != RadarStation.GOLDSTONE_DSS14:
                inert.append(f"radar_transmit_station={_enum_value(self.radar_transmit_station)!r}")
            if self.radar_receive_station != RadarStation.GOLDSTONE_DSS14:
                inert.append(f"radar_receive_station={_enum_value(self.radar_receive_station)!r}")
            if self.radar_mode != RadarMode.BOTH:
                inert.append(f"radar_mode={_enum_value(self.radar_mode)!r}")
            if self.radar_bandwidth_hz != 0.0:
                inert.append(f"radar_bandwidth_hz={self.radar_bandwidth_hz!r}")
            if self.radar_freq_resolution_hz != 0.0:
                inert.append(f"radar_freq_resolution_hz={self.radar_freq_resolution_hz!r}")
            if self.radar_snr is not None:
                inert.append(f"radar_snr={self.radar_snr!r}")
            for name in (
                "radar_target_h_mag",
                "radar_target_visual_albedo",
                "radar_target_radar_albedo",
                "radar_target_diameter_km",
                "radar_target_spin_period_hours",
            ):
                value = getattr(self, name)
                if value is not None:
                    inert.append(f"{name}={value!r}")
            if self.radar_integration_s != 0.0:
                inert.append(f"radar_integration_s={self.radar_integration_s!r}")
            if inert:
                raise ValueError(
                    f"OPTICAL candidate reads only optical_code and "
                    f"optical_sigma_arcsec, but {', '.join(inert)} was set. "
                    f"Use PlannedObservation.radar(...) for a radar candidate."
                )
            if self.optical_code == "":
                raise ValueError(
                    "OPTICAL candidate: optical_code must be a non-empty MPC observatory code."
                )
            for name in ("optical_catalog", "optical_program"):
                value = getattr(self, name)
                if value is not None and not isinstance(value, str):
                    raise ValueError(
                        f"OPTICAL candidate: {name} must be a string or None, got {value!r}."
                    )
            sigma = tuple(self.optical_sigma_arcsec)
            if len(sigma) != 2:
                raise ValueError(
                    f"OPTICAL candidate (optical_code={self.optical_code!r}): "
                    f"optical_sigma_arcsec must be a (ra, dec) pair, got {sigma!r}."
                )
            if not all(math.isfinite(s) and s > 0.0 for s in sigma):
                raise ValueError(
                    f"OPTICAL candidate (optical_code={self.optical_code!r}): "
                    f"optical_sigma_arcsec must be finite and > 0 arcsec, got {sigma!r}."
                )
        else:
            inert = []
            if self.optical_code != "":
                inert.append(f"optical_code={self.optical_code!r}")
            if tuple(self.optical_sigma_arcsec) != (1.0, 1.0):
                inert.append(f"optical_sigma_arcsec={tuple(self.optical_sigma_arcsec)!r}")
            if inert:
                raise ValueError(
                    f"RADAR candidate reads none of the optical fields, but "
                    f"{', '.join(inert)} was set. A radar candidate's receive "
                    f"station comes from radar_receive_station, and its "
                    f"measurement σ from the waveform and SNR. Use "
                    f"PlannedObservation.optical(...) for an optical candidate."
                )
            self.radar_transmit_station = RadarStation(_enum_value(self.radar_transmit_station))
            self.radar_receive_station = RadarStation(_enum_value(self.radar_receive_station))
            self.radar_mode = RadarMode(_enum_value(self.radar_mode))
            if self.radar_transmit_station == RadarStation.GREEN_BANK:
                raise ValueError(
                    "RADAR candidate: Green Bank is receive-only and cannot be "
                    "the transmit station; pair it with a transmitting dish "
                    "(radar_transmit_station=RadarStation.GOLDSTONE_DSS14) for "
                    "a bistatic observation."
                )
            if self.radar_snr is not None and (
                not math.isfinite(self.radar_snr) or self.radar_snr <= 0.0
            ):
                raise ValueError(
                    f"RADAR candidate: radar_snr must be a finite linear power "
                    f"ratio > 0, got {self.radar_snr!r}; pass None to derive it "
                    f"from the link budget."
                )
            # Supplying an SNR selects a different request shape, and the
            # link-budget inputs have nowhere to go in it: the engine's
            # spec is a sum type whose supplied-SNR arm carries no target
            # and no integration time. Refuse rather than drop them.
            if self.radar_snr is not None:
                unused = [
                    f"{name}={getattr(self, name)!r}"
                    for name in (
                        "radar_target_h_mag",
                        "radar_target_visual_albedo",
                        "radar_target_radar_albedo",
                        "radar_target_diameter_km",
                        "radar_target_spin_period_hours",
                    )
                    if getattr(self, name) is not None
                ]
                if self.radar_integration_s != 0.0:
                    unused.append(f"radar_integration_s={self.radar_integration_s!r}")
                if unused:
                    raise ValueError(
                        f"RADAR candidate: radar_snr={self.radar_snr!r} supplies "
                        f"the SNR directly, so the link budget never runs and "
                        f"{', '.join(unused)} would be dropped. Pass "
                        f"radar_snr=None to derive the SNR from those "
                        f"properties, or remove them."
                    )
            if not math.isfinite(self.radar_integration_s) or self.radar_integration_s < 0.0:
                raise ValueError(
                    f"RADAR candidate: radar_integration_s must be finite and "
                    f">= 0 seconds, got {self.radar_integration_s!r}."
                )
            # The waveform sets the Cramér-Rao measurement σ; a
            # non-positive value there is a non-finite or zero weight
            # three layers down. Only the modes that use it are checked.
            if self.radar_mode in (RadarMode.DELAY, RadarMode.BOTH) and not (
                math.isfinite(self.radar_bandwidth_hz) and self.radar_bandwidth_hz > 0.0
            ):
                raise ValueError(
                    f"RADAR candidate: radar_bandwidth_hz must be finite and > 0 "
                    f"for a {_enum_value(self.radar_mode)} measurement, got "
                    f"{self.radar_bandwidth_hz!r}; it sets the delay (range) σ."
                )
            if self.radar_mode in (RadarMode.DOPPLER, RadarMode.BOTH) and not (
                math.isfinite(self.radar_freq_resolution_hz) and self.radar_freq_resolution_hz > 0.0
            ):
                raise ValueError(
                    f"RADAR candidate: radar_freq_resolution_hz must be finite "
                    f"and > 0 for a {_enum_value(self.radar_mode)} measurement, "
                    f"got {self.radar_freq_resolution_hz!r}; it sets the "
                    f"range-rate σ."
                )
            if self.optical_catalog != DEFAULT_PLANNED_CATALOG or self.optical_program is not None:
                raise ValueError(
                    f"RADAR candidate reads no optical_catalog or optical_program, but "
                    f"optical_catalog={self.optical_catalog!r}, "
                    f"optical_program={self.optical_program!r} was set. A radar "
                    f"candidate is weighted at its own Cramér-Rao σ."
                )
            for name in (
                "radar_target_h_mag",
                "radar_target_visual_albedo",
                "radar_target_radar_albedo",
                "radar_target_diameter_km",
                "radar_target_spin_period_hours",
            ):
                value = getattr(self, name)
                if value is not None and not math.isfinite(value):
                    raise ValueError(
                        f"RADAR candidate: {name} must be finite, got {value!r}; "
                        f"pass None to leave it unknown."
                    )

    @classmethod
    def optical(
        cls,
        epoch: Epochs,
        optical_code: str,
        optical_sigma_arcsec: tuple[float, float] = (1.0, 1.0),
        *,
        optical_catalog: str | None = DEFAULT_PLANNED_CATALOG,
        optical_program: str | None = None,
    ) -> PlannedObservation:
        """An optical candidate at a registered observatory.

        Mirrors ``empyrean::PlannedObservation::optical``. ``epoch`` is a
        single-row scale-carrying :class:`~empyrean.Epochs`.
        """
        return cls(
            epoch=epoch,
            kind=PlannedObservationKind.OPTICAL,
            optical_code=optical_code,
            optical_sigma_arcsec=optical_sigma_arcsec,
            optical_catalog=optical_catalog,
            optical_program=optical_program,
        )

    @classmethod
    def radar(
        cls,
        epoch: Epochs,
        *,
        radar_transmit_station: RadarStation | str = RadarStation.GOLDSTONE_DSS14,
        radar_receive_station: RadarStation | str = RadarStation.GOLDSTONE_DSS14,
        radar_mode: RadarMode | str = RadarMode.BOTH,
        radar_bandwidth_hz: float = 0.0,
        radar_freq_resolution_hz: float = 0.0,
        radar_snr: float | None = None,
        radar_target_h_mag: float | None = None,
        radar_target_visual_albedo: float | None = None,
        radar_target_radar_albedo: float | None = None,
        radar_target_diameter_km: float | None = None,
        radar_target_spin_period_hours: float | None = None,
        radar_integration_s: float = 0.0,
    ) -> PlannedObservation:
        """A radar candidate at the given receive epoch.

        Mirrors ``empyrean::PlannedObservation::radar``. Leave
        ``radar_snr`` at ``None`` to have the effective SNR derived from
        the link budget over the ``radar_target_*`` properties and
        ``radar_integration_s``.
        """
        return cls(
            epoch=epoch,
            kind=PlannedObservationKind.RADAR,
            radar_transmit_station=RadarStation(_enum_value(radar_transmit_station)),
            radar_receive_station=RadarStation(_enum_value(radar_receive_station)),
            radar_mode=RadarMode(_enum_value(radar_mode)),
            radar_bandwidth_hz=radar_bandwidth_hz,
            radar_freq_resolution_hz=radar_freq_resolution_hz,
            radar_snr=radar_snr,
            radar_target_h_mag=radar_target_h_mag,
            radar_target_visual_albedo=radar_target_visual_albedo,
            radar_target_radar_albedo=radar_target_radar_albedo,
            radar_target_diameter_km=radar_target_diameter_km,
            radar_target_spin_period_hours=radar_target_spin_period_hours,
            radar_integration_s=radar_integration_s,
        )

    def _to_wire_dict(self) -> dict[str, WireValue]:
        """Serialize to the flat dict shape the binding consumes.

        Internal, called by :func:`empyrean.evaluate_plan` to marshal
        the candidate across the FFI boundary. Absent optional values
        lower to the NaN sentinel the C ABI reads; the caller never sees
        a NaN. For user-facing serialization, use
        :func:`dataclasses.asdict`.
        """
        return {
            # The wire carries MJD TDB (the engine scale); convert the
            # scale-carrying epoch here, at the FFI boundary.
            "epoch_mjd_tdb": float(self.epoch.mjd_tdb()[0]),
            "kind": _KIND_TO_INT[self.kind],
            "optical_code": self.optical_code,
            "optical_sigma_ra_arcsec": float(self.optical_sigma_arcsec[0]),
            "optical_sigma_dec_arcsec": float(self.optical_sigma_arcsec[1]),
            "optical_catalog": self.optical_catalog,
            "optical_program": self.optical_program,
            "radar_transmit_station": _RADAR_STATION_TO_INT[self.radar_transmit_station],
            "radar_receive_station": _RADAR_STATION_TO_INT[self.radar_receive_station],
            "radar_mode": _RADAR_MODE_TO_INT[self.radar_mode],
            "radar_bandwidth_hz": float(self.radar_bandwidth_hz),
            "radar_freq_resolution_hz": float(self.radar_freq_resolution_hz),
            # NaN is the engine's "derive it from the link budget"
            # discriminant, not a missing value.
            "radar_snr": _to_nan(self.radar_snr),
            "radar_target_h_mag": _to_nan(self.radar_target_h_mag),
            "radar_target_visual_albedo": _to_nan(self.radar_target_visual_albedo),
            "radar_target_radar_albedo": _to_nan(self.radar_target_radar_albedo),
            "radar_target_diameter_km": _to_nan(self.radar_target_diameter_km),
            "radar_target_spin_period_hours": _to_nan(self.radar_target_spin_period_hours),
            "radar_integration_s": float(self.radar_integration_s),
        }


def _to_nan(v: float | None) -> float:
    """``None`` → the NaN sentinel the C ABI reads for "absent"."""
    return float("nan") if v is None else float(v)


@dataclass
class ObservatoryConfig:
    """Per-site astrometric assumptions and observability filters.

    **Not consulted by** :func:`empyrean.evaluate_plan`: the only field
    that takes these, :attr:`PlanningConfig.observatories`, refuses any
    non-empty list. Pass each candidate's σ to
    :meth:`PlannedObservation.optical` instead; the observability filters
    are engine-set on that entry point and are not caller-configurable.
    The class exists because it is part of the shared planning
    configuration, and becomes live if a surface that reads it is
    exposed.

    Two of the four filters below are not read by plan evaluation.
    :attr:`min_elevation_deg` and :attr:`max_sun_altitude_deg` are
    applied by the engine's **visibility survey**
    (:func:`empyrean.compute_visibility`, which takes an
    :class:`ObservatoryConfig` and sets ``elevation_ok`` and the night
    flags from them); plan evaluation gates each candidate on
    apparent magnitude and solar elongation alone. So
    :attr:`PlanCandidates.observable` means "not ruled out from Earth",
    never "schedulable from this site".

    Mirrors ``empyrean::ObservatoryConfig`` field for field. The four
    astrometric and site-invariant fields carry no defaults on either
    side, so a config cannot be half-specified without saying so.

    The two visibility limits are optional here, and ``None`` on either
    means "take the engine's own default", a deliberate deferral, not a
    number invented on this side. That is a spelling difference from
    Rust, which states ``min_elevation_deg`` as a plain float (its
    default, ``0.0``, being the geometric horizon a zero already means)
    and only ``max_sun_altitude_deg`` as an ``Option``. Both spellings
    reach the same engine values.
    """

    obs_code: str
    """MPC observatory code."""
    sigma_arcsec: tuple[float, float]
    """Assumed 1σ (RA·cosδ, Dec) uncertainty in arcsec."""
    max_apparent_mag: float
    """Limiting apparent magnitude."""
    min_elongation_deg: float
    """Minimum solar elongation (degrees)."""
    min_elevation_deg: float | None = None
    """Minimum geometric elevation of the target above the site's local
    horizon (degrees), ignoring atmospheric refraction.

    ``None`` takes the engine's default of ``0.0``, the geometric horizon,
    the least-opinionated statement the geometry can make, not an
    observing recommendation: airmass there is about 38, and real
    programs cut between 20° and 30°."""
    max_sun_altitude_deg: float | None = None
    """Solar altitude at or below which the site counts as dark
    (degrees). ``None`` takes the engine's default of −18°, astronomical
    twilight.

    Optional rather than a plain float because ``0.0`` is a legal solar
    altitude (the Sun's centre on the geometric horizon) so a defaulted
    zero would quietly plan a campaign in daylight. The other conventions
    are civil (−6°) and nautical (−12°); above +90° disables the gate."""

    sunset_sun_altitude_deg: float | None = None
    """Sunset/sunrise Sun altitude (degrees) for the :func:`~empyrean.compute_visibility`
    night product. One of the four all-or-nothing twilight thresholds,
    supply all four or none (``None`` takes the engine's default −0.833°).
    Only the night product reads these; plan evaluation does not."""
    civil_twilight_sun_altitude_deg: float | None = None
    """Civil-twilight Sun altitude (degrees); default −6°. See
    :attr:`sunset_sun_altitude_deg`."""
    nautical_twilight_sun_altitude_deg: float | None = None
    """Nautical-twilight Sun altitude (degrees); default −12°."""
    astronomical_twilight_sun_altitude_deg: float | None = None
    """Astronomical-twilight Sun altitude (degrees); default −18°."""
    explicit_anchor_utc: Epochs | None = None
    """A caller-supplied epoch (a single-row scale-carrying
    :class:`~empyrean.Epochs`, converted to TDB at the FFI) for the
    ``explicit_utc`` night anchor, or ``None`` for the three site-derived
    anchors only; mirrors the Rust ``explicit_anchor_utc: Option<Epoch>``.
    Every night whose noon-to-noon span contains it also carries an anchor
    there."""

    def _to_wire_dict(self) -> dict[str, WireValue]:
        """Serialize to the dict shape the binding consumes.

        Internal, called by :meth:`PlanningConfig._to_wire_dict`. For
        user-facing serialization, use :func:`dataclasses.asdict`.

        A ``None`` visibility limit is **omitted** rather than sent as
        null: an absent key is exactly how the binding spells "use the
        engine's default", while a null would fail extraction as a float.
        The four twilight thresholds are all-or-nothing (the engine
        validates them as a strictly-descending group), so a partial set is
        refused here with a message rather than silently half-applied.
        """
        wire: dict[str, WireValue] = {
            "obs_code": self.obs_code,
            "sigma_ra_arcsec": float(self.sigma_arcsec[0]),
            "sigma_dec_arcsec": float(self.sigma_arcsec[1]),
            "max_apparent_mag": float(self.max_apparent_mag),
            "min_elongation_deg": float(self.min_elongation_deg),
        }
        if self.min_elevation_deg is not None:
            wire["min_elevation_deg"] = float(self.min_elevation_deg)
        if self.max_sun_altitude_deg is not None:
            wire["max_sun_altitude_deg"] = float(self.max_sun_altitude_deg)
        twilight = {
            "sunset_sun_altitude_deg": self.sunset_sun_altitude_deg,
            "civil_twilight_sun_altitude_deg": self.civil_twilight_sun_altitude_deg,
            "nautical_twilight_sun_altitude_deg": self.nautical_twilight_sun_altitude_deg,
            "astronomical_twilight_sun_altitude_deg": self.astronomical_twilight_sun_altitude_deg,
        }
        set_count = sum(v is not None for v in twilight.values())
        if set_count not in (0, 4):
            raise ValueError(
                "the four twilight thresholds are all-or-nothing (the engine "
                "validates them as a strictly-descending group); supply all "
                f"four of {list(twilight)} or none"
            )
        if set_count == 4:
            for key, value in twilight.items():
                wire[key] = float(value)  # type: ignore[arg-type]
        if self.explicit_anchor_utc is not None:
            # Wire carries MJD TDB; convert the scale-carrying anchor here.
            wire["explicit_anchor_utc_mjd_tdb"] = float(self.explicit_anchor_utc.mjd_tdb()[0])
        return wire


@dataclass
class PlanningConfig:
    """Configuration for :func:`empyrean.evaluate_plan`.

    Defaults match ``PlanningConfig::default()`` on the Rust side, so a
    default-constructed config is a no-op across the boundary.

    Mirrors ``empyrean::PlanningConfig``.
    """

    force_model: ForceModelTier = ForceModelTier.STANDARD
    """Force-model tier for the planning propagation. A bare wire string
    (``"approximate"`` / ``"basic"`` / ``"standard"``) is accepted and
    coerced."""
    epsilon: float = 1e-7
    """Adaptive integrator truncation-error tolerance."""
    observatories: list[ObservatoryConfig] = field(default_factory=list)
    """Per-site astrometric assumptions.

    **Not consulted by** :func:`empyrean.evaluate_plan`, which reads each
    optical candidate's σ from that candidate's own
    :class:`PlannedObservation` and applies engine-set observability
    filters that no field on this config reaches. Supplying a non-empty
    list therefore raises ``ValueError``, at construction, and again
    inside :func:`empyrean.evaluate_plan` for a config mutated after
    construction, rather than being accepted and ignored. The field
    exists because it is part of the shared planning configuration; it
    will become live if a surface that reads it is exposed."""
    num_threads: int = 0
    """``0`` = use all available cores.

    **Not consulted by** :func:`empyrean.evaluate_plan`, which evaluates
    one orbit and does not shard the work. Any other value raises
    ``ValueError``, at construction, and again inside
    :func:`empyrean.evaluate_plan` for a config mutated after
    construction, rather than being accepted and ignored."""
    uncertainty_method: UncertaintyMethodLike = UncertaintyMethod.FIRST_ORDER
    """Uncertainty method for the covariance fold (same vocabulary as
    :func:`empyrean.propagate`). The default
    :attr:`UncertaintyMethod.FIRST_ORDER` is the single-linearization
    Gaussian fold; the planner also honours ``SECOND_ORDER`` /
    ``SIGMA_POINT`` / ``MONTE_CARLO`` / ``AUTO``, each reported on
    :attr:`PlanResult.resolved_method` in the covariance-kind vocabulary
    (``AUTO`` as the kind it ran, never as ``AUTO``).
    ``GAUSSIAN_MIXTURE`` is refused by name. **This knob is consulted**,
    unlike :attr:`observatories` / :attr:`num_threads` above."""
    assess_expansion_validity: bool = field(default=False, kw_only=True)
    """Keyword-only. Form the expansion index of the sky rows a planning call
    publishes (the visibility survey's and the plan's own ephemeris), under
    every method. Default ``False``: only ``AUTO`` forms it, so a default call
    does not pay for a second-order run. A method that propagates no curvature
    cannot form the index from its own flight, so ``True`` costs one extra
    second-order propagation of the orbit; with ``False`` such a row reads
    ``no_curvature_propagated``. It never changes a delivered value."""

    weighting: WeightingConfig = field(default_factory=lambda: _default_weighting(), kw_only=True)
    """Keyword-only. How a planned optical observation is weighted: the fit's own
    weight computation (:class:`~empyrean.WeightingConfig`), so the plan predicts a
    fit run under the same configuration. Default: the empyrean weighting (the
    VFCC2017 station floors and the nightly law). A candidate's
    :attr:`PlannedObservation.optical_catalog` and
    :attr:`PlannedObservation.optical_program` are what the station rules read.
    A radar candidate is weighted at its own Cramér-Rao σ."""

    def __post_init__(self) -> None:
        # Normalize force_model at construction (always needed, both entry
        # points read it). The observatories / num_threads refusal is NOT
        # applied here: :func:`compute_visibility` reads the observatories,
        # so a config carrying them is valid to construct. The refusal is
        # specific to :func:`evaluate_plan`, which applies it through
        # :meth:`_reject_unread_knobs` on the config it is handed.
        self._normalize_force_model()

    def _normalize_force_model(self) -> None:
        try:
            self.force_model = ForceModelTier(_enum_value(self.force_model))
        except ValueError:
            accepted = ", ".join(repr(t.value) for t in ForceModelTier)
            raise ValueError(
                f"PlanningConfig: force_model must be one of {accepted} (or the "
                f"matching ForceModelTier member), got {self.force_model!r}."
            ) from None

    def _reject_unread_knobs(self) -> None:
        """Raise ``ValueError`` for any field :func:`evaluate_plan` never
        reads.

        A knob that accepts a value and silently does nothing is the
        failure mode this package refuses everywhere else (see
        :meth:`WeightingLayer.__post_init__`). Neither field below
        reaches the plan-evaluation seam, so setting one is refused there
        rather than quietly dropped. **These fields ARE read by
        :func:`compute_visibility`** (the observatories carry its gates and
        twilight thresholds), so this refusal is scoped to evaluate_plan's
        own call, not to construction.
        """
        self._normalize_force_model()
        if self.observatories:
            raise ValueError(
                f"PlanningConfig.observatories is not consulted by "
                f"evaluate_plan (got {len(self.observatories)} entr"
                f"{'y' if len(self.observatories) == 1 else 'ies'}). Each "
                f"optical candidate's σ comes from its own "
                f"PlannedObservation; pass optical_sigma_arcsec to "
                f"PlannedObservation.optical(...) instead. Observability "
                f"filters are engine-set on this entry point and are not "
                f"caller-configurable."
            )
        if self.num_threads != 0:
            raise ValueError(
                f"PlanningConfig.num_threads is not consulted by "
                f"evaluate_plan (got {self.num_threads!r}); it evaluates a "
                f"single orbit and does not shard the work. Leave it at 0."
            )

    def _to_wire_dict(self) -> dict[str, WireValue]:
        """Serialize to the nested dict shape the binding consumes.

        Internal, called by :func:`empyrean.evaluate_plan` to marshal
        the config across the FFI boundary. For user-facing
        serialization (saving config to JSON, displaying it in a
        notebook, etc.), use :func:`dataclasses.asdict`.
        """
        return {
            "force_model": _enum_value(self.force_model),
            "epsilon": float(self.epsilon),
            "observatories": [o._to_wire_dict() for o in self.observatories],
            # The C ABI spells "every available core" as -1; the Python
            # surface spells it 0, matching ODConfig.num_threads.
            "num_threads": -1 if self.num_threads == 0 else int(self.num_threads),
            # Flat tag + per-variant slots, lowered through the one shared
            # helper the propagate and OD paths use.
            "uncertainty_method": _uncertainty_method_to_wire(self.uncertainty_method),
            "assess_expansion_validity": bool(self.assess_expansion_validity),
            "weighting": _weighting_wire(self.weighting),
        }


def _default_weighting() -> WeightingConfig:
    from empyrean.od.result import WeightingConfig as _WeightingConfig

    return _WeightingConfig()


def _weighting_wire(w: WeightingConfig) -> dict[str, WireValue]:
    from empyrean.od.result import _weighting_to_dict

    return _weighting_to_dict(w)


# ── Outputs ──────────────────────────────────────────────────


class PlanMetrics(qv.Table):
    """Covariance summary metrics bracketing the campaign: two rows.

    Mirrors ``empyrean::CovarianceMetrics``, once for the state before
    any candidate is folded and once for the state after every candidate
    the engine could fold, including any reported unobservable, since
    the fold does not consult :attr:`PlanCandidates.observable`.

    Every metric, on both rows and on the candidates' ``cumulative_*``
    columns, is the covariance propagated to the **last planned
    observation**, not the covariance at the orbit's epoch. A prior row is
    therefore larger than the input orbit's own covariance whenever the
    plan reaches past the orbit's epoch.

    The :attr:`stage` column carries which is which, so the pair can be
    filtered, joined, or concatenated across plans without unpacking a
    scalar object; :meth:`prior` and :meth:`posterior` are the
    one-row views.

    The per-candidate running totals are the ``cumulative_*`` columns on
    :class:`PlanCandidates`, which carry the same five quantities after
    each observation is folded.

    The 1σ position ellipsoid has three axes but only the longest and
    shortest are carried. Recover the intermediate one from the identity
    that the three semi-axes are the square roots of the position block's
    eigenvalues, whose sum is :attr:`position_sigma_km` squared::

        b = math.sqrt(max(position_sigma_km**2 - semi_major_km**2 - semi_minor_km**2, 0.0))

    The clamp guards the rounding case where the three squares sum a
    hair past the total.
    """

    stage = qv.LargeStringColumn()
    """Which end of the campaign this row describes: ``"prior"``
    (before any candidate) or ``"posterior"`` (after all of them)."""
    position_sigma_km = qv.Float64Column()
    """RSS position 1σ (km) at the last planned observation."""
    velocity_sigma_m_s = qv.Float64Column()
    """RSS velocity 1σ (m/s) at the last planned observation."""
    semi_major_km = qv.Float64Column()
    """Semi-major axis of the 1σ position ellipsoid (km)."""
    semi_minor_km = qv.Float64Column()
    """Semi-minor axis of the 1σ position ellipsoid (km)."""
    log_det = qv.Float64Column()
    """:math:`\\ln \\det \\Sigma` over the 6×6 state covariance, the
    absolute D-optimality criterion.

    A real number when delivered (at the prior epoch and under the
    single-linearization transport, which is the only transport the
    planner runs, so finite on every plan this package returns today).
    **NaN only when** :attr:`log_det_withheld` names a nonlinear transport
    that made the absolute determinant ill-posed, never a NaN without a
    reason, which is why the companion :class:`LogDetWithheld` column rides
    beside it. The epoch-invariant :attr:`PlanResult.log_det_gain` stays
    available regardless.

    **In au and au·day⁻¹** when present, unlike the four columns above,
    which are rescaled to km and m/s. A log-determinant is dimensional, so
    the absolute value depends on that choice: the same covariance
    expressed in km and m/s gives a value larger by
    :math:`6\\ln(\\mathrm{km/AU}) + 6\\ln(\\mathrm{(m/s)/(AU/day)}) \\approx
    199.13`. Differences between two ``log_det`` values on this surface are
    unit-invariant and can be compared directly."""
    log_det_withheld = qv.LargeStringColumn()
    """Why :attr:`log_det` is NaN, when it is: a :class:`LogDetWithheld`
    value. ``"none"`` whenever ``log_det`` is delivered (finite); the two
    are complementary."""
    log_det_withheld_method = qv.LargeStringColumn(nullable=True)
    """The sampled transport kind (a
    :class:`~empyrean.CovarianceKind` value, ``"sigma_point"`` or
    ``"monte_carlo"``) when :attr:`log_det_withheld` is ``"sampled_moment"``.
    Null for every other case, where no sampled method applies."""

    # ── Selection helpers ─────────────────────────────────

    def prior(self) -> PlanMetrics:
        """The ``"prior"`` row: the covariance before any candidate."""
        return self.select("stage", STAGE_PRIOR)

    def posterior(self) -> PlanMetrics:
        """The ``"posterior"`` row: the covariance after every
        candidate has been folded."""
        return self.select("stage", STAGE_POSTERIOR)


class PlanCandidates(qv.Table):
    """Per-candidate information gain: one row per planned observation.

    Mirrors a vector of ``empyrean::PlanCandidate`` field-for-field.

    Rows are in the engine's evaluation order, which is **not**
    necessarily the order the candidates were supplied in, so a row does
    not carry its input epoch. For an optical row, :attr:`index` is the
    row in the companion :class:`PlanEphemeris` table, which does carry
    the epoch along with the predicted sky position; for a radar row it
    is that candidate's position among the radar candidates.

    Angular quantities are in **arcseconds**; :attr:`position_angle_deg`
    is in **degrees** (east of north).
    """

    # ── Identification ────────────────────────────────────
    index = qv.UInt64Column()
    """Row in :class:`PlanEphemeris` for an optical candidate; rank among
    the radar candidates, ordered by epoch, for a radar one.

    A radar row carries no epoch of its own, so this rank is the only key
    back to the input: sort the radar candidates you submitted by epoch
    and the *n*-th is the row with ``index == n``."""
    obs_code = qv.LargeStringColumn()
    """Observatory code (optical) or receive-station code (radar)."""
    kind = qv.LargeStringColumn()
    """``"optical"`` or ``"radar"``."""
    observable = qv.BooleanColumn()
    """Whether the candidate passes its observability filters, with a
    different meaning per :attr:`kind`, so branch on it before using
    this as a gate.

    On an **optical** row this is a real engine verdict, and today it is
    a solar-elongation test and nothing else: the limiting magnitude the
    engine would also apply cannot fire, because the target's absolute
    magnitude does not reach the planner. On a **radar** row it is
    always ``True``: no radar feasibility test runs on this entry
    point, so ``True`` means "not assessed", not "checked and cleared".
    In particular no antenna-elevation or horizon test is applied, so a
    track below the horizon still reports ``True``.

    The filters are engine-set and not caller-configurable: no field on
    :class:`PlanningConfig` or :class:`PlannedObservation` reaches them.
    An unobservable candidate is reported rather than dropped, **and is
    still folded** into the ``cumulative_*`` columns and into
    :attr:`PlanResult.posterior`; see :meth:`observable_only`."""

    # ── Information gain (populated on every row) ─────────
    marginal_volume_reduction = qv.Float64Column()
    """Per-dimension generalized-variance ratio from this one
    observation, :math:`(\\det \\Sigma_\\mathrm{post} / \\det
    \\Sigma_\\mathrm{prior})^{1/6}` over the 6×6 state covariance
    (≤ 1): a D-optimality score normalized to one dimension, so it
    reads as a linear scale factor and is comparable across plans.

    The 1σ ellipsoid *volume* ratio is this value **cubed**, and the raw
    determinant ratio is it to the **sixth** power. Conditional on the
    candidates folded before this one; see
    :meth:`best_by_information_gain`."""
    marginal_position_improvement = qv.Float64Column()
    """Fractional position-σ improvement from this one observation, in
    :math:`[0, 1]`. Conditional on the candidates folded before it, like
    :attr:`marginal_volume_reduction`."""
    active_width = qv.UInt64Column()
    """Width of the solve-for set this candidate folded into. 6 for
    an orbit that declares no parameter, and 6 plus its declared axes
    otherwise; see the Notes on :func:`empyrean.evaluate_plan`."""

    # ── Cumulative covariance metrics ─────────────────────
    cumulative_position_sigma_km = qv.Float64Column()
    """RSS position 1σ (km) after this observation and every one folded
    before it, including any reported unobservable, since the fold does
    not consult :attr:`observable`."""
    cumulative_velocity_sigma_m_s = qv.Float64Column()
    """RSS velocity 1σ (m/s) at the last planned observation, after this
    observation and every one folded before it."""
    cumulative_semi_major_km = qv.Float64Column()
    """Semi-major axis of the cumulative 1σ position ellipsoid (km)."""
    cumulative_semi_minor_km = qv.Float64Column()
    """Semi-minor axis of the cumulative 1σ position ellipsoid (km)."""
    cumulative_log_det = qv.Float64Column()
    """Cumulative :math:`\\ln \\det \\Sigma`, in au and au·day⁻¹ like
    :attr:`PlanMetrics.log_det`."""

    # ── Optical sky-plane geometry (null on radar rows) ───
    along_track_sigma_arcsec = qv.Float64Column(nullable=True)
    """Prior along-track 1σ on the sky plane, in the frame of the
    predicted sky motion. Null on a radar row: radar measures
    line-of-sight range and range-rate, so there is no on-sky geometry to
    report.

    "Prior" is literal: the campaign prior mapped to this candidate's
    epoch with **no** candidate folded, not even this one. Its partner
    :attr:`post_along_track_sigma_arcsec` is cumulative, so the pair is
    not a single-observation bracket."""
    cross_track_sigma_arcsec = qv.Float64Column(nullable=True)
    """Prior cross-track 1σ on the sky plane, same "no candidate folded"
    basis as :attr:`along_track_sigma_arcsec`. Null on a radar row.

    Along- and cross-track are a projection onto the sky-motion frame,
    not the principal axes of the sky covariance, so cross-track may
    legitimately exceed along-track."""
    ra_sigma_arcsec = qv.Float64Column(nullable=True)
    """Prior RA·cosδ 1σ, no candidate folded. Null on a radar row."""
    dec_sigma_arcsec = qv.Float64Column(nullable=True)
    """Prior Dec 1σ, no candidate folded. Null on a radar row."""
    position_angle_deg = qv.Float64Column(nullable=True)
    """Position angle of the predicted **sky motion** (degrees, east of
    north), the axis the along/cross-track σ above are projected onto.
    Null on a radar row.

    This is kinematic and does not depend on the covariance: it is not
    the orientation of the sky-plane uncertainty ellipse. The range is
    :math:`(-180, 180]`; add 360 **to negative values** (equivalently
    ``numpy.mod(pa, 360.0)``) for the conventional :math:`[0, 360)`
    position-angle convention."""
    post_along_track_sigma_arcsec = qv.Float64Column(nullable=True)
    """Along-track 1σ after folding this observation **and every one
    folded before it**. Null on a radar row.

    Cumulative, on the same basis as the ``cumulative_*`` columns, not
    the far end of a single-observation bracket against
    :attr:`along_track_sigma_arcsec`, which folds nothing."""
    post_cross_track_sigma_arcsec = qv.Float64Column(nullable=True)
    """Cross-track 1σ after folding this observation and every one folded
    before it. Cumulative, like
    :attr:`post_along_track_sigma_arcsec`. Null on a radar row."""

    # ── Radar block (null on optical rows) ────────────────
    radar_mode = qv.LargeStringColumn(nullable=True)
    """``"delay"`` / ``"doppler"`` / ``"both"``. Null on an optical
    row."""
    radar_snr = qv.Float64Column(nullable=True)
    """Effective SNR the measurement σ was derived from (a linear power
    ratio, not dB): the supplied value, or the one the link budget
    produced. Null on an optical row."""
    radar_range_km = qv.Float64Column(nullable=True)
    """One-way topocentric range to the target at the receive epoch (km),
    from the predicted round-trip delay. Null on an optical row."""
    radar_provenance = qv.LargeListColumn(qv.LargeStringColumn())
    """Assumptions the link budget had to make to reach the SNR, for
    example a diameter derived from :math:`H` and :math:`p_V`, or
    coherent integration left uncapped because the spin period is
    unknown. Empty for an optical candidate, a caller-supplied SNR, or a
    fully specified link budget. Never summarized to a code: a note the
    engine adds later would be lost."""

    # ── Destruction probability (null on a candidate past no possible destruction) ──
    destruction_probability = qv.Float64Column(nullable=True)
    """The best estimate of the destruction probability before this
    candidate's epoch, :math:`P = 1 - \\prod_k (1 - p_k)` over the
    encounters whose onset precedes it, each capture counted once by its
    largest perigee. On a Monte Carlo plan the census: members destroyed
    over members drawn. Null on a candidate past no encounter that may have
    destroyed the object with a probability too large for a Gaussian, never
    zero."""
    destruction_probability_upper = qv.Float64Column(nullable=True)
    """The bound over every perigee of a capture, which every decision reads; equal to
    :attr:`destruction_probability` unless the object is captured, or an encounter's
    target-plane covariance is stretched so far that its determinant is rounding error
    and the bound also covers the minor axis the rounding hides. Null where
    :attr:`destruction_probability` is."""
    destruction_probability_rung = qv.LargeStringColumn(nullable=True)
    """The covariance kind the probability was read on. Null where
    :attr:`destruction_probability` is."""
    destruction_probability_conditioned = qv.BooleanColumn(nullable=True)
    """``True`` when the candidate's covariance is conditioned on survival
    (the destroyed members removed); ``False`` when it is the pure rung
    beside the statement. Null where :attr:`destruction_probability`
    is."""

    # ── What the prediction does to the sky (null where not measured) ──
    sky_mean_shift_arcsec = qv.LargeListColumn(qv.Float64Column(), nullable=True)
    """The sky mean shift of this candidate's predicted position under the prior
    support, per observed axis (longitude times cosine of latitude, latitude): two
    numbers in arcseconds, or null. Under :attr:`UncertaintyMethod.SECOND_ORDER` it is
    the second-order :math:`\\tfrac12 \\operatorname{tr}(H \\Sigma_0)`; under the sampled
    methods it is the weighted mean of the flown members' sky displacement minus the
    nominal prediction. Null under :attr:`UncertaintyMethod.FIRST_ORDER` and on a radar
    candidate (not measured, never zero). A diagnostic only: it never enters the
    posterior."""
    curvature_index = qv.LargeListColumn(qv.Float64Column(), nullable=True)
    """The curvature index of this candidate's predicted observable under the prior
    covariance, per observed axis (optical: longitude times cosine of latitude, latitude;
    radar: delay, Doppler): two dimensionless numbers, the ratio of the curvature 1 sigma
    to the linear 1 sigma, or null. A prior-support validity number, not an error ranking.
    Null unless the plan ran :attr:`UncertaintyMethod.SECOND_ORDER` (not measured, never
    zero)."""

    # ── How the candidate was weighted (null on radar rows) ─────
    sigma_ra_stated_arcsec = qv.Float64Column(nullable=True)
    """The RA·cosδ 1σ the candidate states (arcsec). Null on a radar row, which is
    weighted at its own Cramér-Rao σ."""
    sigma_dec_stated_arcsec = qv.Float64Column(nullable=True)
    """The Dec 1σ the candidate states (arcsec). Null on a radar row."""
    sigma_ra_used_arcsec = qv.Float64Column(nullable=True)
    """The RA·cosδ 1σ the fold weighted the candidate with (arcsec), every
    weighting layer folded in. Null on a radar row."""
    sigma_dec_used_arcsec = qv.Float64Column(nullable=True)
    """The Dec 1σ the fold weighted the candidate with (arcsec). Null on a radar
    row."""
    sigma_scale_applied = qv.Float64Column(nullable=True)
    """The factor the base σ was inflated by to reach the σ used (the observatory
    rule's scale times the nightly factor); 1 when no layer scaled it. Null on a
    radar row."""
    sigma_source = qv.LargeStringColumn(nullable=True)
    """Which branch of the weighting supplied the base σ: ``"reported"``,
    ``"preset"``, ``"layer"`` or ``"default"``. Null on a radar row."""
    weighting_catalog = qv.LargeStringColumn(nullable=True)
    """The catalogue the row stated to the weighting; null when it states none and
    on a radar row."""
    weighting_program = qv.LargeStringColumn(nullable=True)
    """The program code the row stated to the weighting; null when it states none
    and on a radar row."""

    # ── Selection helpers ─────────────────────────────────

    def observable_only(self) -> PlanCandidates:
        """Rows with ``observable == True``.

        .. warning::

           This filters **rows, not information**. Every candidate was
           folded regardless of its verdict, so a surviving row's
           ``cumulative_*`` columns still contain the contributions of
           the rows this dropped, and :attr:`PlanResult.posterior` still
           prices the whole submitted plan. To price the observable
           subset, rebuild ``planned`` without the unobservable
           candidates and call :func:`empyrean.evaluate_plan` again.
        """
        return self.apply_mask(self.column("observable"))

    def select_station(self, obs_codes: str | Sequence[str]) -> PlanCandidates:
        """Rows from one or more observatory / receive-station codes."""
        codes = [obs_codes] if isinstance(obs_codes, str) else list(obs_codes)
        mask = _is_in(self.column("obs_code"), value_set=pa.array(codes))
        return self.apply_mask(mask)

    def best_by_information_gain(self, n: int = 10) -> PlanCandidates:
        """Top-``n`` rows by :attr:`marginal_volume_reduction`, **in rank
        order**, the best candidate first, not table order.

        The metric is a *reduction factor*, so smaller is better: a
        candidate that halves the generalized variance ranks above one
        that barely moves it. NaN rows sort last. Ties keep their
        relative table order.

        .. warning::

           The gains are **order-conditional**. The engine folds
           candidates in ascending epoch order and measures each against
           the covariance that already contains every earlier one, so a
           later candidate is scored against a tighter prior and reports
           a smaller gain. Two identical observations do not score
           identically. This ranks conditional contributions within one
           campaign; to compare candidates head to head, evaluate a
           separate one-candidate plan for each.
        """
        gain = self.marginal_volume_reduction.to_numpy(zero_copy_only=False)
        # argsort is stable, and NaN sorts to the end already; replace it
        # with +inf so a NaN never outranks a real reduction factor.
        order = np.argsort(np.nan_to_num(gain, nan=np.inf), kind="stable")
        # `take` preserves the order of the indices it is handed;
        # `apply_mask` would return the same rows in table order and
        # quietly break the ranking this method promises. The index array
        # is typed explicitly so an empty table takes an empty *int64*
        # array rather than a null-typed one arrow has no kernel for.
        return self.take(pa.array(order[:n], type=pa.int64()))


class PlanEphemeris(qv.Table):
    """Predicted sky position at each optical candidate's epoch.

    One row per optical candidate, in chronological order; an optical
    :class:`PlanCandidates` row's ``index`` is its row here. Empty for a
    radar-only plan (radar candidates carry no sky-plane prediction).

    Mirrors a vector of ``empyrean::PlanEphemerisPoint``. The epoch is
    carried as an :class:`Epochs` sub-table (always emitted in TDB)
    rather than a raw MJD float, so consumers can do
    ``eph.epochs.to_utc()`` and get back the same row alignment.
    """

    epochs = Epochs.as_column()
    """Prediction epoch."""
    ra_deg = qv.Float64Column()
    """Predicted topocentric right ascension (degrees, ICRF)."""
    dec_deg = qv.Float64Column()
    """Predicted topocentric declination (degrees, ICRF)."""


# ── The destruction probability, and what the plan qualifies
# ───────────
#
# ``destruction_probability`` is the best estimate; ``destruction_probability_upper`` is the
# bound decisions read, equal to it unless the object is captured, or an encounter's
# target-plane covariance is stretched so far that its determinant is rounding error and the
# bound also covers the minor axis the rounding hides. Rows are affected from an encounter's
# ``onset_epoch``, which inside a capture can come before or after the encounter named. "Not
# measured" never reads as zero.


@dataclass(frozen=True)
class SurvivalCensus:
    """The count of a Monte Carlo census: members drawn, destroyed at a
    body's loss surface (the body's surface plus its modelled atmosphere)
    and surviving."""

    drawn: int
    destroyed: int
    survived: int


@dataclass(frozen=True)
class PlanPossibleDestruction:
    """The destruction probability at one encounter, as a plan counts
    it.

    The products the encounter qualifies begin at ``onset_epoch_mjd_tdb``,
    which can come before ``epoch_mjd_tdb``. A member destroyed on both legs
    counts at each leg's encounter, so the encounters' probabilities do not
    add up to the plan's across legs. ``leg`` is ``"forward"`` or
    ``"backward"`` of the prior's epoch."""

    body: str
    epoch_mjd_tdb: float
    onset_epoch_mjd_tdb: float
    leg: str
    destruction_probability: float
    destruction_probability_upper: float
    rung: CovarianceKind


@dataclass(frozen=True)
class PlanSurvival:
    """What a plan's encounters may have destroyed of the object, in
    its scope.

    ``destruction_probability`` is the best estimate of the destruction probability before
    any date the plan reads, a member destroyed on both legs counted once;
    ``destruction_probability_upper`` is the bound the decisions read. ``conditioned`` is
    ``True`` when the plan's covariances are conditioned on survival; ``census`` is a
    Monte Carlo plan's count (``None`` on a moment rung)."""

    encounters: tuple[PlanPossibleDestruction, ...]
    destruction_probability: float
    destruction_probability_upper: float
    conditioned: bool
    census: SurvivalCensus | None = None


@dataclass(frozen=True)
class SurvivalWindow:
    """The epochs (MJD TDB) a survival-conditioned set was conditioned
    through, one per leg of the prior's epoch; ``None`` for a leg the plan
    reads nothing on."""

    forward_mjd_tdb: float | None
    backward_mjd_tdb: float | None


@dataclass(frozen=True)
class EscalationTrigger:
    """One certifier that condemned a cheaper rung for an ``Auto`` plan.

    ``kind`` is ``"measurement_curvature"`` (``kappa_probe``), ``"transport_curvature"``
    (``kappa_2``, ``kappa_3``; ``None`` where not measured), ``"destruction_probability"``
    (``epoch_mjd_tdb``, ``body``, ``destruction_probability``,
    ``destruction_probability_upper``), ``"sigma_node_struck"`` (``node``, ``epoch_mjd_tdb``,
    ``body``) or ``"engine_certification"``: the engine's own certification climbed a row, and
    ``climb`` (``"row_verdict"``, ``"component_verdict"``, ``"rows_past_possible_destruction"``
    or ``"destruction_probability_not_measured"``) says why, with the fields that climb carries.
    A field the kind lacks is ``None``."""

    kind: str
    kappa_probe: float | None = None
    kappa_2: float | None = None
    kappa_3: float | None = None
    epoch_mjd_tdb: float | None = None
    body: str | None = None
    destruction_probability: float | None = None
    destruction_probability_upper: float | None = None
    node: int | None = None
    climb: str | None = None
    climb_component: int | None = None
    climb_index: ExpansionIndex | None = None

    @classmethod
    def _from_wire(cls, d: dict[str, Any]) -> EscalationTrigger:
        kind = str(d["kind"])
        if kind == "engine_certification":
            index = None
            if d.get("climb_index_verdict") is not None:
                index = ExpansionIndex(
                    verdict=str(d["climb_index_verdict"]),
                    kind=d.get("climb_index_kind"),
                    first=d.get("climb_index_first"),
                    second=d.get("climb_index_second"),
                )
            return cls(
                kind=kind,
                climb=d.get("climb"),
                climb_component=d.get("climb_component"),
                climb_index=index,
                epoch_mjd_tdb=d.get("climb_encounter_epoch_mjd_tdb"),
                body=d.get("climb_body"),
                destruction_probability=d.get("climb_destruction_probability"),
                destruction_probability_upper=d.get("climb_destruction_probability_upper"),
            )
        return cls(
            kind=kind,
            kappa_probe=d.get("kappa_probe"),
            kappa_2=d.get("kappa_2"),
            kappa_3=d.get("kappa_3"),
            epoch_mjd_tdb=d.get("epoch_mjd_tdb"),
            body=d.get("body"),
            destruction_probability=d.get("destruction_probability"),
            destruction_probability_upper=d.get("destruction_probability_upper"),
            node=d.get("node"),
        )


@dataclass(frozen=True)
class PlanBranchGain:
    """One outcome of a plan's expected gain. ``through`` is the
    chronological index of the last candidate the branch observes, ``None``
    when its members are destroyed before the first; ``weight`` is the
    branch's probability (the weights sum to 1); ``gain_nats`` its gain
    (negative is information). :attr:`PlanResult.log_det_gain` is the
    expectation over the branches."""

    through: int | None
    weight: float
    gain_nats: float


@dataclass(frozen=True)
class DetectionInformation:
    """The information in whether the object is seen at all, beyond the
    branch gains: not modelled without a detection model, so not counted in
    :attr:`PlanResult.log_det_gain`. ``bound_nats`` is its upper bound, the
    entropy of the branch weights (zero with one branch)."""

    bound_nats: float

    @property
    def modelled(self) -> bool:
        """Always ``False``: the planner has no detection model."""
        return False


@dataclass(frozen=True)
class PlanProduct:
    """A product of a plan a warning qualifies: ``kind`` is ``"candidate"``
    (with its ``candidate_index``), ``"report_pair"`` or
    ``"encounter_block"``."""

    kind: str
    candidate_index: int | None = None


@dataclass(frozen=True)
class PlanningWarning:
    """A qualifier the plan raised on a posterior it published itself.

    ``kind`` is ``"monte_carlo_conditioned_on_survival"`` (``stage``, ``candidate_index``,
    ``epoch_mjd_tdb`` and the three sample counts),
    ``"monte_carlo_conditioned_on_physical_history"`` (``members_conditioned``,
    ``members_total``, ``egress_epoch_mjd_tdb``, ``body``),
    ``"products_past_possible_destruction"`` or
    ``"products_destruction_probability_not_measured"``. The last two name an encounter
    (``encounter_epoch_mjd_tdb``, ``body``, ``rung``) and the ``products`` they qualify; the
    first also states the best estimate ``destruction_probability`` and the bound
    ``destruction_probability_upper`` and the ``onset_epoch_mjd_tdb`` the products begin at,
    which inside a capture can come before or after the encounter. A perigee that was not
    measured states no destruction probability: not measured is never zero. ``message`` is the
    plan's words. A field the kind lacks is ``None``."""

    kind: str
    message: str
    stage: str | None = None
    candidate_index: int | None = None
    epoch_mjd_tdb: float | None = None
    samples_survived: int | None = None
    samples_impacted: int | None = None
    samples_expected: int | None = None
    members_conditioned: int | None = None
    members_total: int | None = None
    egress_epoch_mjd_tdb: float | None = None
    encounter_epoch_mjd_tdb: float | None = None
    onset_epoch_mjd_tdb: float | None = None
    body: str | None = None
    destruction_probability: float | None = None
    destruction_probability_upper: float | None = None
    rung: CovarianceKind | None = None
    products: tuple[PlanProduct, ...] = ()


@dataclass
class PlanResult:
    """The result of evaluating an observation plan.

    Three tables describe the run, plus the two scalars that label it::

        plan = evaluate_plan(orbit, planned)
        plan.metrics.posterior().position_sigma_km[0].as_py()
        plan.candidates.best_by_information_gain(3).obs_code.to_pylist()

    Mirrors ``empyrean::PlanResult``.
    """

    orbit_id: str
    """Orbit identifier the plan was evaluated for."""
    metrics: PlanMetrics
    """Two rows: the covariance before any of the candidates and after
    **every** candidate submitted, observable or not."""
    candidates: PlanCandidates
    """Per-candidate information gain, in ascending epoch order rather
    than the order the candidates were supplied in."""
    ephemeris: PlanEphemeris
    """Predicted sky position for each optical candidate."""
    active_width: int
    """Width of the solve-for set. 6 for an orbit that declares no
    parameter, and 6 plus its declared axes otherwise; see the Notes on
    :func:`empyrean.evaluate_plan`."""
    log_det_gain: float
    """Epoch-invariant prior→posterior change in the absolute 6×6
    state-block :math:`\\ln \\det \\Sigma` (nats), formed once at the
    prior epoch: negative when the planned observations shrink the
    covariance volume, and :math:`\\exp(\\mathrm{gain}/6)` is the
    whole-plan 1σ-volume ratio. Always finite, reached before any
    transport, so it stays available even when :attr:`PlanMetrics.log_det`
    is withheld (NaN) past a nonlinear transport.

    The score is the expectation over the outcomes: the sum, over
    :attr:`branch_gains`, of each branch's weight times its gain. A plan with
    no encounter that may destroy the object has one branch of weight 1 and
    the score is that branch's gain; past an encounter that may have destroyed
    it the object may be destroyed before a candidate, and the score weighs
    what each outcome would have taught. The information in whether the object
    is seen at all is not counted (:attr:`detection_information` bounds it).

    For an object the Earth captures, the score under
    :attr:`UncertaintyMethod.FIRST_ORDER` is an approximation, because each
    branch's own gain is first order's; plan such an object with
    :attr:`UncertaintyMethod.AUTO` or Monte Carlo. On the captured orbit of the
    plan tests (a geocentric ellipse of 120 km perigee altitude and 100,000 km
    apogee, one optical observation a day after the epoch) first order scores
    -19.86 nats, ``AUTO`` scores -19.28 (it resolves to Monte Carlo) and Monte
    Carlo with 2000 samples scores -19.28; the branch that survives gains
    -22.05 nats at first order and -21.45 under Monte Carlo."""
    report_epoch: Epochs
    """The epoch (TDB, one row) the covariance-bearing fields (the prior, the posterior
    and every candidate's cumulative metrics) are reported at."""
    prior_epoch: Epochs
    """The prior's own epoch (TDB, one row), so a transport is visible from the result
    alone; equal to :attr:`report_epoch` when no transport ran."""
    resolved_method: CovarianceKind = CovarianceKind.LINEAR
    """The covariance kind the fold resolved to and reported the metrics
    under. :attr:`UncertaintyMethod.FIRST_ORDER` resolves to
    :attr:`CovarianceKind.LINEAR`; ``SECOND_ORDER`` / ``SIGMA_POINT`` /
    ``MONTE_CARLO`` to their own kinds; :attr:`UncertaintyMethod.AUTO` is
    reported as the kind it ran, never as ``AUTO``. It is the box the
    search is sized to, so a sampled transport's withheld
    :attr:`PlanMetrics.log_det` reads under this same kind."""
    resolved_report_method: CovarianceKind = CovarianceKind.LINEAR
    """The kind the report-epoch products were read under, which can sit
    above :attr:`resolved_method` (the fold's own kind): an ``Auto`` plan that
    landed on Monte Carlo for a destruction probability reports it here."""
    survival: PlanSurvival | None = None
    """What the plan's encounters may have destroyed of the object:
    ``destruction_probability`` is the best estimate and ``destruction_probability_upper``
    is the bound decisions read, equal to it unless the object is captured, or an
    encounter's target-plane covariance is stretched so far that its determinant is
    rounding error, when the bound also covers the minor axis the rounding hides. ``None``
    for a plan with no encounter that may have destroyed the object with a probability too
    large for a Gaussian (a clean plan), never a zero probability."""
    escalation_triggers: tuple[EscalationTrigger, ...] = ()
    """Every certifier that condemned a cheaper rung for an ``Auto`` plan,
    never only the first. Empty under an explicit method."""
    conditioned_through: SurvivalWindow | None = None
    """The epochs a survival-conditioned set was conditioned through; ``None``
    when no set was conditioned."""
    posterior_support_census: SurvivalCensus | None = None
    """The census of the set the posterior was folded over, when one was
    taken."""
    branch_gains: tuple[PlanBranchGain, ...] = ()
    """The outcomes :attr:`log_det_gain` is the expectation over: the
    survivors' branch and one per encounter that may have destroyed the
    object (one branch of weight 1 on a plan with no such encounter)."""
    prior_sigma_a2: float | None = None
    """The prior 1 sigma on the transverse Yarkovsky coefficient A2 (au/day^2). ``None``
    for a state-only plan, where A2 is not in the solve-for set
    (:attr:`active_width` ``== 6``), never zero."""
    posterior_sigma_a2: float | None = None
    """The posterior 1 sigma on A2 after every planned observation (au/day^2). ``None``
    for a state-only plan."""
    detection_information: DetectionInformation = field(
        default_factory=lambda: DetectionInformation(bound_nats=0.0)
    )
    """What observing whether the object survived would add: not modelled
    without a detection model, published as its bound."""
    planning_warnings: tuple[PlanningWarning, ...] = ()
    """What the plan qualified on the posterior it published, each with its
    words."""
    warnings: PropagationWarnings = field(default_factory=PropagationWarnings.empty)
    """The engine's propagation warnings that qualify the plan's input or a
    sampled product it published, one row per warning in the engine's order,
    typed as :attr:`PropagationResult.warnings` is: a member set drawn through
    the clamped eigen square root of a covariance with no Cholesky factor
    (``monte_carlo_members_from_eigen_factor``,
    ``sigma_point_nodes_from_eigen_factor``), or an input that carried a first
    moment (``input_recentred_on_first_moment``). Empty when the engine raised
    none. The plan's own destruction-probability statements are not here: they are
    :attr:`survival` and :attr:`planning_warnings`."""


# ── Visibility night product (compute_visibility) ────────────────────


class VisibilityPoints(qv.Table):
    """Per-epoch observability: one row per orbit × observatory × grid
    epoch. Mirrors ``empyrean::VisibilityPoint`` field for field.

    :attr:`observable` is the conjunction of **all four** gates
    (:attr:`elongation_ok`, :attr:`magnitude_ok`, :attr:`elevation_ok`,
    :attr:`darkness_ok`), not elongation alone; this is the site-aware
    verdict the plan-evaluation :attr:`PlanCandidates.observable` cannot
    give (that seam reads no elevation or darkness). A not-applicable
    magnitude (:attr:`mag` null) sets :attr:`magnitude_ok` ``False``, never
    a vacuous pass. Elevation / sun altitude / Moon columns are null for a
    horizonless observer (the gate passes vacuously there)."""

    orbit_id = qv.LargeStringColumn()
    obs_code = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    solar_elongation_deg = qv.Float64Column()
    elevation_deg = qv.Float64Column(nullable=True)
    sun_altitude_deg = qv.Float64Column(nullable=True)
    observable = qv.BooleanColumn()
    elongation_ok = qv.BooleanColumn()
    mag = qv.Float64Column(nullable=True)
    magnitude_ok = qv.BooleanColumn()
    elevation_ok = qv.BooleanColumn()
    darkness_ok = qv.BooleanColumn()
    moon_altitude_deg = qv.Float64Column(nullable=True)
    moon_azimuth_deg = qv.Float64Column(nullable=True)
    moon_illuminated_fraction = qv.Float64Column(nullable=True)
    lunar_elongation_deg = qv.Float64Column()
    covariance_kind = qv.LargeStringColumn(nullable=True)
    """The kind of the sky covariance this row was delivered with; null when
    the row carries none. Under ``Auto`` each row is certified on its own, so
    the kinds of one survey can differ by row."""
    destruction_probability = qv.Float64Column(nullable=True)
    """The best estimate of the destruction probability before this row's
    emission epoch; null on a row past no encounter that may have destroyed
    the object with a probability too large for a Gaussian, never zero."""
    destruction_probability_upper = qv.Float64Column(nullable=True)
    """The bound the decisions read; equal to :attr:`destruction_probability` unless the
    object is captured, or an encounter's target-plane covariance is stretched so far
    that its determinant is rounding error and the bound also covers the minor axis the
    rounding hides."""
    destruction_probability_rung = qv.LargeStringColumn(nullable=True)
    """The covariance kind the probability was read on."""
    destruction_probability_conditioned = qv.BooleanColumn(nullable=True)
    """``True`` when the row's covariance is conditioned on survival."""


class VisibilityWindows(qv.Table):
    """Contiguous observable windows. Mirrors ``empyrean::VisibilityWindow``.

    A row with :attr:`night_index` ``-1`` is a whole-survey window; a
    non-negative index is that night's interval (boundaries bisection-refined
    to one second), joining to :class:`Nights` on ``(orbit_id, obs_code,
    night_index)``. :attr:`closing_gate` is ``"elongation"`` / ``"magnitude"``
    / ``"elevation"`` / ``"darkness"`` / ``"end_of_night"`` or null."""

    orbit_id = qv.LargeStringColumn()
    obs_code = qv.LargeStringColumn()
    night_index = qv.Int64Column()
    start_epochs = Epochs.as_column()
    end_epochs = Epochs.as_column()
    peak_elongation_deg = qv.Float64Column()
    brightest_mag = qv.Float64Column(nullable=True)
    hours_observable = qv.Float64Column()
    max_altitude_deg = qv.Float64Column(nullable=True)
    max_altitude_epochs = Epochs.as_column()
    closing_gate = qv.LargeStringColumn(nullable=True)


class Nights(qv.Table):
    """The structure of one local night at one observatory: one row per
    orbit × observatory × local night. Mirrors ``empyrean::Night``.

    The two solar-noon epochs always carry a value; the nine twilight /
    midnight epochs are null for a polar case or a surveyed span that did not
    reach the crossing (with the reason in :attr:`note`). The night's
    observable intervals are the :class:`VisibilityWindows` rows sharing its
    ``(orbit_id, obs_code, night_index)``; its anchors are the
    :class:`VisibilityAnchors` rows."""

    orbit_id = qv.LargeStringColumn()
    obs_code = qv.LargeStringColumn()
    night_index = qv.Int64Column()
    local_date_year = qv.Int64Column()
    local_date_month = qv.Int64Column()
    local_date_day = qv.Int64Column()
    noon_start_epochs = Epochs.as_column()
    noon_end_epochs = Epochs.as_column()
    sunset_epochs = Epochs.as_column()
    civil_dusk_epochs = Epochs.as_column()
    nautical_dusk_epochs = Epochs.as_column()
    astronomical_dusk_epochs = Epochs.as_column()
    local_solar_midnight_epochs = Epochs.as_column()
    astronomical_dawn_epochs = Epochs.as_column()
    nautical_dawn_epochs = Epochs.as_column()
    civil_dawn_epochs = Epochs.as_column()
    sunrise_epochs = Epochs.as_column()
    note = qv.LargeStringColumn(nullable=True)


class VisibilityAnchors(qv.Table):
    """Night anchors: one row per (night, policy). Mirrors ``empyrean::Anchor``
    with its :class:`~empyrean.AnchorCircumstances` flattened.

    :attr:`policy` is ``"nearest_observable_to_midnight"`` / ``"midnight"`` /
    ``"transit"`` / ``"explicit_utc"``. An anchor with no epoch this night
    carries a null :attr:`epoch_mjd_tdb` and null circumstances. The sky
    covariance rides as :attr:`joint`, the same
    :class:`~empyrean.orbits.joint.PackedJoints` packed-lower-triangle column
    the ephemeris rows carry (null when the orbit has no covariance)."""

    orbit_id = qv.LargeStringColumn()
    obs_code = qv.LargeStringColumn()
    night_index = qv.Int64Column()
    policy = qv.LargeStringColumn()
    epochs = Epochs.as_column()
    observable = qv.BooleanColumn()
    altitude_deg = qv.Float64Column(nullable=True)
    azimuth_deg = qv.Float64Column(nullable=True)
    sun_altitude_deg = qv.Float64Column(nullable=True)
    solar_elongation_deg = qv.Float64Column(nullable=True)
    phase_angle_deg = qv.Float64Column(nullable=True)
    lunar_elongation_deg = qv.Float64Column(nullable=True)
    moon_altitude_deg = qv.Float64Column(nullable=True)
    moon_illuminated_fraction = qv.Float64Column(nullable=True)
    mag = qv.Float64Column(nullable=True)
    sigma_mag = qv.Float64Column(nullable=True)
    sky_rate = qv.Float64Column(nullable=True)
    position_angle_deg = qv.Float64Column(nullable=True)
    hour_angle_deg = qv.Float64Column(nullable=True)
    sky_covariance_kind = qv.LargeStringColumn(nullable=True)
    joint = PackedJoints.as_column(nullable=True)


class ObservatorySummary(qv.Table):
    """Per-observatory survey provenance: one row per orbit × observatory.

    :attr:`note` says why :class:`Nights` is empty when it is for a
    structural reason (a horizonless or space-based observer). The resolved
    covariance method and the Earth-orientation summary are survey-wide (per
    orbit) and replicated onto each observatory for a per-observatory view."""

    orbit_id = qv.LargeStringColumn()
    obs_code = qv.LargeStringColumn()
    note = qv.LargeStringColumn(nullable=True)
    resolved_method = qv.LargeStringColumn()
    earth_orientation_present = qv.BooleanColumn()
    earth_orientation_bpc_epochs = qv.Int64Column()
    earth_orientation_analytic_iau_2006_epochs = qv.Int64Column()


@dataclass
class VisibilityResult:
    """The result of :func:`empyrean.compute_visibility`: four quivr tables
    plus the per-observatory survey provenance.

    The tables join on ``orbit_id`` / ``obs_code`` (and ``night_index`` for
    the night's windows and anchors), so one object's survey from one site is
    a set of filters away."""

    points: VisibilityPoints
    windows: VisibilityWindows
    nights: Nights
    anchors: VisibilityAnchors
    observatories: ObservatorySummary
