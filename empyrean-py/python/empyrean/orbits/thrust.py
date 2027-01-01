"""Continuous-thrust inputs: steering law, thrust arcs, and thrust
parameters for low-thrust / finite-burn propagation.

These dataclasses are the Python mirror of the engine's thrust surface.
Attach a :class:`ThrustParams` to an orbit at propagation time via the
``thrust_arcs`` keyword of :func:`empyrean.propagate`, one entry per
orbit, positionally aligned with the orbit batch (pass ``None`` for the
gravity / non-grav-only orbits). Field names, units, and semantics match
the engine one-for-one so a thrust arc round-trips without renaming or
reshaping.

The same record is what a burn fit takes: ``thrust_arcs=`` on
:func:`empyrean.determine` (a dict keyed as ``initial_orbits``),
:func:`empyrean.refine` and :func:`empyrean.evaluate` (one
:class:`ThrustParams`). The fit's
:attr:`~empyrean.DetermineResult.thrust` is the record it solved, and
``propagate(fit.orbit, epochs, thrust_arcs=[fit.thrust])`` flies it. A burn's
prior and posterior ride the orbit's packed joint (its thrust axes), so a
fitted orbit is flown, refit or planned with its record or refused by name.

The acceleration during an arc is

.. math::

    \\mathbf{a}(t) = \\sigma(t)\\,\\frac{F}{m(t)}\\,\\hat{d}

with a smooth :math:`\\tanh` switch :math:`\\sigma(t)` whose width is set
by :attr:`ThrustArc.sharpness`, steering direction :math:`\\hat{d}` from
:attr:`ThrustArc.steering`, and mass :math:`m(t)` that depletes when
:attr:`ThrustArc.isp_s` is set:

.. math::

    m(t) = m_0 - \\frac{F}{I_{sp}\\,g_0}\\,(t - t_\\text{start}).

Example
-------
>>> from empyrean import Origin
>>> from empyrean.orbits.thrust import (
...     ConstantRTN,
...     ThrustArc,
...     ThrustParams,
... )
>>> arc = ThrustArc(
...     start_mjd=59000.0,
...     end_mjd=59010.0,
...     scale="tdb",
...     thrust_n=1000.0,
...     mass_kg=1000.0,
...     steering=ConstantRTN(alpha_rad=0.1, beta_rad=0.2),
...     sharpness=100.0,
...     central_body=Origin.SUN,
... )
>>> params = ThrustParams(arcs=[arc])
"""

from __future__ import annotations

from dataclasses import dataclass, field

from empyrean.coordinates.enums import Frame, Origin
from empyrean.coordinates.epoch import _scale_str

__all__ = [
    "ConstantRTN",
    "InertialFixed",
    "SteeringLaw",
    "ThrustArc",
    "ThrustParams",
    "VelocityTangent",
]


def _thrust_frame(value: object, what: str) -> str:
    """Normalize a thrust frame to ``"icrf"`` or ``"ecliptic_j2000"``.

    A thrust record states the frame of every direction it carries, with no
    default: the same components point two ways in the two frames. Accepts a
    :class:`~empyrean.Frame` or a case-insensitive string (``"eclipticj2000"``
    is read as ``"ecliptic_j2000"``); any other frame, ``None`` included, is
    refused by name.
    """
    if isinstance(value, Frame):
        value = value.value
    if isinstance(value, str):
        text = value.lower().replace("-", "_")
        if text == "icrf":
            return "icrf"
        if text in ("ecliptic_j2000", "eclipticj2000"):
            return "ecliptic_j2000"
    raise ValueError(
        f"{what} must be 'icrf' or 'ecliptic_j2000' (a thrust record has no default "
        f"frame, and a frame that turns with the Earth has no fixed axes); got {value!r}"
    )


@dataclass(frozen=True)
class ConstantRTN:
    """Constant RTN steering angles relative to the arc's central body.

    The thrust direction is

    .. math::

        \\hat{d} = \\cos\\beta\\cos\\alpha\\;\\hat{R}
                 + \\cos\\beta\\sin\\alpha\\;\\hat{T}
                 + \\sin\\beta\\;\\hat{N}

    where :math:`\\alpha` is the in-plane angle (radial toward transverse)
    and :math:`\\beta` is the out-of-plane angle (toward orbit normal).
    """

    alpha_rad: float
    """In-plane angle from radial toward transverse (radians)."""
    beta_rad: float
    """Out-of-plane angle toward orbit normal (radians)."""


@dataclass(frozen=True)
class VelocityTangent:
    """Thrust aligned with the velocity vector relative to the central
    body: :math:`\\hat{d} = \\hat{v}_\\text{body}`."""


@dataclass(frozen=True)
class InertialFixed:
    """Fixed direction in an inertial frame (normalized internally).

    The frame is required: the same components point two ways in ICRF and in
    the ecliptic. ``InertialFixed(direction=(x, y, z), frame="icrf")``.
    """

    direction: tuple[float, float, float]
    """Direction vector, components in :attr:`frame`; normalized by the engine."""
    frame: str
    """The frame :attr:`direction` is stated in: ``"icrf"`` or
    ``"ecliptic_j2000"`` (a :class:`~empyrean.Frame` is accepted). No default."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "frame", _thrust_frame(self.frame, "InertialFixed.frame"))


# The steering law is one of the three variants above. The Python class
# name of the variant is the discriminant the binding reads when it
# rebuilds the engine's `SteeringLaw` enum.
SteeringLaw = ConstantRTN | VelocityTangent | InertialFixed


@dataclass
class ThrustArc:
    """A single continuous-thrust arc with smooth on/off switching and
    optional mass depletion."""

    start_mjd: float
    """Arc start epoch, MJD in :attr:`scale`."""
    end_mjd: float
    """Arc end epoch, MJD in :attr:`scale`."""
    scale: str
    """Time scale of :attr:`start_mjd` / :attr:`end_mjd`: ``"utc"`` or
    ``"tdb"``. Required and unabbreviated. An arc time is a modelling
    statement, so the scale is stated here rather than fixed by the field
    name. Mirrors the CLI thrust JSON (``start_mjd`` / ``end_mjd`` +
    ``scale``) and the Rust ``Epoch`` inputs; converted to TDB once at the
    FFI boundary."""
    thrust_n: float
    """Engine thrust force in Newtons."""
    mass_kg: float
    """Spacecraft mass at arc start in kilograms."""
    steering: SteeringLaw
    """Steering law for this arc."""
    sharpness: float
    r""":math:`\tanh` switching sharpness (1/days). Higher values give
    sharper on/off transitions (closer to bang-bang). Typical values:
    1000-10000 for burns of minutes, 100 for multi-hour arcs."""
    central_body: Origin
    """Central body for the RTN / velocity-tangent frame reference. The
    spacecraft state is expressed relative to this body before the thrust
    direction is computed, e.g. ``Origin.EARTH`` for geocentric arcs,
    ``Origin.SUN`` for heliocentric ones."""
    isp_s: float | None = None
    r"""Specific impulse in seconds. When set, mass depletes linearly
    during the burn at :math:`\dot m = F/(I_{sp}\,g_0)`; ``None`` holds
    mass constant."""

    def __post_init__(self) -> None:
        # Normalize and validate the scale at construction so a bad scale
        # fails here with a clear message, not deep in the FFI. Accepts a
        # TimeScale enum or a case-insensitive string, like Epochs.
        self.scale = _scale_str(self.scale)


@dataclass
class ThrustParams:
    """Thrust parameters for one orbit: thrust arcs plus optional
    :math:`\\Delta v` targeting corrections.

    Arc / correction length mismatches surface loudly as an exception
    during propagation, never silently repaired or dropped. The burn
    prior rides the orbit's packed joint covariance.
    """

    arcs: list[ThrustArc]
    """Ordered list of thrust arcs. May overlap in time."""
    dv_corrections: list[tuple[float, float, float]] = field(default_factory=list)
    r"""Per-arc :math:`\Delta v` corrections (au/day) for targeting,
    positional with :attr:`arcs`. Each is applied as a constant inertial
    acceleration during its arc's window; when seeded as Jet variables it
    provides :math:`\partial\text{state}/\partial\Delta v`. Empty = no
    corrections."""
    dv_frame: str | None = None
    r"""The frame :attr:`dv_corrections` are stated in: ``"icrf"`` or
    ``"ecliptic_j2000"``. Required whenever :attr:`dv_corrections` is not
    empty, with no default: a correction is a different acceleration in space
    in the two frames. A fit states the frame of the corrections it returns."""

    def __post_init__(self) -> None:
        if self.dv_frame is not None:
            self.dv_frame = _thrust_frame(self.dv_frame, "ThrustParams.dv_frame")
        elif self.dv_corrections:
            raise ValueError(
                "ThrustParams.dv_frame is required with dv_corrections: state the frame "
                "the corrections are in, 'icrf' or 'ecliptic_j2000' (there is no default)"
            )
