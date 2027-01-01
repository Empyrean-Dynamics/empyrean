"""Coordinate transformations between representations and frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import quivr as qv

from empyrean._convert import (
    _CLASS_TO_REP,
    AnyCoordinates,
    AnyOrbits,
    arrays_to_coordinates,
    coordinates_to_arrays,
    frame_to_int,
    orbit_batch_dict_to_orbits,
    orbits_to_orbit_batch_dict,
    origin_to_naif,
    origins_to_naif,
    rep_to_int,
)
from empyrean.coordinates.coordinates import (
    CartesianCoordinates,
    CometaryCoordinates,
    KeplerianCoordinates,
    SphericalCoordinates,
)
from empyrean.coordinates.enums import Frame, Origin
from empyrean.orbits.orbits import (
    CartesianOrbits,
    CometaryOrbits,
    KeplerianOrbits,
    SphericalOrbits,
)
from empyrean.propagation.warnings import PropagationWarnings, build_propagation_warnings


@dataclass
class TransformedCoordinates:
    """The result of :func:`transform_coordinates`: the transformed
    coordinates beside the typed warnings the transform raised.

    Attributes
    ----------
    coordinates : Cartesian / Keplerian / Cometary / SphericalCoordinates
        The transformed states, in input order.
    warnings : PropagationWarnings
        The typed warnings the transform raised, one row per warning in the
        engine's order. Zero rows is a transform that raised none.
    """

    coordinates: AnyCoordinates
    warnings: PropagationWarnings = field(default_factory=PropagationWarnings.empty)


@dataclass
class TransformResult:
    """The result of :func:`transform_orbits`: the transformed orbits beside
    the typed warnings the transform raised.

    Attributes
    ----------
    orbits : CartesianOrbits | KeplerianOrbits | CometaryOrbits | SphericalOrbits
        The transformed orbits with the joint covariance transported, in
        input order.
    warnings : PropagationWarnings
        The typed warnings the transform raised, one row per warning in the
        engine's order. Zero rows is a transform that raised none.
    """

    orbits: AnyOrbits
    warnings: PropagationWarnings = field(default_factory=PropagationWarnings.empty)


# Orbit class → representation name, for resolving a ``transform_orbits``
# target given as an :class:`Orbits` class rather than a string.
_ORBIT_CLASS_TO_REP: dict[type, str] = {
    CartesianOrbits: "cartesian",
    KeplerianOrbits: "keplerian",
    CometaryOrbits: "cometary",
    SphericalOrbits: "spherical",
}


def _rows_by_origin(origins: npt.NDArray[np.int32]) -> list[tuple[int, npt.NDArray[np.intp]]]:
    """Group row indices by origin (NAIF ID), in order of first appearance."""
    ids, first = np.unique(origins, return_index=True)
    return [(int(ids[k]), np.flatnonzero(origins == ids[k])) for k in np.argsort(first)]


def _in_input_order(parts: list[Any], groups: list[tuple[int, npt.NDArray[np.intp]]]) -> Any:
    """Join the per-origin results and put every row back at its input position."""
    joined = qv.concatenate(parts)
    order = np.concatenate([rows for _, rows in groups])
    return joined.take(pa.array(np.argsort(order, kind="stable")))


def _join_warnings(parts: list[PropagationWarnings]) -> PropagationWarnings:
    """The warnings of every per-origin transform, in the order the groups ran."""
    return qv.concatenate(parts) if len(parts) > 1 else parts[0]


def transform_coordinates(
    coordinates: AnyCoordinates,
    target: type[
        CartesianCoordinates | KeplerianCoordinates | CometaryCoordinates | SphericalCoordinates
    ]
    | str,
    frame: Frame | str | None = None,
    origin: Origin | str | None = None,
) -> TransformedCoordinates:
    """Transform coordinates to a different representation, frame, or origin.

    Parameters
    ----------
    coordinates : Cartesian / Keplerian / Cometary / SphericalCoordinates
        Input coordinates (quivr table). Angles must be in degrees.
    target : type | str
        Target coordinate class (e.g. ``CartesianCoordinates``) or a
        representation name (``"cartesian"`` / ``"keplerian"`` /
        ``"cometary"`` / ``"spherical"``).
    frame : Frame | str, optional
        Target frame. ``None`` keeps the current frame.
    origin : Origin | str, optional
        Target origin. ``None`` keeps each row's own origin, so a table whose
        rows sit about different origins comes back with each row about the
        origin it had.

    Returns
    -------
    TransformedCoordinates
        ``.coordinates`` is the transformed table (covariance propagated if
        present); ``.warnings`` the typed warnings the transform raised.

    Examples
    --------
    >>> cart = transform_coordinates(cometary_coords, CartesianCoordinates).coordinates
    >>> kep = transform_coordinates(cart, KeplerianCoordinates, frame=Frame.ICRF).coordinates
    """
    # Resolve target representation from class or string
    if isinstance(target, type) and target in _CLASS_TO_REP:
        representation = _CLASS_TO_REP[target]
    elif isinstance(target, str):
        representation = target.lower()
    else:
        raise TypeError(
            f"target must be a coordinate class (e.g. CartesianCoordinates) "
            f"or a string, got {target!r}"
        )

    # Default: keep each row's own frame (a table carries one) and origin.
    target_frame = frame_to_int(frame) if frame is not None else frame_to_int(coordinates.frame)

    arrays = coordinates_to_arrays(coordinates)
    scale = coordinates.epochs.scale

    if origin is not None or len(coordinates) == 0:
        target_origin = origin_to_naif(origin) if origin is not None else 10
        return _transform_arrays(arrays, scale, representation, target_frame, target_origin)

    # No target origin: every row keeps the origin it has, so rows that sit
    # about different origins go to the engine as one call per origin and are
    # put back in input order.
    groups = _rows_by_origin(arrays[-1])
    if len(groups) == 1:
        return _transform_arrays(arrays, scale, representation, target_frame, groups[0][0])
    parts = [
        _transform_arrays(
            tuple(a[rows] for a in arrays), scale, representation, target_frame, target_origin
        )
        for target_origin, rows in groups
    ]
    return TransformedCoordinates(
        coordinates=_in_input_order([p.coordinates for p in parts], groups),
        warnings=_join_warnings([p.warnings for p in parts]),
    )


def _transform_arrays(
    arrays: tuple[npt.NDArray[Any], ...],
    scale: str,
    representation: str,
    target_frame: int,
    target_origin: int,
) -> TransformedCoordinates:
    """One engine call: every row of ``arrays``, as
    :func:`coordinates_to_arrays` returns them, to one target basis."""
    from empyrean._empyrean_rs import _transform_coordinates
    from empyrean.errors import translate_push_errors

    target_rep = rep_to_int(representation)

    # A covariance-bearing state is refused here (the −50 push code); move a
    # covariance between bases with :func:`transform_orbits` instead, which
    # transports the full packed joint. The refusal surfaces through the one
    # translation point as a :class:`~empyrean.PushError` whose variant is
    # :attr:`~empyrean.PushErrorVariant.TRANSFORM_COVARIANCE_UNSUPPORTED`, the
    # same type every packed-joint refusal takes, and whose message names
    # ``transform_orbits``.
    with translate_push_errors():
        result = _transform_coordinates(*arrays, target_rep, target_frame, target_origin)

    # A transform carries no time argument, so the output echoes the input
    # table's scale (same instants, same scale).
    return TransformedCoordinates(
        coordinates=arrays_to_coordinates(result, representation, scale=scale),
        warnings=build_propagation_warnings(result["warnings"]),
    )


def transform_orbits(
    orbits: AnyOrbits,
    target: type[CartesianOrbits | KeplerianOrbits | CometaryOrbits | SphericalOrbits] | str,
    frame: Frame | str | None = None,
    origin: Origin | str | None = None,
) -> TransformResult:
    """Transform a batch of orbits (coordinate state plus its packed joint
    covariance) to a different representation, frame, or origin.

    The orbit's joint is transported through the \\(6 \\times 6\\) Jacobian of
    the transformation; this is the entry point for moving a covariance
    between bases. The state-level :func:`transform_coordinates` transforms
    bare states and refuses a covariance-bearing input, raising a
    :class:`~empyrean.PushError` whose variant is
    :attr:`~empyrean.PushErrorVariant.TRANSFORM_COVARIANCE_UNSUPPORTED`.

    Parameters
    ----------
    orbits : Cartesian / Keplerian / Cometary / SphericalOrbits
        Input orbits (quivr table). Angles must be in degrees.
    target : type | str
        Target orbit class (e.g. ``CartesianOrbits``) or a representation
        name (``"cartesian"`` / ``"keplerian"`` / ``"cometary"`` /
        ``"spherical"``).
    frame : Frame | str, optional
        Target frame. ``None`` keeps the current frame.
    origin : Origin | str, optional
        Target origin. ``None`` keeps each row's own origin, so a table whose
        rows sit about different origins comes back with each row about the
        origin it had.

    Returns
    -------
    TransformResult
        ``.orbits`` is the transformed orbit table with the joint covariance
        transported; ``.warnings`` the typed warnings the transform raised.
        Every orbit keeps its own ``orbit_id`` and ``object_id``. An orbit
        whose ``orbit_id`` is empty comes back named by its row,
        ``orbit_<row>``; an absent ``object_id`` stays absent.
    """
    if isinstance(target, type) and target in _ORBIT_CLASS_TO_REP:
        representation = _ORBIT_CLASS_TO_REP[target]
    elif isinstance(target, type) and target in _CLASS_TO_REP:
        representation = _CLASS_TO_REP[target]
    elif isinstance(target, str):
        representation = target.lower()
    else:
        raise TypeError(
            f"target must be an orbit class (e.g. CartesianOrbits) or a string, got {target!r}"
        )

    # Default: keep each orbit's own frame (a table carries one) and origin.
    target_frame = (
        frame_to_int(frame) if frame is not None else frame_to_int(orbits.coordinates.frame)
    )

    if origin is not None or len(orbits) == 0:
        target_origin = origin_to_naif(origin) if origin is not None else 10
        return _transform_orbits_to(orbits, representation, target_frame, target_origin)

    # No target origin: every orbit keeps the origin it has, so orbits about
    # different origins go to the engine as one call per origin and are put
    # back in input order.
    groups = _rows_by_origin(origins_to_naif(orbits.coordinates.origin))
    if len(groups) == 1:
        return _transform_orbits_to(orbits, representation, target_frame, groups[0][0])
    parts = [
        _transform_orbits_to(
            _named_by_input_row(orbits.take(pa.array(rows)), rows),
            representation,
            target_frame,
            target_origin,
        )
        for target_origin, rows in groups
    ]
    return TransformResult(
        orbits=_in_input_order([p.orbits for p in parts], groups),
        warnings=_join_warnings([p.warnings for p in parts]),
    )


def _named_by_input_row(subset: AnyOrbits, rows: npt.NDArray[np.intp]) -> AnyOrbits:
    """Give an orbit with no ``orbit_id`` the positional name it has in the
    whole batch, so a subset sent alone names it as the whole batch would."""
    ids = [
        oid if oid else f"orbit_{int(row)}"
        for oid, row in zip(subset.orbit_id.to_pylist(), rows, strict=True)
    ]
    return subset.set_column("orbit_id", pa.array(ids, type=pa.large_string()))


def _transform_orbits_to(
    orbits: AnyOrbits,
    representation: str,
    target_frame: int,
    target_origin: int,
) -> TransformResult:
    """One engine call: every orbit of ``orbits`` to one target basis."""
    from empyrean._empyrean_rs import _transform_orbits
    from empyrean.errors import translate_push_errors

    orbit_dict = orbits_to_orbit_batch_dict(orbits)
    target_rep = rep_to_int(representation)

    with translate_push_errors():
        result = _transform_orbits(orbit_dict, target_rep, target_frame, target_origin)

    return TransformResult(
        orbits=orbit_batch_dict_to_orbits(result),
        warnings=build_propagation_warnings(result["warnings"]),
    )
