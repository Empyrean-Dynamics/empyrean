"""The dense points of an encounter.

Set ``EventConfig.dense_output`` and the engine keeps the states it integrated
through every close approach. :class:`EncounterPoints` returns them: one row
per point, in the engine's order (encounter by encounter, in time inside one).
The table is empty unless ``dense_output`` was set, and for a run in which no
orbit had an encounter.

The engine gives an encounter no identifier of its own. ``encounter`` is the
position of the encounter in the engine's list for the call (0, 1, 2, ...),
the same on every row of one encounter. The encounter's own events (close
approaches, entries and exits) are in ``result.events``; the engine states no
link from an event to its encounter, so none is invented here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
import quivr as qv

from empyrean._convert import arrays_to_coordinates, naif_to_origin
from empyrean._tables import empty_table
from empyrean.coordinates.coordinates import CartesianCoordinates


class EncounterPoints(qv.Table):
    """One row per dense point of an encounter.

    Attributes
    ----------
    orbit_id, object_id : str
        The orbit that flew the encounter, and its object id (null where it
        has none).
    body : str
        The body encountered.
    encounter : int
        Position of the encounter in the engine's list for the call, the same
        on every row of one encounter.
    coordinates : CartesianCoordinates
        The point's state: ``coordinates.epochs`` is its epoch (in the scale
        the call was made in), position (au) and velocity (au/day) in
        ``coordinates.frame`` about ``coordinates.origin``, and
        ``coordinates.covariance`` is the state covariance (au, au/day) when
        the orbit has one and null when it declared none. The origin is the
        encounter body for the default ``dense_origin`` (``"bodycentric"``)
        and the Solar System barycentre for ``"barycentric"``.
    distance_km : float
        The distance from the centre of ``body`` to the point, in km. Null
        where it could not be formed: a ``"barycentric"`` point in the
        ecliptic frame, flown through a prebuilt system.
    """

    orbit_id = qv.LargeStringColumn()
    object_id = qv.LargeStringColumn(nullable=True)
    body = qv.LargeStringColumn()
    encounter = qv.Int64Column()
    coordinates = CartesianCoordinates.as_column()
    distance_km = qv.Float64Column(nullable=True)


def read_encounter_points(path: str) -> EncounterPoints:
    """The ``encounters.parquet`` of a result directory; empty where the file
    is missing or holds no row (an empty file carries no frame to read back)."""
    import os

    import pyarrow.parquet as pq

    f = os.path.join(path, "encounters.parquet")
    if not os.path.exists(f) or pq.ParquetFile(f).metadata.num_rows == 0:
        return empty_table(EncounterPoints)
    return EncounterPoints.from_parquet(f)


def build_encounter_points(raw: dict[str, Any], scale: str) -> EncounterPoints:
    """Build :class:`EncounterPoints` from the extension's arrays.

    ``scale`` is the time scale of the call; the engine's TDB epochs are
    converted to it.
    """
    n = len(raw["orbit_ids"])
    if n == 0:
        return empty_table(EncounterPoints)
    coordinates = arrays_to_coordinates(raw, "cartesian", scale)
    distance = np.asarray(raw["distance_km"], dtype=np.float64)
    return EncounterPoints.from_kwargs(
        orbit_id=list(raw["orbit_ids"]),
        object_id=list(raw["object_ids"]),
        body=[naif_to_origin(int(b)) for b in raw["bodies"]],
        encounter=np.asarray(raw["encounter"], dtype=np.int64),
        coordinates=coordinates,
        distance_km=pa.array(distance, mask=np.isnan(distance)),
    )
