"""Internal conversion utilities between Rust dicts and quivr types."""

from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, cast

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import quivr as qv

if TYPE_CHECKING:
    from empyrean.orbits.joint import PackedJoints

from empyrean.coordinates.coordinates import (
    CartesianCoordinates,
    CometaryCoordinates,
    KeplerianCoordinates,
    SphericalCoordinates,
)
from empyrean.coordinates.covariance import (
    CartesianCovariance,
    CometaryCovariance,
    KeplerianCovariance,
    SphericalCovariance,
    _CovarianceTable,
)
from empyrean.coordinates.enums import Frame, Origin
from empyrean.coordinates.epoch import Epochs
from empyrean.orbits.orbits import (
    CartesianOrbits,
    CometaryOrbits,
    KeplerianOrbits,
    SphericalOrbits,
)
from empyrean.orbits.srp import SRPParams

# Float64 numpy array alias used throughout this module.
FloatArray = npt.NDArray[np.float64]

# Type alias for any of the four coordinate flavors.
AnyCoordinates = (
    CartesianCoordinates | KeplerianCoordinates | CometaryCoordinates | SphericalCoordinates
)

# Type alias for any of the four orbit flavors.
AnyOrbits = CartesianOrbits | KeplerianOrbits | CometaryOrbits | SphericalOrbits


def _covariance_from_matrix(cov_cls: type[_CovarianceTable], matrix: FloatArray) -> qv.Table:
    """Build a covariance table from ``(N, 6, 6)`` matrices.

    The covariance classes are synthesised at runtime via ``type(...)`` in
    :mod:`empyrean.coordinates.covariance`; the :class:`_CovarianceTable`
    Protocol describes their injected ``from_matrix`` classmethod so it is
    visible to static analysis. The concrete result is a ``qv.Table``
    subclass instance at runtime, so we narrow the structural Protocol type
    back to ``qv.Table`` for callers (mirroring the ``to_matrix`` cast
    below). Funnel every covariance construction through this one typed
    helper so call sites stay strict.
    """
    return cast("qv.Table", cov_cls.from_matrix(matrix))


def state_covariance_from_joint(
    cov_cls: type[_CovarianceTable], joint: "PackedJoints | None"
) -> qv.Table | None:
    """The state covariance table mirrored from a packed joint's leading block.

    The packed joint is the one covariance authority; the ``6x6`` on the
    coordinates is its derived leading block, so a fitted orbit, a read file
    and a propagated state all carry the same matrix on the coordinates.
    Returns ``None`` when no row has a joint (the covariance is absent and
    stays absent); a row without a joint inside a batch that has some is NaN
    throughout, never zeros.
    """
    if joint is None or joint.width.null_count >= len(joint):
        return None
    return _covariance_from_matrix(cov_cls, joint.state_blocks())


class _SupportsToMatrix(Protocol):
    """Structural surface of a covariance table's ``to_matrix`` method.

    The covariance classes are synthesised at runtime via ``type(...)`` in
    :mod:`empyrean.coordinates.covariance`, so their ``to_matrix`` method is
    invisible to static analysis (the ``covariance`` column statically resolves
    to bare ``qv.Table``). This protocol captures exactly the member the
    extraction helper touches.
    """

    def to_matrix(self) -> FloatArray: ...


def _covariance_to_matrix(covariance: qv.Table) -> FloatArray:
    """Extract ``(N, 6, 6)`` matrices from a covariance table.

    Inverse of :func:`_covariance_from_matrix`. Funnel every matrix extraction
    through this one typed helper so call sites stay strict.
    """
    matrix: FloatArray = cast("_SupportsToMatrix", covariance).to_matrix()
    return matrix


def _covariance_row_reference(index: int, orbit_ids: list[str] | None) -> str:
    """Name one covariance row in an error message.

    Includes the ``orbit_id`` when the caller has one (the orbit entry point),
    so a user with a large batch can find the offending record without
    re-deriving the row order.
    """
    if orbit_ids is not None and index < len(orbit_ids) and orbit_ids[index]:
        return f"row {index} (orbit_id={orbit_ids[index]!r})"
    return f"row {index}"


def _covariance_state_labels(covariance: qv.Table) -> list[str]:
    """The six state-variable labels of a covariance table, for error text."""
    return list(cast("_CovarianceTable", covariance)._state_labels)


def _covariance_matrices_and_presence(
    covariance: qv.Table,
    *,
    entry_point: str,
    n_rows: int,
    orbit_ids: list[str] | None = None,
) -> tuple[FloatArray, npt.NDArray[np.bool_]]:
    """Marshal a covariance sub-table to ``(n, 6, 6)`` matrices + presence mask.

    Single chokepoint for every covariance the wrapper hands to the engine.
    A covariance that cannot be marshaled is **raised**, never replaced: this
    helper has no fallback path, no zero-fill for malformed input, and no
    ``has_covariance = False`` consolation prize. A caller who asked for a
    covariance-bearing run and got a silently zeroed covariance would get
    confidently wrong uncertainties out the far end.

    Absence versus corruption
    -------------------------
    ``from_matrix`` writes NaN *values* for an absent covariance, and an unset
    nullable column reads back as NaN too, so "null" and "NaN" are the same
    signal here and a row can be fully non-null yet fully NaN. A row whose 36
    entries are all null or NaN is genuinely absent: it is zero-filled and
    reported as ``has_covariance = False``. Anything else must be complete
    enough to use.

    Partial rows
    ------------
    A row is rejected when any of its **six diagonal** entries is null or NaN
    while the row is not fully absent. Null **off-diagonal** entries are
    accepted and filled with zero, which is an explicit statement that those
    state variables are uncorrelated, the standard reading of an omitted
    off-diagonal, and the natural result of building a covariance from only
    the six ``cov_<a>_<a>`` columns. A zero *diagonal* entry is different in
    kind: it asserts zero variance on that state variable, a delta function
    the caller never supplied.

    Parameters
    ----------
    covariance : qv.Table
        The covariance sub-table to marshal.
    entry_point : str
        Name of the calling entry point, quoted verbatim in every error. Both
        entry points see the same coordinate classes, so the class name alone
        would not tell a user which call failed.
    n_rows : int
        Expected row count: the length of the parent coordinate table.
    orbit_ids : list of str, optional
        Per-row orbit identifiers, quoted in the error when available so the
        offending record is findable in a large batch.

    Returns
    -------
    (matrices, has_covariance)
        ``(n, 6, 6)`` float64 matrices with absent rows and null off-diagonals
        zero-filled, and the per-row presence mask.

    Raises
    ------
    ValueError
        If the sub-table cannot be converted, is not shaped ``(n, 6, 6)``,
        carries a non-finite entry, or carries a null/NaN diagonal entry on a
        row that is not fully absent.
    """
    try:
        matrices = _covariance_to_matrix(covariance)
    except Exception as exc:
        raise ValueError(
            f"{entry_point}: could not convert the covariance sub-table to "
            f"(n, 6, 6) matrices ({type(exc).__name__}: {exc})"
        ) from exc

    expected_shape = (n_rows, 6, 6)
    if matrices.shape != expected_shape:
        raise ValueError(
            f"{entry_point}: covariance must be shaped {expected_shape} "
            f"(one 6x6 per coordinate row), got {matrices.shape}"
        )

    matrices = np.asarray(matrices, dtype=np.float64)
    if n_rows == 0:
        return matrices, np.zeros(0, dtype=bool)

    # NaN marks absence; +/-inf marks corruption. Separate the two before
    # anything is zero-filled: `np.nan_to_num(x, nan=0.0)` leaves
    # `posinf` alone at its default, which would turn +inf into 1.797e308
    # and hand the engine a finite-looking variance.
    is_nan = np.isnan(matrices)
    is_inf = np.isinf(matrices)
    if is_inf.any():
        bad_rows = np.flatnonzero(is_inf.any(axis=(1, 2)))
        first = int(bad_rows[0])
        raise ValueError(
            f"{entry_point}: covariance {_covariance_row_reference(first, orbit_ids)} "
            f"contains a non-finite (+/-inf) entry; "
            f"{len(bad_rows)} of {n_rows} row(s) affected. A covariance must be "
            "finite; fix the input rather than letting an infinite variance "
            "reach the engine."
        )

    absent = is_nan.all(axis=(1, 2))
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    partial = np.isnan(diagonal).any(axis=1) & ~absent
    if partial.any():
        bad_rows = np.flatnonzero(partial)
        first = int(bad_rows[0])
        labels = _covariance_state_labels(covariance)
        missing = [labels[k] for k in np.flatnonzero(np.isnan(diagonal[first]))]
        raise ValueError(
            f"{entry_point}: covariance {_covariance_row_reference(first, orbit_ids)} "
            f"has a null or NaN variance on {missing} but is not fully absent; "
            f"{len(bad_rows)} of {n_rows} row(s) affected. Supply every "
            "cov_<a>_<a> diagonal entry, or leave the whole row null/NaN to "
            "declare the row has no covariance. A missing diagonal entry "
            "cannot be filled with zero: that would assert zero variance on "
            "that state variable. (Null off-diagonal entries are accepted and "
            "read as uncorrelated.) If this covariance came from "
            "transform_coordinates, the element is undefined at that geometry "
            "rather than missing from your input: an angular element loses "
            "its definition as the orbit degenerates (argument of perihelion "
            "for a circular orbit, node and inclination for an equatorial "
            "one), so its variance is genuinely NaN and the transform, not "
            "this call, is where the degeneracy arose."
        )

    # Every surviving NaN is either a fully-absent row or an off-diagonal
    # zero-correlation fill; no infinities remain past the check above.
    return np.nan_to_num(matrices, nan=0.0), ~absent


# ── Representation / frame / origin mappings ─────────────────

_REP_TO_INT = {
    "cartesian": 0,
    "keplerian": 1,
    "cometary": 2,
    "spherical": 3,
}

_INT_TO_REP = {v: k for k, v in _REP_TO_INT.items()}

_FRAME_TO_INT = {
    Frame.ICRF: 0,
    Frame.ECLIPTICJ2000: 1,
    Frame.ITRF93: 2,
    # Canonical lowercase strings (the Frame enum's `value`s).
    "icrf": 0,
    "eclipticj2000": 1,
    "itrf93": 2,
    # Common variants users actually type.
    "ecliptic_j2000": 1,
    "ecliptic j2000": 1,
    "ecliptic": 1,
    "itrf_93": 2,
}


def _normalize_frame_key(frame: Frame | str | int) -> Frame | str | int:
    """Canonicalise a frame argument into the keys used by ``_FRAME_TO_INT``.

    Accepts a :class:`Frame` enum, an empyrean wrapper Frame, or a
    string. Strings are lower-cased and stripped before lookup.
    """
    if isinstance(frame, Frame):
        return frame
    if isinstance(frame, str):
        return frame.strip().lower()
    return frame


_INT_TO_FRAME = {
    0: Frame.ICRF,
    1: Frame.ECLIPTICJ2000,
    2: Frame.ITRF93,
}

# Canonical-name → NAIF ID. Keyed by the string value an Origin
# serializes to; `origin_to_naif` accepts the typed Origin too.
_NAME_TO_NAIF = {
    "SSB": 0,
    "Sun": 10,
    "Mercury": 199,
    "Venus": 299,
    "Earth": 399,
    "Moon": 301,
    "Mars Barycenter": 4,
    "Jupiter Barycenter": 5,
    "Saturn Barycenter": 6,
    "Uranus Barycenter": 7,
    "Neptune Barycenter": 8,
    "Pluto Barycenter": 9,
}

_NAIF_TO_NAME = {v: k for k, v in _NAME_TO_NAIF.items()}


def origin_to_naif(origin: str | Origin | int) -> int:
    """Convert an [`Origin`] / canonical name / NAIF int to a NAIF ID.

    The user-facing API takes :class:`empyrean.Origin`. This helper
    accepts the legacy string + bare int forms too, so I/O paths that
    re-hydrate from a Parquet column (string) or interop with code
    that already speaks NAIF can route through one entry point.
    """
    if isinstance(origin, (int, np.integer)):
        return int(origin)
    if isinstance(origin, Origin):
        name = origin.name
    else:
        name = str(origin)
    if name in _NAME_TO_NAIF:
        return _NAME_TO_NAIF[name]
    if name.startswith("asteroid_"):
        return 2_000_000 + int(name[9:])
    # One vocabulary for body names: the spelling the command line and the
    # Rust API take ("mars", "jupiter", "earth", "sun", "moon", any case) is
    # the spelling `Origin.from_string` takes, so it resolves here too.
    try:
        canonical = Origin.from_string(name).name
    except (ValueError, TypeError):
        canonical = None
    if canonical in _NAME_TO_NAIF:
        return _NAME_TO_NAIF[canonical]
    raise ValueError(f"unknown origin: {origin!r}")


def origins_to_naif(column: pa.Array) -> npt.NDArray[np.int32]:
    """The NAIF ID of each row of an ``origin`` column.

    A table names few origins over many rows, so each name is looked up once
    rather than once per row. A row without an origin is refused like an
    unknown one.
    """
    encoded = column.dictionary_encode(null_encoding="encode")
    ids: npt.NDArray[np.int32] = np.array(
        [origin_to_naif(o) for o in encoded.dictionary.to_pylist()], dtype=np.int32
    )
    rows: npt.NDArray[np.int32] = ids[encoded.indices.to_numpy(zero_copy_only=False)]
    return rows


def naif_to_origin(naif_id: int) -> str:
    """Convert a NAIF ID to its canonical origin name (string).

    Returns the same string an :class:`Origin` serializes to via
    ``str(origin)``, so values written into a quivr ``origin`` column
    always round-trip cleanly.
    """
    if naif_id in _NAIF_TO_NAME:
        return _NAIF_TO_NAME[naif_id]
    if naif_id >= 2_000_000:
        return f"asteroid_{naif_id - 2_000_000}"
    return str(naif_id)


def frame_to_int(frame: Frame | str | int) -> int:
    """Convert a frame enum / canonical name / int to its integer code.

    Accepts the lowercase canonical name (``"icrf"``), legacy
    underscore-separated forms (``"ecliptic_j2000"``), and bare ints
    (passed through).
    """
    if isinstance(frame, (int, np.integer)):
        return int(frame)
    key = _normalize_frame_key(frame)
    if key in _FRAME_TO_INT:
        return _FRAME_TO_INT[key]
    raise ValueError(f"unknown frame: {frame!r}")


def int_to_frame(val: int) -> Frame:
    """Convert an integer to a Frame enum."""
    return _INT_TO_FRAME[val]


def rep_to_int(rep: str | int) -> int:
    """Convert a representation string to an integer."""
    if isinstance(rep, (int, np.integer)):
        return int(rep)
    return _REP_TO_INT[rep.lower()]


# ── Coordinate type detection ────────────────────────────────

# Map coordinate class → representation string (for transform_coordinates target)
_CLASS_TO_REP = {
    CartesianCoordinates: "cartesian",
    KeplerianCoordinates: "keplerian",
    CometaryCoordinates: "cometary",
    SphericalCoordinates: "spherical",
}

# Map coordinate type → (representation string, element column names)
_COORD_TYPE_MAP: dict[type[AnyCoordinates], tuple[str, list[str]]] = {
    CartesianCoordinates: ("cartesian", ["x", "y", "z", "vx", "vy", "vz"]),
    KeplerianCoordinates: ("keplerian", ["a", "e", "i", "raan", "ap", "ma"]),
    CometaryCoordinates: ("cometary", ["q", "e", "i", "raan", "ap", "tp"]),
    SphericalCoordinates: ("spherical", ["rho", "lon", "lat", "vrho", "vlon", "vlat"]),
}

_REP_TO_COORD_TYPE: dict[str, type[AnyCoordinates]] = {
    "cartesian": CartesianCoordinates,
    "keplerian": KeplerianCoordinates,
    "cometary": CometaryCoordinates,
    "spherical": SphericalCoordinates,
}

# Values are the dynamically-generated covariance classes. They are
# ``qv.Table`` subclasses at runtime; their ``from_matrix`` classmethod is
# reached via :func:`_covariance_from_matrix`.
_REP_TO_COV_TYPE: dict[str, type[_CovarianceTable]] = {
    "cartesian": CartesianCovariance,
    "keplerian": KeplerianCovariance,
    "cometary": CometaryCovariance,
    "spherical": SphericalCovariance,
}

_REP_TO_ELEMENT_NAMES = {
    "cartesian": ["x", "y", "z", "vx", "vy", "vz"],
    "keplerian": ["a", "e", "i", "raan", "ap", "ma"],
    "cometary": ["q", "e", "i", "raan", "ap", "tp"],
    "spherical": ["rho", "lon", "lat", "vrho", "vlon", "vlat"],
}


def _column_to_numpy(col: pa.Array) -> FloatArray:
    """Extract a quivr column's pyarrow array to a float64 numpy array.

    On a quivr ``Table`` instance, accessing a column attribute returns
    the underlying :class:`pyarrow.Array` (not the descriptor), so the
    argument is a pyarrow array.
    """
    arr: FloatArray = col.to_numpy(zero_copy_only=False).astype(np.float64)
    return arr


def _coord_element_column(coords: "AnyCoordinates", name: str) -> FloatArray:
    """Return the ``name`` element of a coordinate table as MJD-TDB-ready
    float64 values.

    The cometary ``tp`` element (time of perihelion passage) lives in the
    ``perihelion_epochs`` :class:`Epochs` sub-table, not a bare column, so
    it is read out in TDB (the scale the engine's 6-element vector is in),
    exactly as :attr:`epochs` is. Every other element is a plain column.
    """
    if name == "tp":
        # `tp` is unique to the cometary representation, where the time of
        # perihelion passage rides the `perihelion_epochs` sub-table.
        assert isinstance(coords, CometaryCoordinates)
        tp_epochs: FloatArray = coords.perihelion_epochs.mjd_tdb()
        return tp_epochs
    return _column_to_numpy(getattr(coords, name))


# ── Coordinates → arrays ─────────────────────────────────────


def coordinates_to_arrays(
    coords: AnyCoordinates,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    npt.NDArray[np.bool_],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
]:
    """Convert a quivr coordinate table to numpy arrays for Rust.

    Returns (epochs, elements, covariances, has_covariance,
             representations, frames, origins).
    """
    coord_type = type(coords)
    if coord_type not in _COORD_TYPE_MAP:
        raise TypeError(f"unsupported coordinate type: {coord_type}")

    rep_str, col_names = _COORD_TYPE_MAP[coord_type]
    rep_int = rep_to_int(rep_str)
    n = len(coords)

    epochs = coords.epochs.mjd_tdb()
    elements = np.column_stack([_coord_element_column(coords, c) for c in col_names])

    frame_int = frame_to_int(coords.frame)
    frames = np.full(n, frame_int, dtype=np.int32)

    origins = origins_to_naif(coords.origin)

    representations = np.full(n, rep_int, dtype=np.int32)

    # Covariance. Every class in `_COORD_TYPE_MAP` declares a
    # `covariance = <Rep>Covariance.as_column(nullable=True)` column, and quivr
    # materialises an all-null sub-table rather than `None` when the caller
    # never supplied one. A table whose every row is null there has no
    # covariance to read; any other goes through the one marshaling helper.
    # If a fifth representation is ever added, give it a covariance column too.
    if n > 0 and coords.table.column("covariance").null_count == n:
        cov_matrices, has_cov = np.zeros((n, 6, 6)), np.zeros(n, dtype=bool)
    else:
        cov_matrices, has_cov = _covariance_matrices_and_presence(
            coords.covariance,
            entry_point="coordinates_to_arrays",
            n_rows=n,
        )

    return (
        epochs,
        elements,
        cov_matrices,
        has_cov,
        representations,
        frames,
        origins,
    )


# ── Arrays → coordinates ─────────────────────────────────────


def arrays_to_coordinates(
    result_dict: dict[str, npt.NDArray[Any]], representation: str, scale: str = "tdb"
) -> AnyCoordinates:
    """Convert a Rust result dict to a quivr coordinate table.

    Parameters
    ----------
    result_dict : dict
        Dict from _transform_coordinates with epochs, elements,
        covariances, has_covariance, frames, origins arrays. The ``epochs``
        array is MJD TDB (the engine scale).
    representation : str
        Target representation name.
    scale : str, default ``"tdb"``
        Time scale to tag the output ``epochs`` sub-table with. A
        coordinate transform carries no time argument, so it echoes the
        input table's scale; the TDB values are converted to it.
    """
    rep = representation.lower()
    coord_cls = _REP_TO_COORD_TYPE[rep]
    cov_cls = _REP_TO_COV_TYPE[rep]
    col_names = _REP_TO_ELEMENT_NAMES[rep]

    epochs = np.asarray(result_dict["epochs"])
    elements = np.asarray(result_dict["elements"])
    covariances = np.asarray(result_dict["covariances"], dtype=np.float64)
    has_cov = np.asarray(result_dict["has_covariance"])
    frames = np.asarray(result_dict["frames"])
    origins = np.asarray(result_dict["origins"])
    n = len(epochs)

    # Build the frame attribute (all rows should have the same frame)
    frame = int_to_frame(int(frames[0])) if n > 0 else Frame.ICRF

    # Build origin column
    origin_strs = [naif_to_origin(int(o)) for o in origins]

    # Build covariance
    cov: qv.Table | None
    if has_cov.any():
        cov = _covariance_from_matrix(cov_cls, covariances)
    else:
        cov = None

    # The engine returns TDB; echo the input table's scale (a transform
    # carries no time argument) by tagging TDB and converting to it.
    out_epochs = Epochs.from_kwargs(mjd=epochs, scale="tdb").to_scale(scale)
    kwargs: dict[str, npt.NDArray[Any] | list[str] | str | qv.Table] = {
        "epochs": out_epochs,
        "frame": frame.value,
        "origin": origin_strs,
    }
    for j, name in enumerate(col_names):
        if name == "tp":
            # The cometary time of perihelion is a time: it rides the
            # `perihelion_epochs` Epochs sub-table in the table's scale
            # (the engine returns it as TDB element 5), not a bare column.
            kwargs["perihelion_epochs"] = Epochs.from_kwargs(
                mjd=elements[:, j], scale="tdb"
            ).to_scale(scale)
        else:
            kwargs[name] = elements[:, j]
    if cov is not None:
        kwargs["covariance"] = cov

    # Bind ``validate`` / ``permit_nulls`` explicitly so the ``**kwargs``
    # splat maps only onto quivr's trailing column ``**kwargs`` parameter
    # (whose keys are dynamic element/column names), not its leading
    # ``bool`` parameters.
    return coord_cls.from_kwargs(validate=True, permit_nulls=False, **kwargs)


# ── OrbitBatch dict ↔ quivr Orbits ───────────────────────────


def orbit_batch_dict_to_orbits(result: dict[str, Any]) -> AnyOrbits:
    """Convert an OrbitBatch dict from the Rust extension into a
    quivr Orbits table (Cartesian / Keplerian / Cometary / Spherical
    depending on the dict's ``representation`` column).

    Used by:

    - :func:`empyrean.query_sbdb`: SBDB returns cometary by default.
    - :func:`empyrean.io.read_orbits_*`: representation matches the
      file's stored schema.

    Non-grav columns (``a1`` / ``a2`` / ``a3`` / ``g_*``) are attached
    to the ``non_grav`` field when at least one row has a non-zero
    coefficient. Photometric columns are not exposed on this batch dict.
    Continuous-thrust is not an Orbits-table column at all: thrust arcs
    are variable-length per orbit, so they are supplied as structured
    input at propagation time via the ``thrust_arcs`` keyword of
    :func:`empyrean.propagate` (see
    :class:`~empyrean.ThrustParams`), not carried on the orbit rows.
    """
    from empyrean.orbits.nongrav import NonGravParams
    from empyrean.orbits.orbits import (
        CartesianOrbits,
        CometaryOrbits,
        KeplerianOrbits,
        SphericalOrbits,
    )

    representations = result["representation"]
    n = len(result["orbit_ids"])
    if n == 0:
        # Default to Cartesian for empty batches; caller can dispatch
        # if they have a stronger expectation.
        return CartesianOrbits.from_kwargs(
            orbit_id=[],
            object_id=[],
            coordinates=_REP_TO_COORD_TYPE["cartesian"].from_kwargs(
                epochs=Epochs.from_kwargs(mjd=np.zeros(0), scale="tdb"),
                x=np.zeros(0),
                y=np.zeros(0),
                z=np.zeros(0),
                vx=np.zeros(0),
                vy=np.zeros(0),
                vz=np.zeros(0),
                frame=Frame.ICRF.value,
                origin=[],
            ),
        )

    rep = representations[0].lower()
    if not all(r.lower() == rep for r in representations):
        raise ValueError("mixed representations in orbit batch: Orbits requires homogeneous schema")

    coord_cls = _REP_TO_COORD_TYPE[rep]
    cov_cls = _REP_TO_COV_TYPE[rep]
    col_names = _REP_TO_ELEMENT_NAMES[rep]
    orbits_by_rep: dict[str, type[AnyOrbits]] = {
        "cartesian": CartesianOrbits,
        "keplerian": KeplerianOrbits,
        "cometary": CometaryOrbits,
        "spherical": SphericalOrbits,
    }
    orbits_cls = orbits_by_rep[rep]

    epochs = np.asarray(result["epoch_mjd_tdb"], dtype=np.float64)
    elements = np.asarray(result["elements"], dtype=np.float64)
    # The orbit's covariance is the one packed joint; its leading 6x6 is the
    # derived state block, so no separate flat covariance rides this wire.
    joint = joint_from_result(result)
    frames = result["frame"]  # list of strings ("icrf" / "ecliptic_j2000")
    origins = np.asarray(result["origin"], dtype=np.int32)

    # Frame is shared across the whole table (quivr column attribute,
    # not per-row). Validate homogeneity and pick the first.
    if not all(f.lower() == frames[0].lower() for f in frames):
        raise ValueError("mixed frames in orbit batch")
    frame_str = frames[0].lower()
    frame = {
        "icrf": Frame.ICRF,
        "ecliptic_j2000": Frame.ECLIPTICJ2000,
        "eclipticj2000": Frame.ECLIPTICJ2000,
    }[frame_str]
    origin_strs = [naif_to_origin(int(o)) for o in origins]

    # SBDB / file orbit epochs are MJD TDB (the engine/file convention).
    coords_kwargs: dict[str, npt.NDArray[Any] | list[str] | str | qv.Table] = {
        "epochs": Epochs.from_kwargs(mjd=epochs, scale="tdb"),
        "frame": frame.value,
        "origin": origin_strs,
    }
    for j, name in enumerate(col_names):
        if name == "tp":
            # Cometary time of perihelion → `perihelion_epochs` sub-table.
            # SBDB / file orbit epochs are MJD TDB, so it carries TDB, the
            # same scale as `epochs` above.
            coords_kwargs["perihelion_epochs"] = Epochs.from_kwargs(mjd=elements[:, j], scale="tdb")
        else:
            coords_kwargs[name] = elements[:, j]
    # Derive the state 6x6 from each joint's leading block, as a read-only
    # convenience mirror of the authoritative packed joint. A row with no
    # joint carries no state covariance (NaN), never a block of zeros.
    state_covariance = state_covariance_from_joint(cov_cls, joint)
    if state_covariance is not None:
        coords_kwargs["covariance"] = state_covariance
    # Bind validate / permit_nulls explicitly so the splat maps only onto
    # quivr's trailing column ``**kwargs``, not its leading bool params.
    coordinates = coord_cls.from_kwargs(validate=True, permit_nulls=False, **coords_kwargs)

    a1 = np.asarray(result.get("a1", np.zeros(n)), dtype=np.float64)
    a2 = np.asarray(result.get("a2", np.zeros(n)), dtype=np.float64)
    a3 = np.asarray(result.get("a3", np.zeros(n)), dtype=np.float64)

    orbits_kwargs: dict[str, list[str] | list[str | None] | qv.Table] = {
        "orbit_id": list(result["orbit_ids"]),
        "object_id": [s if s else None for s in result["object_ids"]],
        "coordinates": coordinates,
    }
    # The full Marsden-Sekanina g(r) the C ABI emitted: the constants AND the
    # time delay, not just A1/A2/A3. All-zero constants state inverse-square;
    # a NaN delay states none. A law or a delay on an orbit whose coefficients
    # are zero is kept: it is the law a fit solves them under.
    ng_alpha = np.asarray(result.get("ng_alpha", np.zeros(n)), dtype=np.float64)
    ng_r0 = np.asarray(result.get("ng_r0", np.zeros(n)), dtype=np.float64)
    ng_m = np.asarray(result.get("ng_m", np.zeros(n)), dtype=np.float64)
    ng_n = np.asarray(result.get("ng_n", np.zeros(n)), dtype=np.float64)
    ng_k = np.asarray(result.get("ng_k", np.zeros(n)), dtype=np.float64)
    ng_dt = np.asarray(result.get("non_grav_dt", np.full(n, np.nan)), dtype=np.float64)
    if any((column != 0).any() for column in (a1, a2, a3, ng_alpha)) or np.isfinite(ng_dt).any():
        models: list[str] = []
        for i in range(n):
            if ng_alpha[i] != 0.0:
                # Custom SBDB g(r) exponents present → "marsden" (the
                # documented NonGravParams vocabulary for custom g(r)).
                models.append("marsden")
            elif a1[i] != 0.0 or a2[i] != 0.0 or a3[i] != 0.0:
                # No custom g(r) but a real coefficient: the inverse-square
                # default. Includes pure-transverse Yarkovsky asteroids
                # (A2 only, A1 == 0); labelling those "" would emit an
                # invalid model the parquet/round-trip consumers choke on.
                models.append("inverse_square")
            else:
                # All coefficients zero for this row (a gravity-only orbit
                # riding in a mixed batch). No non-grav model applies.
                models.append("")
        # A row with no model has no non-gravitational force: every value of
        # its row is null, not a 0.0 coefficient or an empty model name.
        no_model = np.array([m == "" for m in models], dtype=bool)

        def _nullable(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64] | pa.Array:
            return pa.array(values, mask=no_model) if no_model.any() else values

        orbits_kwargs["non_grav"] = NonGravParams.from_kwargs(
            a1=_nullable(a1),
            a2=_nullable(a2),
            a3=_nullable(a3),
            model=pa.array(models, mask=no_model, type=pa.large_string()),
            alpha=_nullable(ng_alpha),
            r0=_nullable(ng_r0),
            m=_nullable(ng_m),
            n=_nullable(ng_n),
            k=_nullable(ng_k),
            dt=_nullable(ng_dt),
            permit_nulls=True,
        )

    # SRP force slot: reconstruct ``orbits.srp`` when any row carries an SRP
    # force (has_srp == 1). Additive with, and independent of, the Marsden
    # non-grav above (a State+AMRAT fit has no Marsden coefficients), so this
    # is deliberately outside the non-grav block. Absent rows get a NaN
    # amrat/cr sentinel that :func:`extract_srp` reads back as "no slot".
    has_srp = np.asarray(result.get("has_srp", np.zeros(n, dtype=np.uint8)), dtype=np.uint8)
    if has_srp.any():
        srp_amrat = np.asarray(result.get("srp_amrat", np.full(n, np.nan)), dtype=np.float64)
        srp_cr = np.asarray(result.get("srp_cr", np.full(n, np.nan)), dtype=np.float64)
        present = has_srp != 0
        orbits_kwargs["srp"] = SRPParams.from_kwargs(
            amrat=np.where(present, srp_amrat, np.nan),
            cr=np.where(present, srp_cr, np.nan),
        )

    # Photometry: populated when the upstream source (e.g. SBDB's
    # phys_par) carried H + slope params. Empty list / all-NaN H means
    # no row had usable photometry, in which case we leave the
    # ``photometric`` column unset on the orbit so downstream consumers
    # see ``orbit.photometric is None``.
    phot_system = result.get("phot_system", [None] * n)
    if any(pf is not None for pf in phot_system):
        from empyrean.orbits.photometry import PhotometricParams

        phot_h = np.asarray(result.get("phot_h", np.full(n, np.nan)), dtype=np.float64)
        phot_slope1 = np.asarray(result.get("phot_slope1", np.zeros(n)), dtype=np.float64)
        phot_slope2 = np.asarray(result.get("phot_slope2", np.zeros(n)), dtype=np.float64)
        # Map (model, slope1, slope2) → (g, g1, g2, g12) per the upstream
        # PhotometricParams slot-mapping convention.
        h_list: list[float | None] = []
        g_list: list[float | None] = []
        g1_list: list[float | None] = []
        g2_list: list[float | None] = []
        g12_list: list[float | None] = []
        model_list: list[str | None] = []
        for i in range(n):
            pf = phot_system[i]
            h = float(phot_h[i])
            s1 = float(phot_slope1[i])
            s2 = float(phot_slope2[i])
            if pf is None or not np.isfinite(h):
                h_list.append(None)
                g_list.append(None)
                g1_list.append(None)
                g2_list.append(None)
                g12_list.append(None)
                model_list.append(None)
                continue
            h_list.append(h)
            # The column's documented spelling is lowercase; the tag can
            # arrive either way (the extension's own marshal emits
            # uppercase), so normalize on the way IN to the column
            # rather than letting a round trip rewrite the caller's
            # spelling. An unrecognized tag is a typed error, not a
            # silent downgrade to "no photometry": both writers of this
            # key are ours, so a name this reader cannot resolve means
            # the two sides disagree.
            tag = pf.lower()
            model_list.append(tag)
            if tag == "hg":
                g_list.append(s1)
                g1_list.append(None)
                g2_list.append(None)
                g12_list.append(None)
            elif tag == "hg1g2":
                g_list.append(None)
                g1_list.append(s1)
                g2_list.append(s2)
                g12_list.append(None)
            elif tag == "hg12":
                g_list.append(None)
                g1_list.append(None)
                g2_list.append(None)
                g12_list.append(s1)
            else:
                raise ValueError(
                    f"orbit {i}: unknown phase function '{pf}' (expected hg, hg1g2 or hg12)"
                )
        # Photometric 3x3 over (H, slope1, slope2), row-major flattened.
        # Null (not a block of zeros) on a row whose mask is false: a
        # zero block would read as a supplied zero uncertainty.
        has_phot_cov = np.asarray(
            result.get("has_phot_covariance", np.zeros(n, dtype=bool)), dtype=bool
        )
        phot_cov = np.asarray(result.get("phot_covariance", np.zeros((n, 3, 3))), dtype=np.float64)
        cov_list: list[list[float] | None] = [
            phot_cov[i].reshape(9).tolist() if has_phot_cov[i] else None for i in range(n)
        ]
        orbits_kwargs["photometric"] = PhotometricParams.from_kwargs(
            model=model_list,
            h=h_list,
            g=g_list,
            g1=g1_list,
            g2=g2_list,
            g12=g12_list,
            covariance=cov_list,
        )

    # The one packed joint per orbit: the covariance authority.
    if joint is not None:
        orbits_kwargs["covariance"] = joint

    # Bind validate / permit_nulls explicitly so the splat maps only onto
    # quivr's trailing column ``**kwargs``, not its leading bool params.
    return orbits_cls.from_kwargs(validate=True, permit_nulls=False, **orbits_kwargs)


# The documented spelling of PhotometricParams.model (lowercase), so an
# Orbits -> dict -> Orbits round trip returns the caller's own tag rather
# than rewriting its case.
_MODEL_INT_TO_TAG = {0: "hg", 1: "hg1g2", 2: "hg12"}


def _photometry_wire(orbits: AnyOrbits) -> dict[str, Any]:
    """The photometry fragment of the orbit wire, shared by every
    Python -> Rust orbit marshaler.

    Both the batch orbits-table dict and the determine / evaluate /
    visibility orbit dict carry an orbit's ``(phase function, H, slope1,
    slope2)`` quad plus its optional 3x3 under these keys. Emitting them
    from one place keeps the two seams from drifting: the visibility /
    evaluate dict dropped them entirely, so the engine saw a
    photometry-less orbit, apparent magnitude came back NaN, and the
    magnitude gate could never pass.

    A model tag with no absolute magnitude is not photometry (the phase
    function alone predicts nothing), so such a row carries a null tag
    rather than a tag beside a fabricated H.
    """
    phot_h, phot_slope1, phot_slope2, phot_model, has_phot_cov, phot_cov = extract_photometry(
        orbits
    )
    phot_system = [
        _MODEL_INT_TO_TAG.get(int(m)) if np.isfinite(h) else None
        for m, h in zip(phot_model, phot_h, strict=True)
    ]
    return {
        "phot_system": phot_system,
        "phot_h": phot_h,
        "phot_slope1": phot_slope1,
        "phot_slope2": phot_slope2,
        "has_phot_covariance": has_phot_cov,
        "phot_covariance": phot_cov,
    }


def orbits_to_orbit_batch_dict(orbits: AnyOrbits) -> dict[str, Any]:
    """Convert a quivr Orbits table (Cartesian / Keplerian / Cometary
    / Spherical) into the OrbitBatch dict shape consumed by the Rust
    extension's I/O writers.

    Inverse of :func:`orbit_batch_dict_to_orbits`.
    """
    coord_type = type(orbits.coordinates)
    if coord_type not in _COORD_TYPE_MAP:
        raise TypeError(f"unsupported coordinate type: {coord_type}")
    rep, col_names = _COORD_TYPE_MAP[coord_type]

    n = len(orbits)
    epochs = orbits.coordinates.epochs.mjd_tdb()
    elements = np.column_stack([_coord_element_column(orbits.coordinates, c) for c in col_names])

    # The orbit's covariance is the one packed joint; its leading 6x6 is the
    # derived state block, so no separate flat covariance rides this wire.
    orbit_ids = orbits.orbit_id.to_pylist()
    joint_wire = extract_joint_wire(orbits)

    # ``orbits.coordinates.frame`` is the stored string (``Frame`` is a
    # ``str`` enum, so its value serialises directly). Key by those value
    # strings to map to the OrbitBatch frame label.
    frame_label_map: dict[str, str] = {
        Frame.ICRF.value: "icrf",
        Frame.ECLIPTICJ2000.value: "ecliptic_j2000",
    }
    frame_value = orbits.coordinates.frame
    frame_str = frame_label_map.get(frame_value, str(frame_value))
    origin_naif = origins_to_naif(orbits.coordinates.origin)

    # The Marsden force slot: coefficients, g(r) law and time delay.
    ng = extract_non_grav(orbits)

    # SRP force slot (has_srp explicit switch + amrat/cr). Additive with the
    # Marsden non-grav above; validated + gated in extract_srp. The AMRAT
    # prior rides the packed joint.
    has_srp, srp_amrat, srp_cr = extract_srp(orbits)

    # Photometry: the (phase function, H, slope1, slope2) quad plus its
    # optional 3x3, shared verbatim with the determine / evaluate /
    # visibility orbit dict via `_photometry_wire` so the two seams cannot
    # drift. The reverse direction (orbit_batch_dict_to_orbits) has always
    # read these keys back.
    phot_wire = _photometry_wire(orbits)

    object_ids = [s if s else "" for s in orbits.object_id.to_pylist()]
    out: dict[str, Any] = {
        "orbit_ids": orbit_ids,
        "object_ids": object_ids,
        "epoch_mjd_tdb": epochs,
        "elements": elements,
        "representation": [rep] * n,
        "frame": [frame_str] * n,
        "origin": origin_naif,
        "a1": ng.a1,
        "a2": ng.a2,
        "a3": ng.a3,
        "ng_alpha": ng.alpha,
        "ng_r0": ng.r0,
        "ng_m": ng.m,
        "ng_n": ng.n,
        "ng_k": ng.k,
        "non_grav_dt": ng.dt,
        "has_srp": has_srp,
        "srp_amrat": srp_amrat,
        "srp_cr": srp_cr,
        **phot_wire,
    }
    # The one packed joint per orbit: the covariance authority. No key at
    # all when no orbit carried a joint.
    if joint_wire is not None:
        out["covariance"] = joint_wire
    return out


# Relative tolerance on the photometric covariance's symmetry. A matrix
# assembled from a fit is symmetric to round-off, not to the bit; a
# transposed or half-filled one (an off-diagonal on one side only) fails
# at any magnitude.
_PHOT_COV_SYMMETRY_RTOL = 1e-12
_PHOT_COV_NAMES = ("H", "slope1", "slope2")


def _validate_phot_covariance_symmetry(m: FloatArray, i: int) -> None:
    """Reject an asymmetric photometric 3x3 by name.

    A covariance is symmetric by definition, and the orbit file formats
    carry only its six lower-triangle cells, so an asymmetric matrix has
    no file representation and comes back truncated (the upper entry
    dropped, not mirrored), silently changing ``mag_sigma`` across a
    round trip.
    """
    for r in range(3):
        for c in range(3):
            if not np.isfinite(m[r, c]):
                raise ValueError(
                    f"orbit {i}: photometric covariance entry [{r}][{c}] "
                    f"({_PHOT_COV_NAMES[r]}-{_PHOT_COV_NAMES[c]}) is {m[r, c]}, not a "
                    "finite number. A non-finite entry contracts to a NaN sigma_V, which "
                    "reads downstream as 'no photometric uncertainty was supplied'; "
                    "supply the real variance, or leave the covariance null."
                )
    for r in range(3):
        for c in range(r + 1, 3):
            a = float(m[r, c])
            b = float(m[c, r])
            scale = max(abs(a), abs(b))
            if not abs(a - b) <= _PHOT_COV_SYMMETRY_RTOL * scale:
                raise ValueError(
                    f"orbit {i}: photometric covariance is not symmetric: "
                    f"[{r}][{c}] = {a} ({_PHOT_COV_NAMES[r]}-{_PHOT_COV_NAMES[c]}) but "
                    f"[{c}][{r}] = {b}. It is a covariance over (H, slope1, slope2), and "
                    "the orbit file formats store only its lower triangle, so an "
                    "asymmetric matrix cannot round-trip; mirror the term you meant "
                    "onto both sides."
                )


def _is_unset(orbits: AnyOrbits, slot: str) -> bool:
    """Whether no orbit of the table carries this sub-table."""
    return bool(orbits.table.column(slot).null_count == len(orbits))


# The per-orbit values an orbit table carries beside its state, its identity
# and its covariance: the Marsden force slot (with its law and delay), the
# radiation-pressure slot and the photometry. A result that is itself an orbit
# table (propagated states, a transform) must hand every one of them on, or
# the next call flies the orbit on gravity alone.
_CARRIED_SLOTS = ("non_grav", "srp", "photometric")


def carried_values(orbits: AnyOrbits, rows: npt.ArrayLike) -> dict[str, qv.Table]:
    """The force and photometry sub-tables of ``orbits`` at ``rows``, as the
    keyword arguments of an orbit table built from those rows.

    ``rows[j]`` is the input row that result row ``j`` came from (a row may
    repeat: one orbit at several epochs). A slot no input orbit carries is
    left out, so the result keeps it absent rather than a column of nulls
    that reads as "stated, and empty".
    """
    taken = orbits.take(pa.array(np.asarray(rows, dtype=np.int64)))
    return {slot: getattr(taken, slot) for slot in _CARRIED_SLOTS if not _is_unset(orbits, slot)}


def extract_photometry(
    orbits: AnyOrbits,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    npt.NDArray[np.int32],
    npt.NDArray[np.bool_],
    FloatArray,
]:
    """Extract photometric parameters from orbits.

    Returns ``(h, slope1, slope2, model_ints, has_phot_cov, phot_cov)``.
    ``model_int``: 0=HG, 1=HG1G2, 2=HG12, -1=none.

    The slope slots follow the row's own model, not a fixed column:
    ``slope1`` is ``g`` for ``"hg"``, ``g1`` for ``"hg1g2"`` and ``g12``
    for ``"hg12"``; ``slope2`` is ``g2`` for ``"hg1g2"`` and 0 otherwise.
    Reading ``g`` for every row, as this did, sent an ``hg12`` orbit to
    the engine with ``slope1 = 0.0``, a silently wrong phase function
    rather than the one the caller asked for.

    ``h`` is NaN on a row with no absolute magnitude, which is the
    absence convention every downstream reader uses (the binding's test
    is ``!h.is_finite()``). It is deliberately NOT coerced to 0.0: a
    model tag with no H is not photometry, and 0 mag is not a magnitude
    any minor body has.

    ``has_phot_cov`` / ``phot_cov`` are the ``(n,)`` bool mask + ``(n, 3,
    3)`` row-major covariance over ``(H, slope1, slope2)``, all-False +
    zeros where no row carries one. Each supplied 3x3 is validated
    finite and symmetric: the file formats store only the lower
    triangle, so an asymmetric matrix would come back truncated. A
    covariance on a row with no absolute magnitude or no model tag is a
    :class:`ValueError`: it has no photometry to attach to and would be
    dropped at the engine boundary, leaving ``has_phot_cov`` set beside
    a null ``phot_system``.
    """
    n = len(orbits)
    has_phot_cov = np.zeros(n, dtype=np.bool_)
    phot_cov = np.zeros((n, 3, 3), dtype=np.float64)
    if orbits.photometric is not None and not _is_unset(orbits, "photometric"):
        p = orbits.photometric
        # A null H stays NaN. Coercing it to 0.0 turned "this row has no
        # absolute magnitude" into a real H of 0 mag, brighter than any
        # solar-system minor body, which the binding then accepted (its
        # absence test is `!h.is_finite()`) and the orbit writers
        # persisted to disk.
        h = np.asarray(p.h.to_numpy(zero_copy_only=False), dtype=np.float64)
        # PhotometricParams.model carries lowercase tags ("hg", "hg1g2",
        # "hg12") per python/empyrean/orbits/photometry.py. Match case-
        # insensitively so callers using either convention get photometry
        # threaded through; an unknown tag falls through to -1, which the
        # binding interprets as "no photometry, emit NaN mag".
        models = p.model.to_pylist()
        model_map = {"hg": 0, "hg1g2": 1, "hg12": 2}
        model_ints = np.array(
            [model_map.get(m.lower(), -1) if m else -1 for m in models],
            dtype=np.int32,
        )
        # Per-model slope slots. Each source column is read once and the
        # row's own model selects which one lands in which slot.
        g_col = np.nan_to_num(
            np.asarray(p.g.to_numpy(zero_copy_only=False), dtype=np.float64), nan=0.0
        )
        g1_col = np.nan_to_num(
            np.asarray(p.g1.to_numpy(zero_copy_only=False), dtype=np.float64), nan=0.0
        )
        g2_col = np.nan_to_num(
            np.asarray(p.g2.to_numpy(zero_copy_only=False), dtype=np.float64), nan=0.0
        )
        g12_col = np.nan_to_num(
            np.asarray(p.g12.to_numpy(zero_copy_only=False), dtype=np.float64), nan=0.0
        )
        slope1 = np.select(
            [model_ints == 0, model_ints == 1, model_ints == 2],
            [g_col, g1_col, g12_col],
            default=0.0,
        )
        slope2 = np.where(model_ints == 1, g2_col, 0.0)

        # H = 0.0 is the C ABI's "no absolute magnitude supplied" value
        # (it is what memset(0) leaves on EmpyreanOrbit.h_mag, and
        # EMPYREAN_PHASE_FUNCTION_HG is 0 too), so photometry attached
        # with it would be dropped at the boundary. Say so here instead
        # of letting it disappear between layers.
        zero_h = (model_ints >= 0) & (h == 0.0)
        if zero_h.any():
            bad = int(np.flatnonzero(zero_h)[0])
            raise ValueError(
                f"orbit {bad}: photometric model {models[bad]!r} with h = 0.0. That is the "
                "C ABI's 'no absolute magnitude supplied' value, and no solar-system minor "
                "body has H = 0; supply the real absolute magnitude, or leave the "
                "photometric model null."
            )

        covs = p.covariance.to_pylist()
        for i, row in enumerate(covs):
            if row is None:
                continue
            flat = np.asarray(row, dtype=np.float64)
            if flat.size != 9:
                raise ValueError(
                    f"orbit {i}: photometric covariance has {flat.size} values, expected 9 "
                    "(row-major 3x3 over H, slope1, slope2)"
                )
            m = flat.reshape(3, 3)
            # A covariance over (H, slope1, slope2) with no photometry to
            # attach to has nowhere to go. Every downstream reader's
            # absence test is `!h.is_finite()` (or a null model tag), so
            # the whole PhotometricParams, covariance included, is
            # dropped at the boundary: the batch dict would carry
            # `has_phot_covariance = True` beside `phot_system = None`
            # and the matrix would vanish between layers. Name it here
            # instead.
            if not np.isfinite(h[i]) or model_ints[i] < 0:
                missing = "absolute magnitude" if not np.isfinite(h[i]) else "phase-function model"
                raise ValueError(
                    f"orbit {i}: a photometric covariance was supplied with no "
                    f"{missing} (h = {h[i]}, model = {models[i]!r}). A covariance over "
                    "(H, slope1, slope2) with no photometry to attach to is dropped at "
                    "the engine boundary; supply the photometry it belongs to, or "
                    "leave the covariance null."
                )
            _validate_phot_covariance_symmetry(m, i)
            phot_cov[i] = m
            has_phot_cov[i] = True
    else:
        h = np.full(n, np.nan, dtype=np.float64)
        slope1 = np.zeros(n, dtype=np.float64)
        slope2 = np.zeros(n, dtype=np.float64)
        model_ints = np.full(n, -1, dtype=np.int32)
    return h, slope1, slope2, model_ints, has_phot_cov, phot_cov


# ── The packed joint covariance (shared marshal helpers) ─────────────
#
# A fit over the state and P parameters produces one (6+P)x(6+P) matrix.
# It rides as the single :class:`~empyrean.orbits.joint.PackedJoints`
# column on the orbit (the covariance authority); its leading 6x6 is the
# derived state block. These helpers carry the per-row packed joint
# across the extension boundary in both directions, as the one
# ``covariance`` key the extension reads and writes.
#
# Absence is a ``None`` ROW at every hop, never a zero-filled joint: a
# joint of zeros would read as a supplied zero covariance that engages
# the engine's definiteness gate.


def _state_joint_wire(matrix: FloatArray) -> dict[str, Any]:
    """A state covariance as the packed joint of width six it is.

    ``matrix`` is the ``6x6`` in the coordinates' own representation, frame
    and origin (degrees on the angular elements), the basis every packed
    joint of an orbit row is stated in. The joint is *asserted* by the
    caller from an external source, the same tags the engine gives a flat
    state covariance handed to it, never *derived*, so a file written from
    it says where the covariance came from.
    """
    from empyrean.orbits.joint import (
        AssertedSource,
        CovarianceKind,
        JointFunctional,
        JointProvenance,
        JointQuality,
        PackedJoint,
    )

    tri = np.array([matrix[i, j] for i in range(6) for j in range(i + 1)], dtype=np.float64)
    return PackedJoint(
        layout_present=0,
        layout_considered=0,
        layout_marginalized=0,
        width=6,
        tri=tri,
        kind=CovarianceKind.LINEAR,
        quality=JointQuality.POSITIVE_DEFINITE,
        cov_rank=0,
        cov_null_axes=0,
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.ASSERTED,
        asserted_source=AssertedSource.EXTERNAL_FILE,
    ).to_wire()


# The relative band inside which a packed joint's state block and the
# coordinates' covariance are the same matrix (the engine's own gate).
_STATE_BLOCK_RTOL = 1e-9
_STATE_BLOCK_ATOL = 1e-18


def extract_joint_wire(orbits: AnyOrbits) -> list[dict[str, Any] | None] | None:
    """Extract an orbit table's packed joint as the extension's wire list.

    Returns the per-orbit-row list of packed-joint dicts (or ``None``
    rows for orbits with no covariance), or ``None`` when no row carries
    a covariance at all, so a caller passes the ``covariance`` key only when
    the batch has one.

    A state covariance IS a joint of width six, so this is the one place
    that makes it so: an orbit whose only covariance is the one on its
    coordinates (a hand-built table, an orbit read from a catalog) is
    handed over as the width-six joint of those coordinates, in their own
    representation and frame. Without it a writer or a transform given
    such an orbit would drop the covariance without a word. A row that
    carries both a joint and a coordinate covariance must carry the same
    state block in both; if they disagree the call is refused by name,
    never resolved by preferring one.

    Shared by every orbit-marshaling entry point (propagate, impact,
    generate_ephemeris, determine / evaluate / refine, the file writers
    and the transforms) so none of them silently drops a caller's
    covariance. A fitted or propagated orbit re-fed with only its ``6x6``
    reports a tighter uncertainty than the run that produced it supports,
    because the state-parameter columns it drops are non-zero even when the
    original input was block-diagonal.

    Raises
    ------
    ValueError
        If a row's joint and coordinate covariance disagree on the state
        block, or the coordinate covariance cannot be marshaled.
    """
    from empyrean.orbits.joint import PackedJoint

    n = len(orbits)
    rows = orbits.covariance.to_wire_list()
    coords = orbits.coordinates
    if n > 0 and coords.table.column("covariance").null_count < n:
        orbit_ids = orbits.orbit_id.to_pylist()
        flat, has_flat = _covariance_matrices_and_presence(
            coords.covariance,
            entry_point="orbit covariance",
            n_rows=n,
            orbit_ids=orbit_ids,
        )
        for i in np.flatnonzero(has_flat):
            row = rows[i]
            if row is None:
                rows[i] = _state_joint_wire(flat[i])
                continue
            block = PackedJoint.from_wire(row).state_block()
            gap = np.abs(block - flat[i]) - (
                _STATE_BLOCK_RTOL * (np.abs(block) + np.abs(flat[i])) + _STATE_BLOCK_ATOL
            )
            if (gap > 0).any():
                r, c = np.unravel_index(int(np.argmax(gap)), gap.shape)
                raise ValueError(
                    f"orbit {orbit_ids[i]!r} carries two covariances that disagree: "
                    f"the packed joint (orbits.covariance) has {block[r, c]!r} at state "
                    f"row {r}, column {c} and the coordinates' covariance "
                    f"(orbits.coordinates.covariance) has {flat[i][r, c]!r}. A state "
                    "covariance is the leading block of the joint; set one of them, "
                    "or make them the same matrix."
                )
    if not any(row is not None for row in rows):
        return None
    return rows


def joint_from_result(result: dict[str, Any], prefix: str = "") -> "PackedJoints | None":
    """Rebuild the packed joint column from an extension result dict.

    Returns a :class:`~empyrean.orbits.joint.PackedJoints` built from the
    result's ``{prefix}covariance`` per-row list, or ``None`` when the
    result carried no joint. Inverse of :func:`extract_joint_wire`. Rows
    the engine produced no joint for stay ``None``; nothing is zero-filled
    on the way back either.
    """
    from empyrean.orbits.joint import PackedJoints

    rows = result.get(f"{prefix}covariance")
    return PackedJoints.from_wire_list(rows)


# ── SRP force slot (shared marshal helpers) ──────────────────────────
#
# SRP is a first-class, additive force slot carried on ``orbits.srp``
# (:class:`~empyrean.orbits.srp.SRPParams`); NOT a NonGravParams model.
# These two helpers are shared by every orbit-marshaling entry point
# (propagate / generate_ephemeris / impact / od.determine / io) so none of
# them silently drops the caller's SRP slot or silently applies the old,
# physically-wrong ``model="srp"`` Marsden path.

# The Marsden g(r) models NonGravParams may carry. SRP is deliberately NOT in
# this set: it moved to its own force slot. The reverse-marshal paths emit
# "marsden", "marsden_sekanina", "inverse_square", and "" (a gravity-only row
# in a mixed batch), so all four round-trip cleanly.
_VALID_NON_GRAV_MODELS = frozenset(
    {"marsden_water", "inverse_square", "marsden", "marsden_sekanina", ""}
)


def validate_non_grav_marsden_only(orbits: AnyOrbits) -> None:
    """Reject a ``NonGravParams`` that is not a pure Marsden non-grav.

    Shared by every orbit-marshaling entry point. NonGravParams is
    Marsden-only; solar radiation pressure is a separate additive slot on
    ``orbits.srp`` (:class:`~empyrean.orbits.srp.SRPParams`). This raises
    :class:`ValueError` when:

    - ``model == "srp"``: the old in-band SRP tag, which the forward model
      silently applied as a *radial Marsden* acceleration (``a1`` treated as
      A1, not AMRAT). Any orbit fit or propagated under it was wrong.
    - a non-null ``cr`` appears on ``NonGravParams``, Cr belongs on
      ``SRPParams`` now.
    - an unknown ``model`` string.

    A no-op when ``orbits.srp`` alone is set (that is the correct surface).
    """
    if orbits.non_grav is None:
        return
    ng = orbits.non_grav

    # Cr moved to SRPParams. Reject any lingering non-null cr loudly (old data
    # or a caller still setting it on the wrong table).
    if "cr" in ng.table.column_names:
        cr_col = ng.column("cr")
        if cr_col.null_count < len(cr_col):
            raise ValueError(
                "NonGravParams carries a non-null `cr`: the radiation-pressure "
                "coefficient moved to SRPParams. Set `orbits.srp = "
                "SRPParams(amrat=..., cr=...)` instead of a `cr` on NonGravParams."
            )

    models = ng.model.to_pylist()
    for model in models:
        tag = (model or "").lower()
        if tag == "srp":
            raise ValueError(
                "NonGravParams model='srp' is no longer supported: solar "
                "radiation pressure is a separate additive force slot. Use "
                "`orbits.srp = SRPParams(amrat=<m^2/kg>, cr=<coefficient>)` "
                "instead. NOTE: any orbit previously fit or propagated with "
                "model='srp' was computed as a radial Marsden acceleration "
                "(a1 treated as A1, not AMRAT) and is INVALID: re-run it with "
                "the SRPParams slot."
            )
        if tag not in _VALID_NON_GRAV_MODELS:
            raise ValueError(
                f"unknown NonGravParams model={model!r}; expected one of "
                f"{sorted(_VALID_NON_GRAV_MODELS)} (SRP now lives on orbits.srp)"
            )


# JPL's constants for the Marsden water-ice g(r), as (alpha, r0, m, n, k): the
# defaults the Small-Body Database states for ALN, R0, NM, NN and NK. The law
# ``model="marsden_water"`` names, and the engine's own `GFunction::water_ice`.
WATER_ICE_LAW = (0.1112620426, 2.808, 2.15, 5.093, 4.6142)
# The engine's `GFunction::inverse_square()`: 1/r^2, as (alpha, r0, m, n, k).
INVERSE_SQUARE_LAW = (1.0, 1.0, 2.0, 0.0, 0.0)
_LAW_COLUMNS = ("alpha", "r0", "m", "n", "k")
# The models that name a law other than the inverse-square default.
_MODELS_WITH_A_LAW = frozenset({"marsden_water", "marsden", "marsden_sekanina"})


class NonGravWire(NamedTuple):
    """The Marsden force slot of a batch, one entry per orbit in every array.

    All five law constants at zero state the inverse-square law, the engine's
    default; a NaN ``dt`` states no time delay. An orbit without a
    ``non_grav`` row reads zero coefficients, no law and no delay.
    """

    a1: FloatArray
    a2: FloatArray
    a3: FloatArray
    alpha: FloatArray
    r0: FloatArray
    m: FloatArray
    n: FloatArray
    k: FloatArray
    dt: FloatArray

    def optional_arguments(self) -> dict[str, FloatArray | None]:
        """The law and the delay as the native calls' keyword arguments.

        One home for the names, so a call that takes the coefficients cannot
        leave the law behind. ``None`` where no orbit states one, which skips
        the marshal on a batch of asteroids.
        """
        law = (self.alpha, self.r0, self.m, self.n, self.k)
        has_law = any(column.any() for column in law)
        names = ("ng_alphas", "ng_r0s", "ng_ms", "ng_ns", "ng_ks")
        out: dict[str, FloatArray | None] = {
            name: column if has_law else None for name, column in zip(names, law, strict=True)
        }
        out["non_grav_dts"] = self.dt if np.isfinite(self.dt).any() else None
        return out


def _law_of_row(
    i: int, model: str | None, given: tuple[float | None, ...]
) -> tuple[float, ...] | None:
    """The g(r) constants row ``i`` states, or ``None`` for the inverse-square
    default. Raises when the ``model`` and the constants disagree."""
    tag = (model or "").lower()
    stated = [value for value in given if value is not None]
    if stated and len(stated) < len(_LAW_COLUMNS):
        missing = [name for name, v in zip(_LAW_COLUMNS, given, strict=True) if v is None]
        raise ValueError(
            f"non_grav row {i} states part of its g(r): {', '.join(missing)} "
            "missing. Set all five of alpha, r0, m, n, k (n = k = 0 is a plain "
            "power law), or none of them."
        )
    # All-zero constants are the wire's spelling of "no law stated".
    if not any(stated):
        if tag == "marsden_water":
            return WATER_ICE_LAW
        if tag in _MODELS_WITH_A_LAW:
            raise ValueError(
                f"non_grav row {i} has model={model!r} and no g(r) constants. Set "
                "alpha, r0, m, n and k, or name the law: model='marsden_water' "
                "(water ice) or model='inverse_square'."
            )
        return None
    law = tuple(stated)
    if not all(np.isfinite(law)) or law[1] <= 0.0:
        raise ValueError(
            f"non_grav row {i} has g(r) constants (alpha, r0, m, n, k) = {law}: "
            "all five must be finite, and r0 (au) must be > 0."
        )
    if tag == "inverse_square":
        alpha, r0, m, _n, k = law
        # n is free when k = 0: the damping term is then one.
        if (alpha, r0, m, k) != (1.0, 1.0, 2.0, 0.0):
            raise ValueError(
                f"non_grav row {i} has model='inverse_square' and g(r) constants "
                f"(alpha, r0, m, n, k) = {law}, which are another law. Use "
                "model='marsden' for these constants, or leave them unset for 1/r^2."
            )
    return law


def extract_non_grav(orbits: AnyOrbits) -> NonGravWire:
    """Read the Marsden force slot from ``orbits.non_grav``.

    The one reader every call that takes orbits uses (propagate,
    generate_ephemeris, impact probabilities, b-planes, determine, evaluate,
    refine, planning, the coordinate transforms and the file writers), so the
    same table is the same force everywhere.

    ``model`` names the law. ``"marsden_water"`` without constants is water
    ice (:data:`WATER_ICE_LAW`); ``"inverse_square"`` is 1/r^2; ``"marsden"``
    and ``"marsden_sekanina"`` need all five constants. Raises
    :class:`ValueError` on a row whose constants are incomplete, not finite,
    absent where the model needs them, or another law than the model names.
    """
    n = len(orbits)
    if orbits.non_grav is None or _is_unset(orbits, "non_grav"):
        return NonGravWire._make([*np.zeros((8, n)), np.full(n, np.nan)])
    validate_non_grav_marsden_only(orbits)
    ng = orbits.non_grav
    a1, a2, a3 = (np.nan_to_num(_column_to_numpy(c), nan=0.0) for c in (ng.a1, ng.a2, ng.a3))
    constants = np.column_stack([_column_to_numpy(getattr(ng, name)) for name in _LAW_COLUMNS])
    law = np.zeros_like(constants)
    given = ~np.isnan(constants)
    states_constants = given.any(axis=1)
    # Only a row that states constants, or whose model needs them, is read one
    # by one: a batch of asteroids has none.
    for i, model in enumerate(ng.model.to_pylist()):
        if states_constants[i] or (model or "").lower() in _MODELS_WITH_A_LAW:
            row = _law_of_row(
                i,
                model,
                tuple(float(v) if g else None for v, g in zip(constants[i], given[i], strict=True)),
            )
            if row is not None:
                law[i] = row
    # A stated model with nothing in it to move, "inverse_square" at zero
    # coefficients and no delay, is sent as the law's own constants: the C layer
    # reads "no constants" as "no model", and refuses a declared A1/A2/A3 axis
    # with no model. The constants are the engine's inverse-square law, so the
    # force is the same.
    models = [(model or "").lower() for model in ng.model.to_pylist()]
    for unstated in np.nonzero(~law.any(axis=1))[0]:
        if models[unstated] == "inverse_square" and not (
            a1[unstated] or a2[unstated] or a3[unstated]
        ):
            law[unstated] = INVERSE_SQUARE_LAW
    # NaN is "no delay"; 0.0 is a delay of zero days, so nulls stay NaN.
    alpha, r0, m, damping_n, k = law.T.copy()
    return NonGravWire(a1, a2, a3, alpha, r0, m, damping_n, k, _column_to_numpy(ng.dt))


def extract_srp(
    orbits: AnyOrbits,
) -> tuple[npt.NDArray[np.uint8], FloatArray, FloatArray]:
    """Extract the SRP force slot from ``orbits.srp`` as parallel arrays.

    Returns ``(has_srp, srp_amrat, srp_cr)``, a ``(n,)`` ``uint8`` switch
    and two ``(n,)`` float64 arrays. ``has_srp[i] == 1`` only where the
    ``srp`` sub-table is present for row ``i`` (a finite ``amrat``); SRP is
    never value-inferred. Absent rows read ``has_srp = 0`` with
    ``amrat = cr = 0``. The AMRAT prior rides the orbit's packed joint.

    Validates loudly (mirrors the C-ABI ``empyrean_orbit_srp_params`` rules):
    a present row must have a finite ``amrat`` and ``cr`` both ``> 0``.
    """
    n = len(orbits)
    has_srp = np.zeros(n, dtype=np.uint8)
    srp_amrat = np.zeros(n, dtype=np.float64)
    srp_cr = np.zeros(n, dtype=np.float64)
    if orbits.srp is None or _is_unset(orbits, "srp"):
        return has_srp, srp_amrat, srp_cr

    srp = orbits.srp
    amrat = np.asarray(srp.amrat.to_numpy(zero_copy_only=False), dtype=np.float64)
    cr = np.asarray(srp.cr.to_numpy(zero_copy_only=False), dtype=np.float64)

    # A row is present exactly when its (non-nullable) amrat is non-null. quivr
    # returns NaN for a null sub-table row (and an all-null SRPParams even when
    # the caller never set `srp`), so a non-NaN amrat is the "real slot" gate.
    # Gating on non-NaN rather than finiteness means an explicit Inf amrat is
    # still "present" and gets rejected loudly below (never a silent drop).
    present = ~np.isnan(amrat)
    for i in np.nonzero(present)[0]:
        if not (np.isfinite(amrat[i]) and amrat[i] > 0.0):
            raise ValueError(
                f"orbits.srp.amrat[{i}] must be finite and > 0 (area-to-mass "
                f"ratio, m^2/kg); got {amrat[i]}"
            )
        if not (np.isfinite(cr[i]) and cr[i] > 0.0):
            raise ValueError(
                f"orbits.srp.cr[{i}] must be finite and > 0 (radiation-pressure "
                f"coefficient); got {cr[i]}"
            )
        has_srp[i] = 1
        srp_amrat[i] = amrat[i]
        srp_cr[i] = cr[i]
    return has_srp, srp_amrat, srp_cr
