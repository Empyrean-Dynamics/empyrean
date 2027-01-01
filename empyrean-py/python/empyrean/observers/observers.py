"""Observer state type."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import quivr as qv

from empyrean._convert import frame_to_int, int_to_frame, naif_to_origin, origin_to_naif
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.enums import Frame, Origin
from empyrean.coordinates.epoch import Epochs, _echo_epochs, _epochs_mjd_tdb, _require_epochs


class Observers(qv.Table):
    """Precomputed observer states as Cartesian coordinates.

    Each row is one MPC observatory at one epoch. The kinematic state
    lives inside a nested :class:`CartesianCoordinates` table, same
    schema as orbit positions, so frame and origin are explicit and
    consistent with the rest of the API. By default that's
    :attr:`Frame.ICRF` and :attr:`Origin.SSB`, the **construction
    basis**, and the one every downstream consumer (ephemeris
    generation, orbit determination) requires. Pass ``frame`` /
    ``origin`` to :meth:`from_code` / :meth:`from_codes` to get the
    states in another basis instead, for geometry work that wants one
    (e.g. heliocentric ecliptic site positions).

    Construct via :meth:`from_code` (single observatory, ``N`` epochs)
    or :meth:`from_codes` (cartesian product of ``N`` observatories ×
    ``M`` epochs). The top-level shortcut
    :func:`empyrean.get_observer_states` is the same as
    :meth:`from_codes`.

    ``observing_night`` is the YYYYMMDD local calendar date on which the
    observing night began, or null when unavailable (space-based
    observers, or a site without a longitude): the UTC epoch is shifted
    by the site's east longitude to local mean solar time, and epochs
    before local noon stamp the previous date. MPC east-of-Greenwich
    longitudes in ``[0, 360)`` are wrapped to signed ``[-180, 180]``
    before the fold, so a site west of Greenwich (e.g. 289°E in Chile)
    shifts by −71°, not +19 hours.
    """

    obs_code = qv.LargeStringColumn()
    coordinates = CartesianCoordinates.as_column()
    observing_night = qv.Int32Column(nullable=True)  # YYYYMMDD or null
    # The observation time as stated, when the observer was built from a
    # stamp (:meth:`from_stamps`): its scale, ``"utc"`` or ``"ut"``, and the
    # MJD in that scale. Null when it was built from a TDB or UTC epoch
    # (:meth:`from_codes`), which keeps no stamp. The ``coordinates`` epoch is
    # the TDB instant the stamp's conversion defines.
    stamp_scale = qv.LargeStringColumn(nullable=True)
    stamp_mjd = qv.Float64Column(nullable=True)

    @classmethod
    def from_code(
        cls,
        obs_code: str,
        epochs: Epochs,
        frame: Frame | str | int = Frame.ICRF,
        origin: Origin | str | int = Origin.SSB,
    ) -> "Observers":
        """Observer states for a **single** observatory at ``N`` epochs.

        Returns an ``N``-row table, one row per epoch.

        Parameters
        ----------
        obs_code : str
            MPC observatory code (e.g. ``"W84"``, ``"F51"``, ``"274"``).
        epochs : Epochs
            ``N`` observation epochs, converted to TDB internally. Build
            one with ``Epochs.from_mjd(values, scale="tdb")`` (or
            ``scale="utc"``); a bare array is refused, as it carries no
            time scale.
        frame : Frame | str | int
            Reference frame for the returned states. Default
            :attr:`Frame.ICRF`. See :meth:`from_codes`.
        origin : Origin | str | int
            Body the states are relative to. Default
            :attr:`Origin.SSB`. See :meth:`from_codes`.

        Returns
        -------
        Observers
            Length-``N`` table: row ``i`` is the observer at ``epochs[i]``.

        Examples
        --------
        >>> times = Epochs.from_mjd([60500.0, 60501.0], scale="tdb")
        >>> obs = Observers.from_code("W84", times)
        >>> len(obs)
        2
        """
        # Validated here rather than only in `from_codes` so the refusal
        # names the entry point the caller actually used.
        _require_epochs(epochs, "Observers.from_code() epochs")
        return cls.from_codes([obs_code], epochs, frame=frame, origin=origin)

    @classmethod
    def from_codes(
        cls,
        obs_codes: Sequence[str],
        epochs: Epochs,
        frame: Frame | str | int = Frame.ICRF,
        origin: Origin | str | int = Origin.SSB,
    ) -> "Observers":
        """Observer states for the **cartesian product** of ``N``
        observatory codes × ``M`` epochs.

        Returns an ``N * M``-row table in **code-major** order: all
        ``M`` epochs for ``obs_codes[0]``, then all ``M`` epochs for
        ``obs_codes[1]``, and so on. Indexing into the result is
        therefore ``i * M + j`` for the (code ``i``, epoch ``j``) row.

        Parameters
        ----------
        obs_codes : list[str]
            ``N`` MPC observatory codes.
        epochs : Epochs
            ``M`` observation epochs, converted to TDB internally. Build
            one with ``Epochs.from_mjd(values, scale="tdb")`` (or
            ``scale="utc"``); a bare array is refused, as it carries no
            time scale.
        frame : Frame | str | int
            Reference frame for the returned states. Default
            :attr:`Frame.ICRF`.
        origin : Origin | str | int
            Body the states are relative to. Default :attr:`Origin.SSB`.

        Notes
        -----
        ``(Frame.ICRF, Origin.SSB)`` is the **construction basis**, the
        one ephemeris generation and orbit determination require, and the
        one to keep when the observers are headed there. Requesting it
        takes no transform at all: the states come back exactly as
        constructed, bit for bit. Any other basis rotates and/or
        translates them, which is what a consumer plotting observer
        geometry wants (e.g. heliocentric ecliptic site positions via
        ``frame=Frame.ECLIPTICJ2000, origin=Origin.SUN``).

        The ``frame`` / ``origin`` stamped on the returned table are read
        off the states the engine returned, not echoed from the request,
        so a table always reports the basis that actually produced it.

        Returns
        -------
        Observers
            ``N * M``-row table, code-major.

        Examples
        --------
        A spacecraft's code (``274`` JWST, ``258`` Gaia) needs its SPK file,
        attached in the call that builds the context. The engine reads SPK
        segment types 2 and 13; the registered HST file (``250``) is type 10,
        so ``250`` is refused by name, never placed from another source:

        >>> empyrean.initialize(spk=["jwst_rec.bsp"])  # doctest: +SKIP
        >>> times = Epochs.from_mjd([60000.0, 60001.0], scale="tdb")
        >>> obs = Observers.from_codes(["W84", "F51", "274"], times)
        >>> len(obs)
        6
        >>> obs.obs_code.to_pylist()
        ['W84', 'W84', 'F51', 'F51', '274', '274']
        """
        from empyrean._empyrean_rs import _get_observers

        epochs_mjd = _epochs_mjd_tdb(epochs, "Observers.from_codes() epochs")

        result = _get_observers(
            list(obs_codes), epochs_mjd, frame_to_int(frame), origin_to_naif(origin)
        )
        # The observer states are at the requested epochs (code-major over
        # the N×M grid): echo the caller's own supplied values back in the
        # caller's scale rather than storing the engine's TDB return.
        # Ephemeris generated from these observers reads its request scale
        # back off this sub-table.
        return cls._from_result(result, _echo_epochs(np.asarray(result["epoch"]), epochs), frame)

    @classmethod
    def from_stamps(
        cls,
        obs_codes: Sequence[str],
        mjd: "np.ndarray | Sequence[float]",
        scale: str,
        frame: Frame | str | int = Frame.ICRF,
        origin: Origin | str | int = Origin.SSB,
    ) -> "Observers":
        """Observer states at observation times **as stated**, ``"utc"`` or ``"ut"``.

        As :meth:`from_codes`, except the epochs are stamps the observer
        keeps: ``stamp_scale`` and ``stamp_mjd`` carry the stamp on every row,
        beside the TDB instant its conversion defines (the ``coordinates``
        epoch). The Earth's rotation reads a ``"ut"`` stamp as UT1, and the
        observing night is the stamp's own civil date.

        Parameters
        ----------
        obs_codes : list[str]
            ``N`` MPC observatory codes.
        mjd : array-like of float
            ``M`` observation times as MJD in ``scale``.
        scale : str
            ``"utc"`` (a stamp at or after 1960-01-01) or ``"ut"`` (before
            it). A UTC stamp before 1960, a UT stamp at or after it and a
            non-finite stamp are refused by name.
        frame, origin
            As :meth:`from_codes`.

        Returns
        -------
        Observers
            ``N * M``-row table, code-major, with the stamp columns set.
        """
        from empyrean._empyrean_rs import _get_observers

        scales = {"utc": 1, "ut": 2}
        if not isinstance(scale, str) or scale.lower() not in scales:
            raise ValueError(f"unknown stamp scale {scale!r}: expected 'utc' or 'ut'")
        values = np.asarray(mjd, dtype=np.float64).reshape(-1)
        result = _get_observers(
            list(obs_codes),
            values,
            frame_to_int(frame),
            origin_to_naif(origin),
            scales[scale.lower()],
        )
        tdb = Epochs.from_mjd(np.asarray(result["epoch"]), scale="tdb")
        return cls._from_result(result, tdb, frame)

    @classmethod
    def _from_result(
        cls, result: dict[str, Any], out_epochs: Epochs, frame: Frame | str | int
    ) -> "Observers":
        nights = result["observing_night"]
        night_list = [int(n) if n >= 0 else None for n in nights]

        # Basis as reported by the returned states, never echoed from the
        # request. `frame` is a table-level attribute in quivr, so a
        # mixed-frame return would be unrepresentable; surface it loudly
        # instead of silently keeping the first row's value.
        frames = np.asarray(result["frame"])
        origins = np.asarray(result["origin"])
        if len(frames) == 0:
            out_frame = int_to_frame(frame_to_int(frame))
        elif np.all(frames == frames[0]):
            out_frame = int_to_frame(int(frames[0]))
        else:
            raise ValueError(
                "observer states came back in more than one frame "
                f"({sorted({int(f) for f in frames})}); Observers carries a single "
                "table-level frame and cannot represent a mixed-frame table"
            )

        coordinates = CartesianCoordinates.from_kwargs(
            epochs=out_epochs,
            x=np.asarray(result["x"]),
            y=np.asarray(result["y"]),
            z=np.asarray(result["z"]),
            vx=np.asarray(result["vx"]),
            vy=np.asarray(result["vy"]),
            vz=np.asarray(result["vz"]),
            frame=out_frame.value,
            origin=[naif_to_origin(int(o)) for o in origins],
        )

        return cls.from_kwargs(
            obs_code=result["obs_code"],
            coordinates=coordinates,
            observing_night=night_list,
            stamp_scale=[
                {1: "utc", 2: "ut"}.get(int(k)) for k in np.asarray(result["stamp_scale"])
            ],
            stamp_mjd=[
                float(m) if int(k) != 0 else None
                for k, m in zip(
                    np.asarray(result["stamp_scale"]), np.asarray(result["stamp_mjd"]), strict=True
                )
            ],
        )
