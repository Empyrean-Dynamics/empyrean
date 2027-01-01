"""Checks on an SPK file before it is attached to the context.

``initialize(spk=[...])`` hands each file to the engine, which refuses one it
cannot read. These checks say, by name and before the engine is touched, what
a caller most often gets wrong: a path that is not there, a file that is not
an SPK, and an SPK that holds no body empyrean can place.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterable, Sequence

from empyrean._convert import _NAIF_TO_NAME

# The NAIF ids of the spacecraft the engine registers an observatory code for
# (JWST 274, HST 250, Gaia 258, WISE C51). The engine's own table is the
# authority; this list names the same four.
_SPACECRAFT_NAIF_IDS = {-170: "JWST", -48: "HST", -123: "Gaia", -163: "WISE"}

_RECORD = 1024


def _segment_targets(path: str) -> set[int]:
    """The NAIF ids of the bodies an SPK file holds segments for."""
    with open(path, "rb") as f:
        head = f.read(_RECORD)
        if len(head) < _RECORD or not head.startswith(b"DAF/SPK"):
            raise ValueError(
                f"{path!r} is not an SPK file: it does not begin with the DAF/SPK "
                "marker. initialize(spk=...) takes binary SPK kernels (.bsp)."
            )
        order = "<" if head[88:96].startswith(b"LTL-IEEE") else ">"
        nd, ni, fward = struct.unpack(order + "iii", head[8:12] + head[12:16] + head[76:80])
        size = nd + (ni + 1) // 2  # doubles per summary
        targets: set[int] = set()
        record = fward
        while record > 0:
            f.seek((record - 1) * _RECORD)
            block = f.read(_RECORD)
            if len(block) < _RECORD:
                raise ValueError(f"{path!r} is a truncated SPK file")
            nxt, _prev, count = struct.unpack(order + "ddd", block[:24])
            for k in range(int(count)):
                at = 24 + k * size * 8
                ints = struct.unpack(order + f"{ni}i", block[at + nd * 8 : at + nd * 8 + ni * 4])
                targets.add(int(ints[0]))
            record = int(nxt)
    return targets


def _known(naif_id: int) -> bool:
    return naif_id in _SPACECRAFT_NAIF_IDS or naif_id in _NAIF_TO_NAME or naif_id >= 2_000_000


def check_spk_files(spk: Iterable[str | os.PathLike[str]] | str | os.PathLike[str]) -> list[str]:
    """Validate SPK paths and return them as strings.

    Raises
    ------
    FileNotFoundError
        A path that is not a file.
    ValueError
        A file that is not an SPK, or an SPK with no segment for a body
        empyrean knows (a planet, the Sun, the Moon, a barycentre, a numbered
        asteroid, or one of the spacecraft with an observatory code: JWST,
        Gaia, WISE). An HST file (-48) is accepted and attached, but its type
        10 segments are not read, so the observer ``250`` is refused later.
    TypeError
        ``spk`` is a bare string or path rather than a sequence of them.
    """
    if isinstance(spk, (str, os.PathLike)):
        raise TypeError(
            "spk must be a list of SPK file paths, for example spk=['jwst_rec.bsp'], "
            f"not the single path {os.fspath(spk)!r}"
        )
    paths: Sequence[str] = [os.fspath(p) for p in spk]
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"SPK file {path!r} does not exist or is not a file")
        targets = _segment_targets(path)
        if not any(_known(t) for t in targets):
            raise ValueError(
                f"{path!r} is an SPK file with segments for NAIF ids {sorted(targets)}, "
                "none of which empyrean can place: it knows the planets, the Sun, the "
                "Moon, the barycentres, numbered asteroids, and JWST (-170), Gaia (-123) "
                "and WISE (-163), the SPK segment types 2 and 13 it reads. Nothing was loaded."
            )
    return list(paths)
