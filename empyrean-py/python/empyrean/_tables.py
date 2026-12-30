"""Zero-row tables that cost nothing to hand back.

``Table.empty()`` builds every column again, about 0.2 ms for a warnings
table, which is as long as a whole one-row coordinate transform. Most calls
raise no warning, so most results carry such a table.
"""

from __future__ import annotations

from typing import TypeVar

import pyarrow as pa
import quivr as qv

_T = TypeVar("_T", bound=qv.Table)


_EMPTY: dict[type[qv.Table], pa.Table] = {}


def empty_table(cls: type[_T]) -> _T:
    """A zero-row ``cls``, equal to ``cls.empty()``.

    Each call returns its own ``cls``; the Arrow table under it is shared,
    which is safe because Arrow tables are immutable.
    """
    if cls not in _EMPTY:
        _EMPTY[cls] = cls.empty().table
    return cls.from_pyarrow(_EMPTY[cls], validate=False, permit_nulls=False)
