"""A rejection threshold that is not a number or is negative is refused by name; it
ran as the default before.
"""

from __future__ import annotations

import os
from pathlib import Path

import empyrean
import pytest

_APOPHIS = os.path.join(os.path.dirname(__file__), "fixtures", "99942_apophis_multiapp.psv")


def _apophis_with_stated_sigma(n_rows: int) -> str:
    """The first optical rows of the registered fixture, each stating a
    made-up sigma of 0.05 arcsec, so the weighting policy has a stated
    value to keep or replace."""
    out = []
    names: list[str] = []
    kept = 0
    for line in Path(_APOPHIS).read_text().splitlines():
        if line.startswith("#"):
            out.append(line)
            continue
        cells = line.split("|")
        if not names:
            names = [c.strip() for c in cells]
            out.append(line)
            continue
        if kept >= n_rows:
            break
        if "radar" in line.lower() or cells[names.index("mode")].strip() == "":
            continue
        cells[names.index("rmsRA")] = " 0.05"
        cells[names.index("rmsDec")] = " 0.05"
        out.append("|".join(cells))
        kept += 1
    return "\n".join(out) + "\n"


def test_a_rejection_threshold_that_is_not_a_number_is_refused() -> None:
    from empyrean import ODConfig, RejectionConfig

    empyrean.initialize()
    optical, _radar = empyrean.read_ades(_apophis_with_stated_sigma(60))
    for bad in (-1.0, float("nan"), -3.0, float("inf")):
        with pytest.raises(Exception, match=r"rejection\.lambda"):
            empyrean.determine(
                optical,
                config=ODConfig(rejection=RejectionConfig(enabled=True, lambda_=bad)),
            )
