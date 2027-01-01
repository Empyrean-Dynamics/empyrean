"""Weighting disabled is one sigma on every row, `default_sigma_arcsec` (1 arcsec
when unset), whatever sigma a row states. 414 of 512 rows of one arc kept their
stated sigma before.
"""

from __future__ import annotations

import os
from pathlib import Path

import empyrean
import numpy as np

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


def test_weighting_disabled_is_one_sigma_on_every_row() -> None:
    from empyrean import ODConfig, WeightingConfig

    empyrean.initialize()
    optical, _radar = empyrean.read_ades(_apophis_with_stated_sigma(400))
    result = empyrean.determine(
        optical,
        config=ODConfig(weighting=WeightingConfig(enabled=False, default_sigma_arcsec=2.0)),
    )
    used = np.asarray(result.residuals.sigma_ra_used_arcsec.to_pylist(), dtype=float)
    assert len(used) > 0
    assert np.allclose(used, 2.0), (used.min(), used.max())
