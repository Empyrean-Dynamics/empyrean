"""A row no fit reads does not refuse a fit for what it reports.

An occultation record that states no position (no ``ra`` and ``dec``; it
carries the observer's position instead) and a row that reports a correlation
of -1, as the published observations of Apophis do, is not read by any fit, so
it is not refused for that correlation. A row the fit does read and that
reports a correlation of -1 is still refused by name. The rows here are built
in code: nine optical rows of a synthetic main-belt orbit over three nights
(read off that orbit's own ephemeris) and one occultation row.
"""

from __future__ import annotations

import empyrean
import pytest

HEADER = "permID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat|rmsCorr|sys|ctr|pos1|pos2|pos3"
# Nine optical rows; the first carries a correlation placeholder.
_OPTICAL = (
    "gen|CCD|F51|2025-12-01T07:55:12.000Z|339.926410762|-5.632679480|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-01T08:52:48.000Z|339.935703138|-5.629010145|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-01T09:50:24.000Z|339.945059945|-5.625335839|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-04T08:09:36.000Z|340.651955954|-5.350607890|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-04T09:07:12.000Z|340.661722721|-5.346737823|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-04T10:04:48.000Z|340.671554692|-5.342863583|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-11T08:24:00.000Z|342.466399190|-4.636873125|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-11T09:21:36.000Z|342.477161699|-4.632562081|0.5|0.5|Gaia3E|{corr}||||||\n",
    "gen|CCD|F51|2025-12-11T10:19:12.000Z|342.487988405|-4.628248006|0.5|0.5|Gaia3E|{corr}||||||\n",
)
OCCULTATION = (
    "gen|OCC|275|2025-12-04T03:00:45.360Z|nan|nan|0.0002|0.0004|Gaia3E|-1.0|"
    "ICRF_KM|399|-2687.346|-2086.551|1166.817"
)


def _arc(first_corr: str = "", with_occultation: bool = False) -> str:
    rows = [r.format(corr=first_corr if i == 0 else "") for i, r in enumerate(_OPTICAL)]
    if with_occultation:
        rows.append(OCCULTATION + "\n")
    return "# version=2022\n" + HEADER + "\n" + "".join(rows)


def _fit(text: str):
    empyrean.initialize()
    optical, _radar = empyrean.read_ades(text)
    return empyrean.determine(optical).single()


def test_the_arc_without_the_occultation_row_fits() -> None:
    assert _fit(_arc()).converged


def test_an_occultation_row_without_a_position_reporting_minus_one_is_not_refused() -> None:
    fit = _fit(_arc(with_occultation=True))
    assert fit.converged


def test_a_fitted_row_reporting_minus_one_is_still_refused() -> None:
    with pytest.raises(empyrean.DetermineFailedError, match=r"observation row 0 .*rmsCorr"):
        _fit(_arc(first_corr="-1.0"))
