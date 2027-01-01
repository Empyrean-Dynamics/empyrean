"""An initial-orbit failure reaches Python typed.

A two-row object cannot be fitted: initial orbit determination needs three
observations. The failure carries the cause as a mapping with the stable
snake_case variant name and its fields, and the exception raised when its
orbit is asked for carries the same cause as attributes.
"""

from __future__ import annotations

import pytest
from empyrean import DetermineFailedError, read_ades
from empyrean.od.determine import determine

_PSV = (
    "# version=2022\n"
    "permID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n"
    "|SYNTH01||CCD|703|2024-01-10T08:00:00.000Z|120.000000|15.000000|0.5|0.5|Gaia2\n"
    "|SYNTH01||CCD|703|2024-01-10T09:00:00.000Z|120.010000|15.004000|0.5|0.5|Gaia2\n"
)


def _two_row_failure(tmp_path):
    path = tmp_path / "obs.psv"
    path.write_text(_PSV)
    optical, _radar = read_ades(str(path))
    results = determine(optical)
    (failure,) = results.failures.values()
    return results, failure


def test_two_rows_fail_as_insufficient_observations_with_the_count(tmp_path) -> None:
    _, failure = _two_row_failure(tmp_path)
    assert failure.kind == "iod"
    assert failure.iod_error == {
        "variant": "insufficient_observations",
        "fields": {"n_obs": 2},
    }


def test_the_exception_carries_the_cause_as_attributes(tmp_path) -> None:
    results, failure = _two_row_failure(tmp_path)
    with pytest.raises(DetermineFailedError) as exc:
        results["SYNTH01"]
    assert isinstance(exc.value, ValueError)
    assert exc.value.object_id == "SYNTH01"
    assert exc.value.kind == "iod"
    assert exc.value.iod_error == failure.iod_error
