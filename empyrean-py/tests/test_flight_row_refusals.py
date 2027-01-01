"""A flight row the engine refuses reaches Python by name, with its fields.

The Rust layers pin the same record (the C ABI test builds each refusal and
reads its fields back; the wrapper test decodes the C record). This test pins
the Python layer: a failed object's ``od_detail`` and ``category`` arrive on
:class:`DetermineFailure` and on the error raised by asking for its orbit.
"""

from __future__ import annotations

import pytest
from empyrean.od.determine import _build_determine_results
from empyrean.od.result import DetermineFailedError

COMMON = {"orbit_id": "99942", "stage": "output epoch propagation", "epoch_mjd_tdb": 62240.5}


def _failed(detail: dict, category: dict, kind: str = "od") -> dict:  # type: ignore[type-arg]
    return {
        "objects": [
            {
                "object_id": "99942",
                "delivered": False,
                "error": "orbit 99942: the output epoch propagation has no map",
                "error_kind": kind,
                "iod_error": None,
                "od_detail": detail,
                "category": category,
            }
        ],
        "unmatched_orbit_ids": [],
    }


CONVERGENCE = {"name": "convergence", "code": -4, "message": None}


@pytest.mark.parametrize(
    ("variant", "extra"),
    [
        (
            "row_past_nominal_impact",
            {"impact_epoch_mjd_tdb": 62240.25, "body_origin": "Earth"},
        ),
        (
            "row_before_nominal_egress",
            {"egress_epoch_mjd_tdb": 62239.75, "body_origin": "Moon"},
        ),
        (
            "row_past_struck_component",
            {
                "split_epoch_mjd_tdb": 62240.125,
                "body_origin": "Earth",
                "component": 3,
                "periapsis_altitude_km": -412.5,
            },
        ),
    ],
)
def test_a_surface_refusal_arrives_with_its_fields(variant: str, extra: dict) -> None:  # type: ignore[type-arg]
    detail = {"variant": variant, "fields": {**COMMON, **extra}}
    results = _build_determine_results(_failed(detail, CONVERGENCE))
    failure = results.failures["99942"]
    assert failure.od_detail == detail
    assert failure.category == CONVERGENCE
    with pytest.raises(DetermineFailedError) as raised:
        results["99942"]
    assert raised.value.od_detail == detail
    assert raised.value.category["code"] == -4


def test_an_unnamed_refusal_is_unrecognised_with_its_message() -> None:
    detail = {
        "variant": "flight_row_unrecognised",
        "fields": {**COMMON, "message": "the engine refused this row"},
    }
    category = {"name": "unrecognised", "code": -6, "message": "the engine refused this row"}
    results = _build_determine_results(_failed(detail, category))
    failure = results.failures["99942"]
    assert failure.category["code"] == -6
    assert failure.category["message"] == "the engine refused this row"
    assert failure.od_detail["fields"]["message"] == "the engine refused this row"
