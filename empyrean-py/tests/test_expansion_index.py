"""An expansion index is a value with its kind or a named reason, never a bare
number with NaN for "why not": on a fit's joint (read from the engine) and on
each retained mixture component (its switch statistic, its validity index and
its disc radius).

The fit is a synthetic arc (no real object's astrometry). The mixture shapes
are built through the same wire dict the extension emits, because no registered
fixture splits a mixture on this engine pin.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from empyrean import ExpansionIndex, MixtureChains, determine, read_ades
from empyrean.od.result import ODConfig
from empyrean.orbits.joint import _ASSERTED_SOURCE_NONE, PackedJoint, PackedJoints
from empyrean.propagation.mixtures import ComponentStatus, build_mixture_chains

FIXTURES = Path(__file__).parent.parent.parent / "empyrean-c" / "tests" / "fixtures"

REASONS = [
    "no_curvature_propagated",
    "curvature_not_retained",
    "assessment_failed",
    "position_block_not_positive_definite",
    "velocity_block_not_positive_definite",
    "both_blocks_not_positive_definite",
]


def _reason(verdict: str) -> dict[str, object]:
    return {"verdict": verdict, "kind": None, "first": None, "second": None}


def _formed(kind: str, first: float, second: float | None) -> dict[str, object]:
    return {"verdict": "formed", "kind": kind, "first": first, "second": second}


def test_a_fits_joint_carries_the_engines_index_with_its_kind() -> None:
    optical, _radar = read_ades(FIXTURES / "synng_marsden.psv")
    fit = determine(optical, config=ODConfig()).single()
    joint = fit.orbit.covariance.joint(0)
    assert joint is not None and joint.expansion_index is not None
    idx = joint.expansion_index
    assert idx.verdict == "formed"
    assert idx.kind == "state_expansion_whitened"
    assert idx.first is not None and idx.second is not None


def test_a_reason_carries_no_value_and_a_value_carries_its_kind() -> None:
    for verdict in REASONS:
        got = ExpansionIndex.from_wire(_reason(verdict))
        assert got == ExpansionIndex(verdict, None, None, None)
    one = ExpansionIndex.from_wire(_formed("position_trace_growth", 2.5, None))
    assert one == ExpansionIndex("formed", "position_trace_growth", 2.5, None)
    assert ExpansionIndex.from_wire(None) is None
    with pytest.raises(ValueError):
        ExpansionIndex.from_wire({"verdict": "formed", "kind": None, "first": 1.0, "second": None})
    with pytest.raises(ValueError):
        ExpansionIndex.from_wire(
            {"verdict": "assessment_failed", "kind": None, "first": 1.0, "second": None}
        )


def test_the_joint_table_round_trips_the_index_and_nulls_what_is_absent() -> None:
    tri = np.eye(6)[np.tril_indices(6)]

    def joint(idx: ExpansionIndex | None) -> PackedJoint:
        wire = {
            "layout_present": 0b111111,
            "layout_considered": 0,
            "layout_marginalized": 0,
            "width": 6,
            "tri": tri,
            "kind": 0,
            "quality": 0,
            "cov_rank": 0,
            "cov_null_axes": 0,
            "cov_min_eig_corr": float("nan"),
            "functional": 0,
            "provenance": 0,
            "asserted_source": _ASSERTED_SOURCE_NONE,
        }
        out = PackedJoint.from_wire(wire)
        return PackedJoint(**{**out.__dict__, "expansion_index": idx})

    rows = [
        joint(ExpansionIndex("formed", "sky_curvature", 0.5, 0.75)),
        joint(ExpansionIndex("curvature_not_retained", None, None, None)),
        joint(None),
    ]
    table = PackedJoints.from_joints(rows)
    assert [table.joint(i).expansion_index for i in range(3)] == [r.expansion_index for r in rows]
    # A reason is a null value column, never NaN.
    assert table.expansion_first.to_pylist() == [0.5, None, None]
    assert table.expansion_verdict.to_pylist() == ["formed", "curvature_not_retained", None]


def _mixture_wire(rows: list[tuple[object, object, float | None]]) -> dict[str, object]:
    n = len(rows)
    tri = np.eye(6)[np.tril_indices(6)]
    joint = {
        "layout_present": 0b111111,
        "layout_considered": 0,
        "layout_marginalized": 0,
        "width": 6,
        "tri": tri,
        "kind": 0,
        "quality": 0,
        "cov_rank": 0,
        "cov_null_axes": 0,
        "cov_min_eig_corr": float("nan"),
        "functional": 0,
        "provenance": 0,
        "asserted_source": _ASSERTED_SOURCE_NONE,
    }
    mix: dict[str, object] = {
        "mixture_orbit_index": np.zeros(n, dtype=np.uint32),
        "mixture_orbit_id": ["a"] * n,
        "mixture_ca_epoch_mjd_tdb": np.full(n, 60000.0),
        "mixture_component_index": np.arange(n, dtype=np.uint32),
        "mixture_weight": np.full(n, 1.0 / n),
        "mixture_mean": np.zeros((n, 6)),
        "mixture_covariance": [dict(joint) if r[1] is not None else None for r in rows],
        "mixture_status": ["Resolved"] * n,
        "mixture_rho": [None] * n,
        "mixture_frame": np.zeros(n, dtype=np.int64),
        "mixture_origin": np.full(n, 399, dtype=np.int64),
        "mixture_expansion_index": [r[0] for r in rows],
        "mixture_validity_index": [r[1] for r in rows],
        "mixture_disc_radius_km": [r[2] for r in rows],
    }
    return {"mixtures": mix}


def test_a_components_indices_and_disc_radius_read_back_with_kind_or_reason() -> None:
    wire = _mixture_wire(
        [
            (
                _formed("position_trace_growth", 7.5, None),
                _formed("state_expansion_whitened", 0.25, 0.5),
                6371.0,
            ),
            (None, _reason("curvature_not_retained"), None),
            (None, None, None),
        ]
    )
    table = build_mixture_chains(wire, "tdb")
    assert isinstance(table, MixtureChains)
    comps = table.to_chains(0)[0]
    a, b, c = comps
    assert a.expansion_index == ExpansionIndex("formed", "position_trace_growth", 7.5, None)
    assert a.validity_index == ExpansionIndex("formed", "state_expansion_whitened", 0.25, 0.5)
    assert a.disc_radius_km == 6371.0
    assert b.expansion_index is None and b.disc_radius_km is None
    assert b.validity_index == ExpansionIndex("curvature_not_retained", None, None, None)
    assert c.joint is None and c.validity_index is None
    assert a.status is ComponentStatus.RESOLVED
    # The columns carry null, never NaN, for what the engine did not form.
    assert table.validity_first.to_pylist() == [0.25, None, None]
    assert table.disc_radius_km.to_pylist() == [6371.0, None, None]


def test_a_joint_without_its_validity_index_is_refused() -> None:
    wire = _mixture_wire([(None, _reason("assessment_failed"), None)])
    mix = wire["mixtures"]
    assert isinstance(mix, dict)
    mix["mixture_validity_index"] = [None]
    with pytest.raises(ValueError, match="validity index"):
        build_mixture_chains(wire, "tdb")
