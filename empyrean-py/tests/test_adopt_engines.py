"""Settings and refusals that arrived with the engines' newest releases.

The thrust frame has no default, the plan states the catalogue and program code
of each candidate and a weighting, and ``seed_prior`` is a fit setting. Each
check here crosses the Python wire without data, or raises the engine's own
refusal from a two-row arc.
"""

from __future__ import annotations

import numpy as np
import pytest
from empyrean import (
    Frame,
    InertialFixed,
    ODConfig,
    PlannedObservation,
    PlannedObservationKind,
    PlanningConfig,
    ThrustParams,
    read_ades,
)
from empyrean.coordinates.epoch import Epochs
from empyrean.od.determine import determine
from empyrean.orbits.thrust import ConstantRTN

_PSV = (
    "# version=2022\n"
    "permID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n"
    "|SYNTH01||CCD|703|2024-01-10T08:00:00.000Z|120.000000|15.000000|0.5|0.5|Gaia2\n"
    "|SYNTH01||CCD|703|2024-01-10T09:00:00.000Z|120.010000|15.004000|0.5|0.5|Gaia2\n"
)


# ── Thrust frames ──────────────────────────────────────────────


def test_an_inertially_fixed_direction_states_its_frame() -> None:
    with pytest.raises(TypeError):
        InertialFixed(direction=(0.0, 0.0, 1.0))  # type: ignore[call-arg]
    assert InertialFixed((0.0, 0.0, 1.0), "icrf").frame == "icrf"
    assert InertialFixed((0.0, 0.0, 1.0), Frame.ICRF).frame == "icrf"
    assert InertialFixed((0.0, 0.0, 1.0), "eclipticj2000").frame == "ecliptic_j2000"
    for bad in ("itrf93", Frame.ITRF93, None, "galactic"):
        with pytest.raises(ValueError, match=r"InertialFixed\.frame"):
            InertialFixed((0.0, 0.0, 1.0), bad)  # type: ignore[arg-type]


def test_a_correction_states_its_frame_and_a_frame_alone_is_kept() -> None:
    with pytest.raises(ValueError, match="dv_frame is required"):
        ThrustParams(arcs=[], dv_corrections=[(0.0, 0.0, 0.0)])
    tp = ThrustParams(arcs=[], dv_corrections=[(0.0, 0.0, 0.0)], dv_frame="eclipticj2000")
    assert tp.dv_frame == "ecliptic_j2000"
    assert ThrustParams(arcs=[]).dv_frame is None
    with pytest.raises(ValueError, match="dv_frame"):
        ThrustParams(arcs=[], dv_corrections=[(0.0, 0.0, 0.0)], dv_frame="itrf93")
    assert ConstantRTN(alpha_rad=0.0, beta_rad=0.0).alpha_rad == 0.0


# ── The plan ───────────────────────────────────────────────────


def _epoch() -> Epochs:
    return Epochs.from_mjd(np.array([61000.0]), scale="tdb")


def test_a_planned_optical_row_states_a_catalogue_and_a_program() -> None:
    p = PlannedObservation.optical(_epoch(), "G83", (0.2, 0.2))
    wire = p._to_wire_dict()
    assert (wire["optical_catalog"], wire["optical_program"]) == ("Gaia3", None)
    q = PlannedObservation.optical(
        _epoch(), "G83", (0.2, 0.2), optical_catalog="UCAC4", optical_program="02"
    )
    wire = q._to_wire_dict()
    assert (wire["optical_catalog"], wire["optical_program"]) == ("UCAC4", "02")
    none = PlannedObservation.optical(_epoch(), "G83", (0.2, 0.2), optical_catalog=None)
    assert none._to_wire_dict()["optical_catalog"] is None
    with pytest.raises(ValueError, match="RADAR candidate reads no optical_catalog"):
        PlannedObservation(
            epoch=_epoch(),
            kind=PlannedObservationKind.RADAR,
            optical_catalog="UCAC4",
            radar_bandwidth_hz=1e6,
            radar_freq_resolution_hz=0.1,
            radar_snr=50.0,
        )


def test_the_planning_config_carries_the_weighting_to_the_wire() -> None:
    wire = PlanningConfig()._to_wire_dict()
    assert wire["weighting"]["preset"] == "empyrean"
    assert wire["weighting"]["enabled"] is True


# ── seed_prior ─────────────────────────────────────────────────


def test_seed_prior_is_a_named_setting_and_an_unknown_one_is_refused() -> None:
    assert ODConfig().seed_prior == "starting_point"
    assert ODConfig(seed_prior="parameters")._to_wire_dict()["seed_prior"] == "parameters"
    with pytest.raises(ValueError, match="seed_prior"):
        ODConfig(seed_prior="prior")._to_wire_dict()


def test_seed_prior_parameters_with_no_seed_is_refused_by_the_engine(tmp_path) -> None:
    path = tmp_path / "obs.psv"
    path.write_text(_PSV)
    optical, _radar = read_ades(str(path))
    text = ""
    try:
        results = determine(optical, config=ODConfig(seed_prior="parameters"))
        text = " ".join(f.message for f in results.failures.values())
    except (ValueError, RuntimeError) as exc:  # the batch-level refusal is an exception
        text = str(exc)
    assert "seed_prior" in text and "seed" in text, text


def test_a_fit_says_why_a_row_was_not_debiased_and_leaves_radar_numbers_null() -> None:
    """The three new per-row columns reach Python: an optical row carries a
    reason (a name, or null when it was debiased) and no radar number."""
    from pathlib import Path

    from empyrean import ODConfig, read_ades

    arc = (
        Path(__file__).resolve().parents[2]
        / "empyrean-c"
        / "tests"
        / "fixtures"
        / "weights_arc.psv"
    )
    optical, _radar = read_ades(arc)
    res = determine(optical, config=ODConfig()).residuals
    names = {
        "debiasing_off",
        "no_catalogue",
        "catalogue_unknown",
        "catalogue_not_debiased_by_jpl",
        "reference_catalogue",
        "catalogue_not_in_table",
        "no_value_for_sky_cell",
    }
    reasons = res.not_debiased.to_pylist()
    assert len(reasons) == len(res)
    assert all(r is None or r in names for r in reasons), set(reasons)
    assert all(v is None for v in res.radar_minimal_detectable_bias.to_pylist())
    assert all(v is None for v in res.radar_set_statistic.to_pylist())
