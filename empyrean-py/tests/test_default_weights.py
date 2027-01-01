"""The default weighting through Python: every row as core weights it.

One arc (``empyrean-c/tests/fixtures/weights_arc.psv``: a night of twelve CCD
rows at one station, a second one, a night of eight rows with two ``UNK``
rows, and four rows of a station with one photographic, one CMOS and two CCD
rows) is fitted with the default ``ODConfig``. The expected values are the ones
the C ABI test ``weights_parity`` proves equal to core's own weights, computed
live there; the Rust wrapper and the CLI pin the same table.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from empyrean import ODConfig, determine, read_ades

ARC = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures" / "weights_arc.psv"

# (sigma_ra_used, sigma_dec_used, source (0 = stated, 1 = preset), scale,
# type reading (1 = unknown read as photographic, 0 = none)) per row.
WEIGHTS = [
    (2.500000000002442, 2.5000000000007723, 1, 1.0, 1),
    (2.500000000002446, 2.5000000000007723, 1, 1.0, 1),
    (1.2247448713965894, 1.2247448713931648, 1, 1.224744871391589, 0),
    (1.2247448713965972, 1.2247448713931648, 1, 1.224744871391589, 0),
    (1.2247448713966045, 1.2247448713931648, 1, 1.224744871391589, 0),
    (1.2247448713966125, 1.2247448713931648, 1, 1.224744871391589, 0),
    (1.2247448713966198, 1.2247448713931648, 1, 1.224744871391589, 0),
    (1.2247448713966274, 1.2247448713931648, 1, 1.224744871391589, 0),
    (1.7320508075727594, 1.7320508075699577, 1, 1.7320508075688772, 0),
    (1.7320508075727616, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.7320508075727636, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.732050807572766, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.732050807572768, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.73205080757277, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.7320508075727723, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.7320508075727747, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.7320508075727767, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.732050807572779, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.732050807572781, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.7320508075727834, 1.7320508075699574, 1, 1.7320508075688772, 0),
    (1.7320508075731111, 1.7320508075699335, 1, 1.7320508075688772, 0),
    (1.732050807573114, 1.7320508075699335, 1, 1.7320508075688772, 0),
    (1.7320508075731171, 1.7320508075699335, 1, 1.7320508075688772, 0),
    (1.7320508075731198, 1.7320508075699332, 1, 1.7320508075688772, 0),
    (1.7320508075731225, 1.7320508075699332, 1, 1.7320508075688772, 0),
    (1.7320508075731251, 1.7320508075699332, 1, 1.7320508075688772, 0),
    (1.732050807573128, 1.732050807569933, 1, 1.7320508075688772, 0),
    (1.7320508075731305, 1.732050807569933, 1, 1.7320508075688772, 0),
    (1.7320508075731331, 1.7320508075699328, 1, 1.7320508075688772, 0),
    (1.732050807573136, 1.7320508075699328, 1, 1.7320508075688772, 0),
    (1.732050807573139, 1.7320508075699328, 1, 1.7320508075688772, 0),
    (1.7320508075731416, 1.7320508075699328, 1, 1.7320508075688772, 0),
    (2.5000000000031783, 2.5000000000006937, 1, 1.0, 0),
    (0.010000000789469585, 0.010000000175629999, 0, 1.0, 0),
    (1.0000000000079554, 1.0000000000017337, 1, 1.0, 0),
    (1.500000000005264, 1.5000000000011713, 1, 1.0, 0),
    (1.0000000000079665, 1.0000000000017333, 1, 1.0, 0),
    (1.0000000000079765, 1.000000000001733, 1, 1.0, 0),
]


# How far a weight may sit from the recorded one, relative: another processor or
# math library rounds the last digits differently.
BAND = 1e-9


def test_a_default_fit_weights_each_row_as_core_does() -> None:
    optical, _radar = read_ades(ARC)
    res = determine(optical, config=ODConfig()).residuals
    assert len(res) == len(WEIGHTS)
    ra = res.sigma_ra_used_arcsec.to_pylist()
    dec = res.sigma_dec_used_arcsec.to_pylist()
    src = res.sigma_source.to_pylist()
    scale = res.sigma_scale_applied.to_pylist()
    reading = res.type_reading.to_pylist()
    for i, w in enumerate(WEIGHTS):
        assert src[i] in ("reported", "preset"), f"row {i}: source {src[i]!r}"
        got_source = 0 if src[i] == "reported" else 1
        got_reading = 0 if reading[i] is None else 1
        assert reading[i] in (None, "unk_as_photographic"), f"row {i}: {reading[i]!r}"
        assert (got_source, got_reading) == (w[2], w[4]), f"row {i}"
        got = (ra[i], dec[i], scale[i])
        assert got == pytest.approx((w[0], w[1], w[3]), rel=BAND, abs=0.0), f"row {i}"


def test_the_default_keeps_a_stated_webb_sigma_and_the_paper_alone_does_not() -> None:
    from empyrean import WeightingConfig, WeightingPreset

    optical, _radar = read_ades(ARC)

    def webb(config):
        res = determine(optical, config=config).residuals
        ids = res.obs_id.to_pylist()
        ra = res.sigma_ra_used_arcsec.to_pylist()
        dec = res.sigma_dec_used_arcsec.to_pylist()
        return {i: (a, d) for i, a, d in zip(ids, ra, dec, strict=True) if i.startswith("SYNWEBB")}

    default = webb(ODConfig())
    assert len(default) == 2
    stated = default["SYNWEBB0000000000000001"]
    assert all(abs(v - 0.010) < 1e-8 for v in stated), stated
    paper = webb(ODConfig(weighting=WeightingConfig(preset=WeightingPreset.VFCC2017)))
    assert len(paper) == 2
    for pair in paper.values():
        assert all(abs(v - 1.5) < 1e-6 for v in pair), pair


def _arc_with_mode(mode: str, tmp_path: Path) -> Path:
    lines = ARC.read_text().splitlines()
    out = lines[:2]
    for line in lines[2:]:
        cols = line.split("|")
        cols[5] = mode
        out.append("|".join(cols))
    path = tmp_path / "arc.psv"
    path.write_text("\n".join(out) + "\n")
    return path


def test_a_row_with_no_type_is_refused_with_its_fields(tmp_path: Path) -> None:
    optical, _radar = read_ades(_arc_with_mode("", tmp_path))
    failure = determine(optical, config=ODConfig()).failures["SYNWTS1"]
    assert failure.od_detail is not None
    assert failure.od_detail["variant"] == "no_observation_type"
    fields = failure.od_detail["fields"]
    assert fields["row"] == 0
    assert fields["obs_id"] == "SYNWEIGHTS000000000000001"
    assert fields["obs_code"] == "006"
    assert fields["mode"] is None
    assert failure.category["code"] == -1


def test_a_row_of_a_type_the_paper_lacks_is_refused_with_its_mode(tmp_path: Path) -> None:
    optical, _radar = read_ades(_arc_with_mode("BOGUS", tmp_path))
    failure = determine(optical, config=ODConfig()).failures["SYNWTS1"]
    assert failure.od_detail["variant"] == "type_not_in_paper"
    assert failure.od_detail["fields"]["mode"] == "BOGUS"
    assert failure.od_detail["fields"]["row"] == 0


def test_a_caller_nightly_layer_replaces_the_presets_in_scope() -> None:
    from empyrean import NightlyScope, WeightingConfig, WeightingLayer, WeightingLayerKind

    optical, _radar = read_ades(ARC)

    def scales(config):
        res = determine(optical, config=config).residuals
        return res.sigma_scale_applied.to_pylist()[:2]

    assert scales(ODConfig()) == [1.0, 1.0]
    layer = WeightingLayer(
        kind=WeightingLayerKind.NIGHTLY_DEWEIGHTING,
        max_gap_days=0.5,
        nightly_scope=NightlyScope.EVERY_ROW,
    )
    inflated = scales(ODConfig(weighting=WeightingConfig(additional_layers=[layer])))
    assert all(s > 1.0 for s in inflated), inflated
