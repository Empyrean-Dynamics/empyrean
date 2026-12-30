"""The default weighting through Python: every row as core weights it, bit for bit.

One arc (``empyrean-c/tests/fixtures/weights_arc.psv``: a night of twelve CCD
rows at one station, a second one, a night of eight rows with two ``UNK``
rows, and four rows of a station with one photographic, one CMOS and two CCD
rows) is fitted with the default ``ODConfig``. The expected values are the ones
the C ABI test ``weights_parity`` proves equal to core's own weights, computed
live there; the Rust wrapper and the CLI pin the same table.
"""

from __future__ import annotations

import struct
from pathlib import Path

from empyrean import ODConfig, determine, read_ades

ARC = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures" / "weights_arc.psv"

# (sigma_ra_used bits, sigma_dec_used bits, source (0 = stated, 1 = preset), scale bits,
# type reading (1 = unknown read as photographic, 0 = none)) per row.
WEIGHTS = [
    (0x400400000000157B, 0x40040000000006CB, 1, 0x3FF0000000000000, 1),
    (0x4004000000001584, 0x40040000000006CB, 1, 0x3FF0000000000000, 1),
    (0x3FF3988E14097926, 0x3FF3988E14093CE7, 1, 0x3FF3988E1409212E, 0),
    (0x3FF3988E14097949, 0x3FF3988E14093CE7, 1, 0x3FF3988E1409212E, 0),
    (0x3FF3988E1409796A, 0x3FF3988E14093CE7, 1, 0x3FF3988E1409212E, 0),
    (0x3FF3988E1409798E, 0x3FF3988E14093CE7, 1, 0x3FF3988E1409212E, 0),
    (0x3FF3988E140979AF, 0x3FF3988E14093CE7, 1, 0x3FF3988E1409212E, 0),
    (0x3FF3988E140979D1, 0x3FF3988E14093CE7, 1, 0x3FF3988E1409212E, 0),
    (0x3FFBB67AE85890F6, 0x3FFBB67AE8585FAC, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589100, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589109, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589114, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE858911D, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589126, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589130, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE858913B, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589144, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE858914E, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589157, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589162, 0x3FFBB67AE8585FAB, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589726, 0x3FFBB67AE8585F3F, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589733, 0x3FFBB67AE8585F3F, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589741, 0x3FFBB67AE8585F3F, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE858974D, 0x3FFBB67AE8585F3E, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589759, 0x3FFBB67AE8585F3E, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589765, 0x3FFBB67AE8585F3E, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589772, 0x3FFBB67AE8585F3D, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE858977D, 0x3FFBB67AE8585F3D, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589789, 0x3FFBB67AE8585F3C, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE8589796, 0x3FFBB67AE8585F3C, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE85897A3, 0x3FFBB67AE8585F3C, 1, 0x3FFBB67AE8584CAA, 0),
    (0x3FFBB67AE85897AF, 0x3FFBB67AE8585F3C, 1, 0x3FFBB67AE8584CAA, 0),
    (0x4004000000001BF5, 0x400400000000061A, 1, 0x3FF0000000000000, 0),
    (0x3F847AE162CE53F2, 0x3F847AE14DB6F014, 0, 0x3FF0000000000000, 0),
    (0x3FF0000000008BF4, 0x3FF0000000001E80, 1, 0x3FF0000000000000, 0),
    (0x3FF8000000005C9B, 0x3FF800000000149B, 1, 0x3FF0000000000000, 0),
    (0x3FF0000000008C26, 0x3FF0000000001E7E, 1, 0x3FF0000000000000, 0),
    (0x3FF0000000008C53, 0x3FF0000000001E7D, 1, 0x3FF0000000000000, 0),
]


def _bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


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
        got = (_bits(ra[i]), _bits(dec[i]), got_source, _bits(scale[i]), got_reading)
        assert got == w, f"row {i}: {got} != {w}"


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
