"""Every weighting and rejection control through Python.

The arc is the weights arc with three rows moved off the orbit (data rows 12,
18 and 25 by 36, 7.2 and 2.9 arcsec of RA), so that a gross error, a blunder
and a statistical outlier are each in it. Each case states one control; its
fit is digested (every row's sigma, scale and kept flag, the fit's residual
RMS and reduced chi-square, the delivered orbit and the diagonal of its
covariance, the rejection gate stated and whether it ran, the
cap warning) and compared with the digest the C ABI test ``controls_parity``
proves equal core's, computed live there. The Rust wrapper and the CLI pin the
same digests.
"""

from __future__ import annotations

import os
import struct
import types
from pathlib import Path

import pytest
from empyrean import (
    CovarianceInformation,
    NightlyScheme,
    NightlyScope,
    NoiseModel,
    ODConfig,
    RejectionConfig,
    RejectionKind,
    RejectionSchedule,
    SigmaPolicy,
    SigmaScope,
    WeightingConfig,
    WeightingLayer,
    WeightingLayerKind,
    WeightingPreset,
    determine,
    read_ades,
)

ARC = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures" / "weights_arc.psv"

# The digest of each control's fit, in the order of CASES.
PINNED = {
    "default": 0x8E4706EFFA85514D,
    "nightly_off": 0x6BD5F6052AAA0FA7,
    "nightly_full_batch": 0x12A9E4058648CB14,
    "nightly_gap": 0x6BD5F6052AAA0FA7,
    "sigma_scope_every_row": 0x5D11426B34F00816,
    "sigma_scope_stated_only": 0xFDFC92492BCD6897,
    "rule_without_sigma": 0x1091329221E266A8,
    "sigma_policy_replace": 0x9E9D6DF26300DB7B,
    "sigma_policy_default_only": 0xF3743E6D7ADBF735,
    "student_t_blunder_expected": 0x1A0C22B9B74813AA,
    "rejection_cmc2003": 0xA6C78A8838AE7082,
    "rejection_blunder": 0xD0CCBA65269AE1E1,
    "rejection_adaptive_worst_first": 0xD656F7FD7363347F,
    "rejection_adaptive_simultaneous": 0x680D776357B86AEC,
    "rejection_swamped_engine": 0x787B236CF1C97DC6,
    "rejection_swamped_worst_first": 0x95EA52922C4CD977,
    "rejection_cap_one_row": 0xFF2145D3967F6C82,
    "rejection_off": 0x9CFDE816DE402FA2,
    "convergence_statistical": 0xAC3E0B9AA5BD2DF4,
}

MOVES = {12: 0.01, 18: 0.002, 25: 0.0008}
# The swamped arc moves ten consecutive rows of one night (data rows 14 to 24
# but 18) by 10.8 arcsec of RA, a block the worst-first removal cannot clear one
# row at a time.
SWAMPED_MOVES = {**MOVES, **{r: 0.003 for r in range(14, 25) if r != 18}}
SWAMPED_CASES = {"rejection_swamped_engine", "rejection_swamped_worst_first"}


def _outlier_arc(tmp_path: Path, moves: dict[int, float], name: str) -> Path:
    out = []
    for i, line in enumerate(ARC.read_text().splitlines()):
        row = i - 2
        if row >= 0:
            cols = line.split("|")
            if row in moves:
                cols[9] = f"{float(cols[9]) + moves[row]:.5f}"
            # Four rows state a sigma of 3 arcsec (rmsRA, rmsDec), above what
            # the preset gives them, so that the sigma policy has a stated
            # value to keep, floor or replace.
            if 3 <= row <= 6:
                cols[11] = cols[12] = "3.0"
            line = "|".join(cols)
        out.append(line)
    path = tmp_path / name
    path.write_text("\n".join(out) + "\n")
    return path


def _bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def _fnv(values: list[int]) -> int:
    h = 0xCBF29CE484222325
    for v in values:
        for b in v.to_bytes(8, "little"):
            h ^= b
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _rule(code: str, sigma, scope: SigmaScope, scale: float) -> WeightingLayer:
    return WeightingLayer(
        kind=WeightingLayerKind.OBSERVATORY_RULE,
        obs_code=code,
        sigma=None if sigma is None else (sigma, sigma),
        sigma_scope=scope,
        scale=scale,
    )


def _nightly(gap: float, scope: NightlyScope, scheme: NightlyScheme) -> WeightingLayer:
    return WeightingLayer(
        kind=WeightingLayerKind.NIGHTLY_DEWEIGHTING,
        max_gap_days=gap,
        nightly_scope=scope,
        nightly_scheme=scheme,
    )


def _adaptive(**kw) -> RejectionConfig:
    return RejectionConfig(enabled=True, chi2_base=2.5, lambda_=20.0, max_threshold=3.0, **kw)


def _layers(*layers: WeightingLayer) -> ODConfig:
    return ODConfig(weighting=WeightingConfig(additional_layers=list(layers)))


CASES: dict[str, ODConfig] = {
    "default": ODConfig(),
    "nightly_off": ODConfig(weighting=WeightingConfig(preset_nightly=False)),
    "nightly_full_batch": _layers(_nightly(0.5, NightlyScope.CCD_ROWS, NightlyScheme.FULL_BATCH)),
    "nightly_gap": _layers(_nightly(0.0005, NightlyScope.EVERY_ROW, NightlyScheme.VFCC2017)),
    "sigma_scope_every_row": _layers(_rule("274", 0.5, SigmaScope.EVERY_ROW, 1.0)),
    "sigma_scope_stated_only": _layers(_rule("274", 0.5, SigmaScope.STATED_ONLY, 1.0)),
    "rule_without_sigma": _layers(_rule("274", None, SigmaScope.EVERY_ROW, 2.0)),
    "sigma_policy_replace": ODConfig(
        weighting=WeightingConfig(preset=WeightingPreset.VFCC2017, sigma_policy=SigmaPolicy.REPLACE)
    ),
    "sigma_policy_default_only": ODConfig(
        weighting=WeightingConfig(
            preset=WeightingPreset.VFCC2017, sigma_policy=SigmaPolicy.DEFAULT_ONLY
        )
    ),
    "student_t_blunder_expected": ODConfig(
        weighting=WeightingConfig(
            noise_model=NoiseModel.student_t(4.0),
            covariance_information=CovarianceInformation.EXPECTED,
        ),
        rejection=RejectionConfig(enabled=True, kind=RejectionKind.BLUNDER),
    ),
    "rejection_cmc2003": ODConfig(
        rejection=RejectionConfig(
            enabled=True, kind=RejectionKind.CMC2003, chi2_rej=200.0, chi2_rec=100.0
        )
    ),
    "rejection_blunder": ODConfig(
        rejection=RejectionConfig(enabled=True, kind=RejectionKind.BLUNDER)
    ),
    "rejection_adaptive_worst_first": ODConfig(
        rejection=_adaptive(schedule=RejectionSchedule.WORST_FIRST)
    ),
    "rejection_adaptive_simultaneous": ODConfig(
        rejection=_adaptive(schedule=RejectionSchedule.SIMULTANEOUS)
    ),
    "rejection_cap_one_row": ODConfig(rejection=_adaptive(max_rejected_rows=1)),
    "rejection_off": ODConfig(rejection=RejectionConfig(enabled=False)),
    "convergence_statistical": ODConfig(convergence_tol=1e-5),
    "rejection_swamped_engine": ODConfig(rejection=_adaptive()),
    "rejection_swamped_worst_first": ODConfig(
        rejection=_adaptive(schedule=RejectionSchedule.WORST_FIRST)
    ),
}

KIND_CODE = {RejectionKind.ADAPTIVE: 0, RejectionKind.CMC2003: 1, RejectionKind.BLUNDER: 2}


def _digest(optical, config: ODConfig) -> tuple[int, int, int]:
    results = determine(optical, config=config)
    fit = results[next(iter(results))]
    obs = fit.observations
    ra = obs.sigma_ra_used_arcsec.to_pylist()
    dec = obs.sigma_dec_used_arcsec.to_pylist()
    scale = obs.sigma_scale_applied.to_pylist()
    selected = obs.selected.to_pylist()
    values: list[int] = []
    for i in range(len(ra)):
        values += [_bits(ra[i]), _bits(dec[i]), _bits(scale[i]), int(bool(selected[i]))]
    values += [
        _bits(fit.summary.rms_ra_arcsec),
        _bits(fit.summary.rms_dec_arcsec),
        _bits(fit.summary.reduced_chi2),
        int(fit.summary.num_selected),
    ]
    c = fit.orbit.coordinates
    # The delivered orbit and the diagonal of its covariance: the information
    # matrix a non-Gaussian fit inverts moves the covariance and not the rows.
    for name in ("x", "y", "z", "vx", "vy", "vz"):
        values.append(_bits(getattr(c, name)[0].as_py()))
    values += [_bits(float(fit.covariance[i][i])) for i in range(6)]
    values += [
        KIND_CODE[fit.rejection_kind],
        int(fit.rejection_enabled),
    ]
    cap = sum(1 for w in fit.od_warnings if w.kind == "rejection_cap_reached")
    values.append(cap)
    return _fnv(values), int(fit.summary.num_selected), cap


def test_every_control_reaches_the_fit_as_core_has_it(tmp_path: Path) -> None:
    plain, _radar = read_ades(_outlier_arc(tmp_path, MOVES, "outlier_arc.psv"))
    swamped, _radar = read_ades(_outlier_arc(tmp_path, SWAMPED_MOVES, "swamped_arc.psv"))
    assert set(CASES) == set(PINNED)
    for name, config in CASES.items():
        got, kept, cap = _digest(swamped if name in SWAMPED_CASES else plain, config)
        if os.environ.get("EMPYREAN_PRINT_DIGESTS"):
            print(f"DIGEST {name} {got:#018x} kept={kept} cap_warnings={cap}")
        assert got == PINNED[name], f"{name}: the fit differs from core's"


def test_a_control_that_does_not_apply_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="sigma_scope"):
        WeightingLayer(
            kind=WeightingLayerKind.NIGHTLY_DEWEIGHTING, sigma_scope=SigmaScope.STATED_ONLY
        )
    with pytest.raises(ValueError, match="nightly_scheme"):
        _rule_with_scheme()
    with pytest.raises(ValueError, match="degrees of freedom"):
        NoiseModel(nu=4.0)


def _rule_with_scheme() -> WeightingLayer:
    return WeightingLayer(
        kind=WeightingLayerKind.OBSERVATORY_RULE,
        obs_code="C40",
        nightly_scheme=NightlyScheme.FULL_BATCH,
    )


def test_a_fit_states_the_weighting_and_rejection_it_used(tmp_path: Path) -> None:
    plain, _radar = read_ades(_outlier_arc(tmp_path, MOVES, "outlier_arc.psv"))

    def used(config: ODConfig):
        results = determine(plain, config=config)
        fit = results[next(iter(results))]
        names = (
            "weighting_table",
            "sigma_policy",
            "nightly_scheme",
            "nightly_scope",
            "nightly_gap_days",
            "rejection",
        )
        row = types.SimpleNamespace(**{n: results.summary.column(n).to_pylist()[0] for n in names})
        return fit, row

    fit, row = used(ODConfig())
    assert fit.weighting_used.table == "empyrean"
    assert fit.weighting_used.sigma_policy == SigmaPolicy.FLOOR
    assert fit.weighting_used.nightly is not None
    assert fit.weighting_used.nightly.scheme == NightlyScheme.VFCC2017
    assert fit.weighting_used.nightly.scope == NightlyScope.CCD_ROWS
    assert fit.weighting_used.nightly.max_gap_days == 0.5
    assert (row.weighting_table, row.sigma_policy, row.rejection) == (
        "empyrean",
        "floor",
        "adaptive",
    )
    assert (row.nightly_scheme, row.nightly_scope, row.nightly_gap_days) == (
        "vfcc2017",
        "ccd_rows",
        0.5,
    )

    fit, row = used(CASES["nightly_off"])
    assert fit.weighting_used.nightly is None
    assert row.nightly_scheme is None and row.nightly_gap_days is None

    fit, row = used(CASES["nightly_full_batch"])
    assert fit.weighting_used.nightly.scheme == NightlyScheme.FULL_BATCH
    assert row.nightly_scheme == "full_batch"

    fit, row = used(CASES["rejection_blunder"])
    assert fit.rejection_kind == RejectionKind.BLUNDER and row.rejection == "blunder"

    fit, row = used(CASES["rejection_off"])
    assert fit.rejection_enabled is False and row.rejection == "off"
