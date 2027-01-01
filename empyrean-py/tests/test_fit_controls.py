"""Every weighting and rejection control through Python.

The arc is the weights arc with three rows moved off the orbit (data rows 12,
18 and 25 by 36, 7.2 and 2.9 arcsec of RA), so that a gross error, a blunder
and a statistical outlier are each in it. Each case states one control; its
fit is reduced to a few numbers (the rows' sigmas and scales, the rows kept, the
residual RMS and reduced chi-square, the delivered orbit and its variances, the
rejection stated and whether it ran, the cap warning) and compared with the
recorded ones, taken where the C ABI test ``controls_parity`` proves the fit
equal to core's, computed live there. The Rust wrapper and the CLI hold the same
numbers.
"""

from __future__ import annotations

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

# Each control's fit, in the order of CASES, as `_facts` reads it: the rows kept (bit i
# for row i), the rejection stated and whether it ran, the cap warnings, and the numbers.
PINNED = {
    "default": (
        0x3FFFFBEFFF,
        0,
        True,
        0,
        [
            1200.8143524511886,
            1200.8143524278232,
            1108.58557807981,
            1.2973715955521015,
            1.022033062678224,
            0.4781569840254305,
            1.7750309914197924,
            0.006724208877726585,
            2.4580732333981986e-07,
            2.9516953710272623e-09,
        ],
    ),
    "nightly_off": (
        0x3FFFFBCFFF,
        0,
        True,
        0,
        [
            823.340000031656,
            823.340000007174,
            741.0,
            1.1808068418450512,
            1.03827772146774,
            0.9057226433156104,
            1.7751572959754467,
            0.006715868183400874,
            1.9784417629328835e-07,
            1.5241072194299963e-09,
        ],
    ),
    "nightly_full_batch": (
        0x3FFFFFEFFF,
        0,
        True,
        0,
        [
            2227.8142937033913,
            2227.8142936810855,
            2081.6967449921967,
            1.6559533702517502,
            1.0117026937473172,
            0.2243462914767457,
            1.77498659614127,
            0.006666470213403809,
            7.054792703367705e-07,
            9.718707137401433e-09,
        ],
    ),
    "nightly_gap": (
        0x3FFFFBCFFF,
        0,
        True,
        0,
        [
            823.340000031656,
            823.340000007174,
            741.0,
            1.1808068418450512,
            1.03827772146774,
            0.9057226433156104,
            1.7751572959754467,
            0.006715868183400874,
            1.9784417629328835e-07,
            1.5241072194299963e-09,
        ],
    ),
    "sigma_scope_every_row": (
        0x3FFFFBEFFF,
        0,
        True,
        0,
        [
            1181.474352425255,
            1181.4743524220535,
            1108.58557807981,
            1.2842194781182021,
            0.9582309432376575,
            0.4852632565872165,
            1.7745281110807027,
            0.00676129770780386,
            3.7312811395291994e-07,
            3.1294499918759703e-09,
        ],
    ),
    "sigma_scope_stated_only": (
        0x3FFFFBEFFF,
        0,
        True,
        0,
        [
            1217.4743524248763,
            1217.4743524219696,
            1108.58557807981,
            1.2870861217803997,
            0.9698213024658243,
            0.4457636987886095,
            1.7749300725476815,
            0.006747796895130533,
            4.7578878245436227e-07,
            3.2218549061608196e-09,
        ],
    ),
    "rule_without_sigma": (
        0x3FFFFBEFFF,
        0,
        True,
        0,
        [
            1184.8985349520653,
            1184.8985349199918,
            1088.0830527628684,
            1.2973696348180814,
            1.0220852680485006,
            0.4938950569025829,
            1.775031098846873,
            0.006724240597481515,
            2.4575623521849765e-07,
            2.9515913412519175e-09,
        ],
    ),
    "sigma_policy_replace": (
        0x3FFFFBEFFF,
        0,
        True,
        0,
        [
            1197.5855780833615,
            1197.585578080683,
            1108.58557807981,
            1.2899203182218943,
            0.9687628979786683,
            0.45725927017672163,
            1.7745242760943776,
            0.006779832404429997,
            1.3813662353799098e-06,
            2.7966472704423583e-09,
        ],
    ),
    "sigma_policy_default_only": (
        0xEFFFBEFFF,
        0,
        True,
        0,
        [
            1034.1643524566093,
            1032.1043524291395,
            1108.58557807981,
            1.3309762984171982,
            0.9568851405336645,
            0.4475059937424903,
            1.775304757463729,
            0.006730558967686664,
            4.119641135974597e-08,
            2.8285681753417845e-09,
        ],
    ),
    "student_t_blunder_expected": (
        0x3FFFFFEFFF,
        2,
        True,
        0,
        [
            1200.8143524511859,
            1200.8143524278223,
            1108.58557807981,
            1.6681216786845021,
            1.019087346707305,
            0.6693547374528006,
            1.7749670719398836,
            0.006741912531708966,
            1.6376455898463212e-07,
            1.9418122982501625e-09,
        ],
    ),
    "rejection_cmc2003": (
        0x3FFFFFEFFF,
        1,
        True,
        0,
        [
            1200.8143524511966,
            1200.8143524278248,
            1108.58557807981,
            1.6532222710871591,
            1.002669006077513,
            0.6580900266815375,
            1.7750660006763148,
            0.0067042299536304506,
            2.457173532509886e-07,
            2.913984181469106e-09,
        ],
    ),
    "rejection_blunder": (
        0x3FFFFFEFFF,
        2,
        True,
        0,
        [
            1200.8143524511966,
            1200.8143524278248,
            1108.58557807981,
            1.6532222710871591,
            1.002669006077513,
            0.6580900266815375,
            1.7750660006763148,
            0.0067042299536304506,
            2.457173532509886e-07,
            2.913984181469106e-09,
        ],
    ),
    "rejection_adaptive_worst_first": (
        0x3FFFFBCFFD,
        0,
        True,
        0,
        [
            1200.814352451189,
            1200.8143524278232,
            1108.58557807981,
            1.1148083783129201,
            0.7775178721151746,
            0.3798923843814728,
            1.775032763517004,
            0.0067336077199739745,
            2.4757662417277284e-07,
            3.1074452777394334e-09,
        ],
    ),
    "rejection_adaptive_simultaneous": (
        0x3FFFFBCFFD,
        0,
        True,
        0,
        [
            1200.814352451189,
            1200.8143524278232,
            1108.58557807981,
            1.1148083782157032,
            0.7775178720366664,
            0.3798923843819105,
            1.7750327635173762,
            0.006733607719266474,
            2.475766246566771e-07,
            3.1074452872123202e-09,
        ],
    ),
    "rejection_swamped_engine": (
        0xF000400FD,
        0,
        True,
        0,
        [
            1200.8143524513673,
            1200.814352427876,
            1108.58557807981,
            0.8102430137600595,
            1.0321301350175642,
            0.28642280196822484,
            1.7768499088995353,
            0.00614153381478454,
            1.024734091719436e-06,
            3.711713138129747e-08,
        ],
    ),
    "rejection_swamped_worst_first": (
        0x3FFE000FFD,
        0,
        True,
        0,
        [
            1200.8143524511972,
            1200.8143524278257,
            1108.58557807981,
            1.017755232672206,
            0.803666035529244,
            0.38494741610126804,
            1.7750391876367317,
            0.006709024315812269,
            2.683282857643832e-07,
            4.461274121929648e-09,
        ],
    ),
    "rejection_cap_one_row": (
        0x3FFFFFEFFF,
        0,
        True,
        1,
        [
            1200.8143524511966,
            1200.8143524278248,
            1108.58557807981,
            1.6532222710871591,
            1.002669006077513,
            0.6580900266815375,
            1.7750660006763148,
            0.0067042299536304506,
            2.457173532509886e-07,
            2.913984181469106e-09,
        ],
    ),
    "rejection_off": (
        0x3FFFFFFFFF,
        0,
        False,
        0,
        [
            1200.8143524512373,
            1200.8143524278316,
            1108.58557807981,
            5.7671927857111385,
            0.9998981272346855,
            6.153713782851565,
            1.7752457631224527,
            0.006604177920778584,
            2.4571688326563607e-07,
            2.8816094214747694e-09,
        ],
    ),
    "convergence_statistical": (
        0x3FFFFBEFFF,
        0,
        True,
        0,
        [
            1200.8143524511886,
            1200.8143524278232,
            1108.58557807981,
            1.2973539625790493,
            1.0220623080132696,
            0.47815699869365774,
            1.7750314792014175,
            0.006724203908096007,
            2.458078833723511e-07,
            2.9516990285029827e-09,
        ],
    ),
}

# How far a value may sit from the recorded one, relative: another processor or math
# library rounds the last digits differently, and a fit carries that into its answer.
# An Intel build differs from the recorded Apple one by up to 1.9e-11.
BAND = 1e-9

# The same for the two variances, which differ by up to 3.6e-8: the arc spans five days
# and has one row at 10 mas among rows near 1 arcsec, so inverting its information
# matrix enlarges the rounding.
VARIANCE_BAND = 5e-7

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


def _facts(optical, config: ODConfig) -> tuple[int, int, bool, int, list[float]]:
    """What a case's fit is, in numbers.

    The sums over the rows count row k k times: the sigma used in RA and in Dec and
    the scale. Then the residual RMS in RA and in Dec, the reduced chi-square, x and
    vy of the delivered orbit, and their variances.
    """
    results = determine(optical, config=config)
    fit = results[next(iter(results))]
    obs = fit.observations

    def weighted(name: str) -> float:
        return sum(k * v for k, v in enumerate(getattr(obs, name).to_pylist(), start=1))

    kept = sum(1 << i for i, used in enumerate(obs.selected.to_pylist()) if used)
    c = fit.orbit.coordinates
    values = [
        weighted("sigma_ra_used_arcsec"),
        weighted("sigma_dec_used_arcsec"),
        weighted("sigma_scale_applied"),
        fit.summary.rms_ra_arcsec,
        fit.summary.rms_dec_arcsec,
        fit.summary.reduced_chi2,
        c.x[0].as_py(),
        c.vy[0].as_py(),
        float(fit.covariance[0][0]),
        float(fit.covariance[4][4]),
    ]
    cap = sum(1 for w in fit.od_warnings if w.kind == "rejection_cap_reached")
    return kept, KIND_CODE[fit.rejection_kind], bool(fit.rejection_enabled), cap, values


def test_every_control_reaches_the_fit_as_core_has_it(tmp_path: Path) -> None:
    plain, _radar = read_ades(_outlier_arc(tmp_path, MOVES, "outlier_arc.psv"))
    swamped, _radar = read_ades(_outlier_arc(tmp_path, SWAMPED_MOVES, "swamped_arc.psv"))
    assert set(CASES) == set(PINNED)
    for name, config in CASES.items():
        *stated, values = _facts(swamped if name in SWAMPED_CASES else plain, config)
        *want_stated, want = PINNED[name]
        assert stated == want_stated, f"{name}: the fit differs from core's"
        assert values[:8] == pytest.approx(want[:8], rel=BAND, abs=0.0), f"{name}: the fit"
        assert values[8:] == pytest.approx(want[8:], rel=VARIANCE_BAND, abs=0.0), (
            f"{name}: the variances"
        )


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
