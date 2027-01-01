//! Every weighting and rejection control through the Rust wrapper.
//!
//! The arc is the weights arc with three rows moved off the orbit (data rows
//! 12, 18 and 25 by 36, 7.2 and 2.9 arcsec of RA, that is 36, 7.2 and 2.9
//! sigma of the arc's 1 arcsec noise), so that a gross error, a blunder and a
//! statistical outlier are each in it. Each case states one
//! control; its fit is reduced to [`Facts`] (the rows' sigmas and scales, the
//! rows kept, the residual RMS and reduced chi-square, the delivered orbit and
//! its variances, the rejection stated and whether it ran, the cap warning) and
//! compared with the recorded ones, taken where the C ABI test `controls_parity`
//! proves the fit equal to core's, computed live there. The Python and CLI tests
//! hold the same numbers, so the four channels agree.

use std::path::PathBuf;

use empyrean::{
    Context, CovarianceInformation, DeliveredRejectionKind, NightlyScheme, NightlyScope,
    NoiseModel, ODConfig, ODWarningKind, RejectionConfig, RejectionKind, RejectionSchedule,
    SigmaPolicy, SigmaScope, WeightingConfig, WeightingLayer, WeightingPreset,
};

/// How far a value may sit from the recorded one, relative: another processor
/// or math library rounds the last digits differently, and a fit carries that
/// into its answer. An Intel build differs from the recorded Apple one by up to
/// 1.9e-11.
const BAND: f64 = 1e-9;

/// The same for the two variances, which differ by up to 3.6e-8: the arc spans
/// five days and has one row at 10 mas among rows near 1 arcsec, so inverting
/// its information matrix enlarges the rounding.
const VARIANCE_BAND: f64 = 5e-7;

/// What a case's fit is, in numbers.
#[derive(Clone, Copy, Debug)]
struct Facts {
    /// The rows kept, bit `i` for row `i`.
    kept: u64,
    /// The rejection stated: 0 adaptive, 1 cmc2003, 2 blunder.
    kind: u8,
    /// Whether rejection ran.
    enabled: bool,
    /// Warnings that the cap on rows removed was reached.
    cap: usize,
    /// Sums over the rows, row `k` counted `k` times, of the sigma used in RA
    /// and in Dec and of the scale; the residual RMS in RA and in Dec; the
    /// reduced chi-square; x and vy of the delivered orbit; their variances.
    values: [f64; 10],
}

impl Facts {
    /// The first quantity that is not the recorded one.
    fn differs_from(&self, want: &Self) -> Option<String> {
        if (self.kept, self.kind, self.enabled, self.cap)
            != (want.kept, want.kind, want.enabled, want.cap)
        {
            return Some(format!("{self:?}, recorded {want:?}"));
        }
        (self.values.iter().zip(&want.values).enumerate())
            .find(|(i, (g, w))| {
                let band = if *i < 8 { BAND } else { VARIANCE_BAND };
                let near = (*g - *w).abs() <= band * w.abs();
                !near
            })
            .map(|(i, (g, w))| format!("value {i} is {g}, recorded {w}"))
    }
}

/// Each control's fit, in the order of [`cases`]: the one the C ABI test proves
/// equal to core's.
const PINNED: [(&str, Facts); 19] = [
    (
        "default",
        Facts {
            kept: 0x3ffffbefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "nightly_off",
        Facts {
            kept: 0x3ffffbcfff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "nightly_full_batch",
        Facts {
            kept: 0x3fffffefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "nightly_gap",
        Facts {
            kept: 0x3ffffbcfff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "sigma_scope_every_row",
        Facts {
            kept: 0x3ffffbefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "sigma_scope_stated_only",
        Facts {
            kept: 0x3ffffbefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rule_without_sigma",
        Facts {
            kept: 0x3ffffbefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "sigma_policy_replace",
        Facts {
            kept: 0x3ffffbefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "sigma_policy_default_only",
        Facts {
            kept: 0xefffbefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "student_t_blunder_expected",
        Facts {
            kept: 0x3fffffefff,
            kind: 2,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rejection_cmc2003",
        Facts {
            kept: 0x3fffffefff,
            kind: 1,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rejection_blunder",
        Facts {
            kept: 0x3fffffefff,
            kind: 2,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rejection_adaptive_worst_first",
        Facts {
            kept: 0x3ffffbcffd,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rejection_adaptive_simultaneous",
        Facts {
            kept: 0x3ffffbcffd,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rejection_swamped_engine",
        Facts {
            kept: 0xf000400fd,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rejection_swamped_worst_first",
        Facts {
            kept: 0x3ffe000ffd,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
    (
        "rejection_cap_one_row",
        Facts {
            kept: 0x3fffffefff,
            kind: 0,
            enabled: true,
            cap: 1,
            values: [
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
        },
    ),
    (
        "rejection_off",
        Facts {
            kept: 0x3fffffffff,
            kind: 0,
            enabled: false,
            cap: 0,
            values: [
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
        },
    ),
    (
        "convergence_statistical",
        Facts {
            kept: 0x3ffffbefff,
            kind: 0,
            enabled: true,
            cap: 0,
            values: [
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
        },
    ),
];

fn try_context() -> Option<Context> {
    let candidates = [
        std::env::var("EMPYREAN_DATA_DIR").ok().map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".empyrean/data")),
    ];
    for dir in candidates.into_iter().flatten() {
        if let Ok(ctx) = Context::from_data_dir(Some(&dir)) {
            return Some(ctx);
        }
    }
    None
}

/// The weights arc with three rows moved off the orbit; with `swamped`, also
/// ten consecutive rows of one night (data rows 14 to 24 but 18) by 2.2 arcsec
/// of RA, a block the worst-first removal cannot clear one row at a time.
fn outlier_arc(swamped: bool) -> String {
    let mut moves: Vec<(usize, f64)> = vec![(12, 0.01), (18, 0.002), (25, 0.0008)];
    if swamped {
        moves.extend((14..=24).filter(|r| *r != 18).map(|r| (r, 0.003)));
    }
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures/weights_arc.psv");
    let text = std::fs::read_to_string(path).expect("read the weights arc");
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            let Some(row) = i.checked_sub(2) else {
                return line.to_string();
            };
            let mut cols: Vec<String> = line.split('|').map(str::to_string).collect();
            if let Some((_, d)) = moves.iter().find(|(r, _)| *r == row) {
                let ra: f64 = cols[9].parse().expect("an RA in degrees");
                cols[9] = format!("{:.5}", ra + d);
            }
            // Four rows state a sigma of 3 arcsec (rmsRA, rmsDec), above what
            // the preset gives them, so that the sigma policy has a stated
            // value to keep, floor or replace.
            if (3..=6).contains(&row) {
                cols[11] = "3.0".to_string();
                cols[12] = "3.0".to_string();
            }
            cols.join("|")
        })
        .collect::<Vec<_>>()
        .join("\n")
        + "\n"
}

/// FNV-1a over the values the channels compare, as the C test folds them.
fn rule(code: &str, sigma: Option<f64>, scope: SigmaScope, scale: f64) -> WeightingLayer {
    WeightingLayer::ObservatoryRule {
        obs_code: code.to_string(),
        sigma: sigma.map(|s| [s, s]),
        sigma_scope: scope,
        start_epoch: None,
        end_epoch: None,
        scale,
        noise_model: None,
    }
}

fn nightly(gap: f64, scope: NightlyScope, scheme: NightlyScheme) -> WeightingLayer {
    WeightingLayer::NightlyDeweighting {
        max_gap_days: gap,
        scope,
        scheme,
    }
}

fn adaptive() -> RejectionConfig {
    RejectionConfig {
        enabled: Some(true),
        chi2_base: 2.5,
        lambda: 20.0,
        max_threshold: 3.0,
        ..RejectionConfig::default()
    }
}

fn with_rejection(rejection: RejectionConfig) -> ODConfig {
    ODConfig {
        rejection,
        ..ODConfig::default()
    }
}

fn with_layers(layers: Vec<WeightingLayer>) -> ODConfig {
    let mut cfg = ODConfig::default();
    cfg.weighting.additional_layers = layers;
    cfg
}

/// One control per case, named as the C test names it.
fn cases() -> Vec<(&'static str, ODConfig)> {
    let mut v: Vec<(&'static str, ODConfig)> = vec![("default", ODConfig::default())];
    v.push((
        "nightly_off",
        ODConfig {
            weighting: WeightingConfig {
                preset_nightly: false,
                ..WeightingConfig::default()
            },
            ..ODConfig::default()
        },
    ));
    v.push((
        "nightly_full_batch",
        with_layers(vec![nightly(
            0.5,
            NightlyScope::CcdRows,
            NightlyScheme::FullBatch,
        )]),
    ));
    v.push((
        "nightly_gap",
        with_layers(vec![nightly(
            0.0005,
            NightlyScope::EveryRow,
            NightlyScheme::VFCC2017,
        )]),
    ));
    v.push((
        "sigma_scope_every_row",
        with_layers(vec![rule("274", Some(0.5), SigmaScope::EveryRow, 1.0)]),
    ));
    v.push((
        "sigma_scope_stated_only",
        with_layers(vec![rule("274", Some(0.5), SigmaScope::StatedOnly, 1.0)]),
    ));
    v.push((
        "rule_without_sigma",
        with_layers(vec![rule("274", None, SigmaScope::EveryRow, 2.0)]),
    ));
    for (name, policy) in [
        ("sigma_policy_replace", SigmaPolicy::Replace),
        ("sigma_policy_default_only", SigmaPolicy::DefaultOnly),
    ] {
        let c = ODConfig {
            weighting: WeightingConfig {
                preset: WeightingPreset::VFCC2017,
                sigma_policy: Some(policy),
                ..WeightingConfig::default()
            },
            ..ODConfig::default()
        };
        v.push((name, c));
    }
    v.push((
        "student_t_blunder_expected",
        ODConfig {
            weighting: WeightingConfig {
                noise_model: NoiseModel::StudentT { nu: 4.0 },
                covariance_information: CovarianceInformation::Expected,
                ..WeightingConfig::default()
            },
            rejection: RejectionConfig {
                enabled: Some(true),
                kind: RejectionKind::Blunder,
                ..RejectionConfig::default()
            },
            ..ODConfig::default()
        },
    ));
    v.push((
        "rejection_cmc2003",
        with_rejection(RejectionConfig {
            enabled: Some(true),
            kind: RejectionKind::CMC2003,
            chi2_rej: 200.0,
            chi2_rec: 100.0,
            ..RejectionConfig::default()
        }),
    ));
    v.push((
        "rejection_blunder",
        with_rejection(RejectionConfig {
            enabled: Some(true),
            kind: RejectionKind::Blunder,
            ..RejectionConfig::default()
        }),
    ));
    v.push((
        "rejection_adaptive_worst_first",
        with_rejection(RejectionConfig {
            schedule: Some(RejectionSchedule::WorstFirst),
            ..adaptive()
        }),
    ));
    v.push((
        "rejection_adaptive_simultaneous",
        with_rejection(RejectionConfig {
            schedule: Some(RejectionSchedule::Simultaneous),
            ..adaptive()
        }),
    ));
    v.push((
        "rejection_cap_one_row",
        with_rejection(RejectionConfig {
            max_rejected_rows: Some(1),
            ..adaptive()
        }),
    ));
    v.push((
        "rejection_off",
        with_rejection(RejectionConfig {
            enabled: Some(false),
            ..RejectionConfig::default()
        }),
    ));
    v.push((
        "convergence_statistical",
        ODConfig {
            convergence_tol: 1e-5,
            ..ODConfig::default()
        },
    ));
    v
}

/// The cases that run on the swamped arc, by name.
fn swamped_cases() -> Vec<(&'static str, ODConfig)> {
    vec![
        ("rejection_swamped_engine", with_rejection(adaptive())),
        (
            "rejection_swamped_worst_first",
            with_rejection(RejectionConfig {
                schedule: Some(RejectionSchedule::WorstFirst),
                ..adaptive()
            }),
        ),
    ]
}

/// The facts of a case's fit.
fn facts(ctx: &Context, text: &str, cfg: &ODConfig) -> Facts {
    let obs = ctx.read_ades(text).expect("read the arc");
    let results = ctx.determine(&obs, None, cfg).expect("determine call");
    let fit = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect("the arc fits");
    let kind = match fit.rejection_kind {
        DeliveredRejectionKind::Known(RejectionKind::Adaptive) => 0u8,
        DeliveredRejectionKind::Known(RejectionKind::CMC2003) => 1,
        DeliveredRejectionKind::Known(RejectionKind::Blunder) => 2,
        other => panic!("kind {other:?}"),
    };
    let cap = fit
        .od_warnings
        .iter()
        .filter(|w| matches!(w.kind, ODWarningKind::RejectionCapReached { .. }))
        .count();
    let weighted = |f: &dyn Fn(&empyrean::ObservationResidual) -> f64| -> f64 {
        (fit.residuals.iter().zip(1..))
            .map(|(r, k)| f64::from(k) * f(r))
            .sum()
    };
    Facts {
        kept: (fit.residuals.iter().enumerate())
            .filter(|(_, r)| r.selected)
            .fold(0, |m, (i, _)| m | (1 << i)),
        kind,
        enabled: fit.rejection_enabled,
        cap,
        values: [
            weighted(&|r| r.sigma_ra_used_arcsec),
            weighted(&|r| r.sigma_dec_used_arcsec),
            weighted(&|r| r.sigma_scale_applied),
            fit.summary.rms_ra_arcsec,
            fit.summary.rms_dec_arcsec,
            fit.summary.reduced_chi2,
            fit.cartesian[0],
            fit.cartesian[4],
            fit.covariance[0][0],
            fit.covariance[4][4],
        ],
    }
}

/// A fit states the weighting and the rejection it used, read off the fit.
#[test]
fn a_fit_states_the_weighting_and_rejection_it_used() {
    let ctx = try_context().expect("cannot run: no ephemeris data directory");
    let obs = ctx.read_ades(&outlier_arc(false)).expect("read the arc");
    let fit_of = |cfg: &ODConfig| {
        let results = ctx.determine(&obs, None, cfg).expect("determine call");
        results
            .iter()
            .next()
            .expect("one object")
            .outcome
            .clone()
            .expect("the arc fits")
    };
    let fit = fit_of(&ODConfig::default());
    assert_eq!(fit.weighting_used.table.name(), "empyrean");
    assert_eq!(fit.weighting_used.sigma_policy, SigmaPolicy::Floor);
    let nightly = fit
        .weighting_used
        .nightly
        .expect("the preset's nightly layer");
    assert_eq!(nightly.scheme, NightlyScheme::VFCC2017);
    assert_eq!(nightly.scope, NightlyScope::CcdRows);
    assert_eq!(nightly.max_gap_days, 0.5);
    assert_eq!(fit.rejection_name(), "adaptive");

    let mut cfg = ODConfig::default();
    cfg.weighting.preset_nightly = false;
    cfg.rejection.enabled = Some(false);
    let fit = fit_of(&cfg);
    assert!(fit.weighting_used.nightly.is_none());
    assert_eq!(fit.rejection_name(), "off");
}

/// Every control's fit is the one the C ABI proves equal core's.
#[test]
fn every_control_reaches_the_fit_as_core_has_it() {
    let ctx = try_context().expect("cannot run: no ephemeris data directory");
    let plain = outlier_arc(false);
    let swamped = outlier_arc(true);
    let mut all: Vec<(&str, ODConfig, bool)> =
        cases().into_iter().map(|(n, c)| (n, c, false)).collect();
    all.extend(swamped_cases().into_iter().map(|(n, c)| (n, c, true)));
    assert_eq!(all.len(), PINNED.len());
    // The swamped cases follow the plain ones in `PINNED`, but the cap and the
    // off case are plain: order the pins by name.
    for (name, cfg, is_swamped) in &all {
        let pinned = PINNED
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{name} has no pin"))
            .1;
        let text = if *is_swamped { &swamped } else { &plain };
        let got = facts(&ctx, text, cfg);
        if let Some(what) = got.differs_from(&pinned) {
            panic!("{name}: the fit differs from core's: {what}");
        }
    }
}
