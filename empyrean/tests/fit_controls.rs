//! Every weighting and rejection control through the Rust wrapper.
//!
//! The arc is the weights arc with three rows moved off the orbit (data rows
//! 12, 18 and 25 by 36, 7.2 and 2.9 arcsec of RA, that is 36, 7.2 and 2.9
//! sigma of the arc's 1 arcsec noise), so that a gross error, a blunder and a
//! statistical outlier are each in it. Each case states one
//! control; its fit is digested (every row's sigma, scale and kept flag, the
//! fit's residual RMS and reduced chi-square, the delivered orbit and the
//! diagonal of its covariance, the rejection gate stated and
//! whether it ran, the cap warning) and compared with the digest the C ABI
//! test `controls_parity` proves equal core's, computed live there. The same
//! digests are pinned in the Python and CLI tests, so the four channels agree.
//!
//! `EMPYREAN_PRINT_DIGESTS=1` prints each case's digest.

use std::path::PathBuf;

use empyrean::{
    Context, CovarianceInformation, DeliveredRejectionKind, NightlyScheme, NightlyScope,
    NoiseModel, ODConfig, ODWarningKind, RejectionConfig, RejectionKind, RejectionSchedule,
    SigmaPolicy, SigmaScope, WeightingConfig, WeightingLayer, WeightingPreset,
};

/// The digest of each control's fit, in the order of [`cases`]. Proven equal
/// to core's by the C ABI test.
const PINNED: [(&str, u64); 19] = [
    ("default", 0x8e4706effa85514d),
    ("nightly_off", 0x6bd5f6052aaa0fa7),
    ("nightly_full_batch", 0x12a9e4058648cb14),
    ("nightly_gap", 0x6bd5f6052aaa0fa7),
    ("sigma_scope_every_row", 0x5d11426b34f00816),
    ("sigma_scope_stated_only", 0xfdfc92492bcd6897),
    ("rule_without_sigma", 0x1091329221e266a8),
    ("sigma_policy_replace", 0x9e9d6df26300db7b),
    ("sigma_policy_default_only", 0xf3743e6d7adbf735),
    ("student_t_blunder_expected", 0x1a0c22b9b74813aa),
    ("rejection_cmc2003", 0xa6c78a8838ae7082),
    ("rejection_blunder", 0xd0ccba65269ae1e1),
    ("rejection_adaptive_worst_first", 0xd656f7fd7363347f),
    ("rejection_adaptive_simultaneous", 0x680d776357b86aec),
    ("rejection_swamped_engine", 0x787b236cf1c97dc6),
    ("rejection_swamped_worst_first", 0x95ea52922c4cd977),
    ("rejection_cap_one_row", 0xff2145d3967f6c82),
    ("rejection_off", 0x9cfde816de402fa2),
    ("convergence_statistical", 0xac3e0b9aa5bd2df4),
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
fn fnv(values: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in values {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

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

/// The digest of a case's fit, with its kept-row count and cap warnings.
fn digest(ctx: &Context, text: &str, cfg: &ODConfig) -> (u64, usize, usize) {
    let obs = ctx.read_ades(text).expect("read the arc");
    let results = ctx.determine(&obs, None, cfg).expect("determine call");
    let fit = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect("the arc fits");
    let mut v: Vec<u64> = Vec::new();
    for r in &fit.residuals {
        v.push(r.sigma_ra_used_arcsec.to_bits());
        v.push(r.sigma_dec_used_arcsec.to_bits());
        v.push(r.sigma_scale_applied.to_bits());
        v.push(u64::from(r.selected));
    }
    v.push(fit.summary.rms_ra_arcsec.to_bits());
    v.push(fit.summary.rms_dec_arcsec.to_bits());
    v.push(fit.summary.reduced_chi2.to_bits());
    v.push(fit.summary.num_selected as u64);
    // The delivered orbit and the diagonal of its covariance: the information
    // matrix a non-Gaussian fit inverts moves the covariance and not the rows.
    for x in fit.cartesian {
        v.push(x.to_bits());
    }
    for i in 0..6 {
        v.push(fit.covariance[i][i].to_bits());
    }
    let kind = match fit.rejection_kind {
        DeliveredRejectionKind::Known(RejectionKind::Adaptive) => 0u64,
        DeliveredRejectionKind::Known(RejectionKind::CMC2003) => 1,
        DeliveredRejectionKind::Known(RejectionKind::Blunder) => 2,
        other => panic!("kind {other:?}"),
    };
    v.push(kind);
    v.push(u64::from(fit.rejection_enabled));
    let cap = fit
        .od_warnings
        .iter()
        .filter(|w| matches!(w.kind, ODWarningKind::RejectionCapReached { .. }))
        .count();
    v.push(cap as u64);
    (fnv(&v), fit.summary.num_selected, cap)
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
    let print = std::env::var("EMPYREAN_PRINT_DIGESTS").is_ok();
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
        let (got, kept, cap) = digest(&ctx, text, cfg);
        if print {
            eprintln!("DIGEST {name} {got:#018x} kept={kept} cap_warnings={cap}");
        }
        assert_eq!(got, pinned, "{name}: the fit differs from core's");
    }
}
