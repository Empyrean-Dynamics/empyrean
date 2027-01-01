//! Every weighting and rejection control of `empyrean determine`.
//!
//! The arc is the weights arc with three rows moved off the orbit (data rows
//! 12, 18 and 25 by 36, 7.2 and 2.9 arcsec of RA). Each case states one
//! control as options; its fit is read back from the written `residuals.csv`,
//! `fit_summary.csv` and `fitted_orbits.csv`, reduced to [`Facts`], and compared
//! with the recorded ones, taken where the C ABI test `controls_parity` proves
//! the fit equal to core's, computed live there. The Rust wrapper and Python
//! hold the same numbers.
//!
//! The station rules (a sigma, a scope and a scale for one station) are a
//! table, not a flag: each case that states one writes it as a row of a
//! `--station-rules` file (`@name` in an option stands for that file), and
//! the fit it gives is the one of the same rule given through the Rust
//! wrapper.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `(case, options)`: one control per case, named as the C ABI test names it.
const CASES: [(&str, &[&str]); 19] = [
    ("default", &[]),
    ("nightly_off", &["--no-nightly"]),
    ("nightly_full_batch", &["--nightly-scheme", "full-batch"]),
    (
        "nightly_gap",
        &[
            "--nightly-gap-days",
            "0.0005",
            "--nightly-scope",
            "every-row",
        ],
    ),
    ("sigma_scope_every_row", &["--station-rules", "@every_row"]),
    (
        "sigma_scope_stated_only",
        &["--station-rules", "@stated_only"],
    ),
    ("rule_without_sigma", &["--station-rules", "@no_sigma"]),
    (
        "sigma_policy_replace",
        &["--weighting", "vfcc2017", "--sigma-policy", "replace"],
    ),
    (
        "sigma_policy_default_only",
        &["--weighting", "vfcc2017", "--sigma-policy", "default-only"],
    ),
    (
        "student_t_blunder_expected",
        &[
            "--error-law",
            "student-t",
            "--error-law-nu",
            "4",
            "--covariance-information",
            "expected",
            "--rejection",
            "blunder",
        ],
    ),
    (
        "rejection_cmc2003",
        &[
            "--rejection",
            "cmc2003",
            "--chi2-rej",
            "200",
            "--chi2-rec",
            "100",
        ],
    ),
    ("rejection_blunder", &["--rejection", "blunder"]),
    (
        "rejection_adaptive_worst_first",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--rejection-schedule",
            "worst-first",
        ],
    ),
    (
        "rejection_adaptive_simultaneous",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--rejection-schedule",
            "simultaneous",
        ],
    ),
    (
        "rejection_swamped_engine",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
        ],
    ),
    (
        "rejection_swamped_worst_first",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--rejection-schedule",
            "worst-first",
        ],
    ),
    (
        "rejection_cap_one_row",
        &[
            "--chi2-base",
            "2.5",
            "--rejection-lambda",
            "20",
            "--rejection-max-threshold",
            "3",
            "--max-rejected-rows",
            "1",
        ],
    ),
    ("rejection_off", &["--rejection", "off"]),
    ("convergence_statistical", &["--convergence-tol", "1e-5"]),
];

/// The rule files the cases name with `@`: the same rules the Rust wrapper's
/// test states as `WeightingLayer::ObservatoryRule` values.
const RULE_FILES: [(&str, &str); 6] = [
    (
        "every_row",
        "obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope\n274,0.5,0.5,every_row\n",
    ),
    (
        "stated_only",
        "obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope\n274,0.5,0.5,stated_only\n",
    ),
    ("no_sigma", "obs_code,scale\n274,2.0\n"),
    ("bad_column", "obs_code,sigma\n274,0.5\n"),
    ("half_sigma", "obs_code,sigma_ra_arcsec\n274,0.5\n"),
    (
        "bad_scope",
        "obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope\n274,0.5,0.5,all\n",
    ),
];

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

/// Each control's fit, in the order of [`CASES`]: the one the C ABI test proves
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

fn resolve_data_dir() -> Option<PathBuf> {
    let candidates = [
        std::env::var("EMPYREAN_DATA_DIR").ok().map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".empyrean/data")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|d| d.join("de440.bsp").exists())
}

fn run_cli(args: &[String]) -> Output {
    let bin = env!("CARGO_BIN_EXE_empyrean");
    let dylib_dir = Path::new(bin).parent().unwrap();
    Command::new(bin)
        .args(args)
        .env("DYLD_LIBRARY_PATH", dylib_dir)
        .env("LD_LIBRARY_PATH", dylib_dir)
        .output()
        .expect("spawn empyrean CLI")
}

fn outlier_arc(swamped: bool) -> String {
    let mut moves: Vec<(usize, f64)> = vec![(12, 0.01), (18, 0.002), (25, 0.0008)];
    if swamped {
        // Ten consecutive rows of one night by 10.8 arcsec of RA, a block the
        // worst-first removal cannot clear one row at a time.
        moves.extend((14..=24).filter(|r| *r != 18).map(|r| (r, 0.003)));
    }
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../empyrean-c/tests/fixtures/weights_arc.psv");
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

/// The rows of a CSV as `column name -> value` maps.
fn read_csv(path: &Path) -> Vec<std::collections::HashMap<String, String>> {
    let csv = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = csv.lines();
    let header: Vec<String> = lines
        .next()
        .expect("a header")
        .split(',')
        .map(str::to_string)
        .collect();
    lines
        .map(|l| {
            // The warnings column may hold quoted commas; the columns read
            // here come before it or are numeric, so split on a quote-aware
            // scan.
            let mut cells: Vec<String> = Vec::new();
            let mut cur = String::new();
            let mut quoted = false;
            for ch in l.chars() {
                match ch {
                    '"' => quoted = !quoted,
                    ',' if !quoted => cells.push(std::mem::take(&mut cur)),
                    c => cur.push(c),
                }
            }
            cells.push(cur);
            header.iter().cloned().zip(cells).collect()
        })
        .collect()
}

fn facts_of(dir: &Path) -> Facts {
    let rows = read_csv(&dir.join("residuals.csv"));
    let summary = read_csv(&dir.join("fit_summary.csv"));
    assert_eq!(summary.len(), 1, "one object");
    let s = &summary[0];
    let f = |r: &std::collections::HashMap<String, String>, k: &str| -> f64 {
        r[k].parse().unwrap_or_else(|_| panic!("{k}: {:?}", r[k]))
    };
    let weighted = |k: &str| -> f64 {
        rows.iter()
            .zip(1..)
            .map(|(r, i)| f64::from(i) * f(r, k))
            .sum()
    };
    let kept = (rows.iter().enumerate())
        .filter(|(_, r)| r["selected"] == "true")
        .fold(0u64, |m, (i, _)| m | (1 << i));
    assert_eq!(s["n_selected"], kept.count_ones().to_string());
    let orbits = read_csv(&dir.join("fitted_orbits.csv"));
    assert_eq!(orbits.len(), 1, "one orbit");
    let o = &orbits[0];
    let (kind, enabled) = match s["rejection"].as_str() {
        "adaptive" => (0, true),
        "cmc2003" => (1, true),
        "blunder" => (2, true),
        "off" => (0, false),
        other => panic!("rejection {other:?}"),
    };
    Facts {
        kept,
        kind,
        enabled,
        cap: s["warnings"]
            .matches("stopped at the cap on rows removed")
            .count(),
        values: [
            weighted("sigma_ra_used_arcsec"),
            weighted("sigma_dec_used_arcsec"),
            weighted("sigma_scale_applied"),
            f(s, "rms_ra_arcsec"),
            f(s, "rms_dec_arcsec"),
            f(s, "reduced_chi2"),
            f(o, "x"),
            f(o, "vy"),
            f(o, "covt_00"),
            f(o, "covt_44"),
        ],
    }
}

#[test]
fn every_control_reaches_the_fit_as_core_has_it() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    let root = std::env::temp_dir().join(format!("empyrean-fit-controls-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let psv = root.join("arc.psv");
    std::fs::write(&psv, outlier_arc(false)).unwrap();
    let swamped_psv = root.join("swamped_arc.psv");
    std::fs::write(&swamped_psv, outlier_arc(true)).unwrap();
    for ((name, options), pinned) in CASES.into_iter().zip(PINNED) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut args: Vec<String> = vec![
            "--data-dir".into(),
            data_dir.display().to_string(),
            "determine".into(),
            if name.starts_with("rejection_swamped") {
                swamped_psv.display().to_string()
            } else {
                psv.display().to_string()
            },
            "--out-dir".into(),
            dir.display().to_string(),
            "--format".into(),
            "csv".into(),
        ];
        for opt in options {
            match opt.strip_prefix('@') {
                Some(file) => {
                    let text = RULE_FILES.iter().find(|(n, _)| *n == file).unwrap().1;
                    let path = root.join(format!("{file}.csv"));
                    std::fs::write(&path, text).unwrap();
                    args.push(path.display().to_string());
                }
                None => args.push(opt.to_string()),
            }
        }
        let out = run_cli(&args);
        assert!(
            out.status.success(),
            "{name}: determine failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        // The printout states what the fit was weighted and rejected with.
        let stderr = String::from_utf8_lossy(&out.stderr);
        let rejection = match name {
            "rejection_off" => "rejection off",
            "rejection_blunder" | "student_t_blunder_expected" => "rejection blunder",
            "rejection_cmc2003" => "rejection cmc2003",
            _ => "rejection adaptive",
        };
        assert!(
            stderr.contains(rejection),
            "{name}: {rejection:?} not printed:\n{stderr}"
        );
        if name == "default" {
            assert!(
                stderr
                    .contains("weights empyrean (sigma policy floor), nightly layer vfcc2017 law"),
                "the weighting used is not printed:\n{stderr}"
            );
        }
        if name == "nightly_off" {
            assert!(stderr.contains("nightly layer none"), "{stderr}");
        }
        assert_eq!(name, pinned.0);
        if let Some(what) = facts_of(&dir).differs_from(&pinned.1) {
            panic!("{name}: the fit differs from core's: {what}");
        }
    }
}

/// An option that does not apply to the chosen method is refused by name,
/// before any fit is made.
#[test]
fn an_option_that_does_not_apply_is_refused_by_name() {
    let Some(data_dir) = resolve_data_dir() else {
        panic!("cannot run: no data dir with de440.bsp");
    };
    let root = std::env::temp_dir().join(format!("empyrean-fit-refusals-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let psv = root.join("arc.psv");
    std::fs::write(&psv, outlier_arc(false)).unwrap();
    let cases: [(&[&str], &str); 13] = [
        (
            &["--station-rules", "@bad_column"],
            "unknown column \"sigma\"",
        ),
        (&["--station-rules", "@half_sigma"], "sigma_dec_arcsec"),
        (&["--station-rules", "@bad_scope"], "column sigma_scope"),
        (
            &["--solve-for", "state-only", "--escalation-min-obs", "10"],
            "--escalation-min-obs",
        ),
        (&["--station-bias-min-obs", "3"], "--station-bias-min-obs"),
        (&["--photometry-huber-k", "1"], "--photometry-huber-k"),
        (&["--convergence-tol", "0"], "--convergence-tol"),
        (&["--rejection-lambda", "inf"], "rejection.lambda"),
        (
            &["--rejection", "cmc2003", "--chi2-base", "9"],
            "--chi2-base",
        ),
        (
            &["--rejection", "off", "--max-rejected-rows", "2"],
            "--max-rejected-rows",
        ),
        (&["--error-law-nu", "4"], "--error-law-nu"),
        (&["--no-nightly", "--nightly-gap-days", "1"], "--no-nightly"),
        (&["--default-sigma-arcsec", "2"], "--default-sigma-arcsec"),
    ];
    for (options, needle) in cases {
        let mut args: Vec<String> = vec![
            "--data-dir".into(),
            data_dir.display().to_string(),
            "determine".into(),
            psv.display().to_string(),
            "--out-dir".into(),
            root.display().to_string(),
            "--format".into(),
            "csv".into(),
        ];
        for opt in options {
            match opt.strip_prefix('@') {
                Some(file) => {
                    let text = RULE_FILES.iter().find(|(n, _)| *n == file).unwrap().1;
                    let path = root.join(format!("{file}.csv"));
                    std::fs::write(&path, text).unwrap();
                    args.push(path.display().to_string());
                }
                None => args.push(opt.to_string()),
            }
        }
        let out = run_cli(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{needle}: refused");
        assert!(stderr.contains(needle), "{needle} not named in:\n{stderr}");
    }
}
