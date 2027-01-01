//! The weighting, error-law, rejection and debiasing options of
//! `empyrean determine`.
//!
//! Every option is optional and names the engine's own default when left
//! out. An option that does not apply to the chosen method is refused by
//! name, never ignored: a threshold of the adaptive gate beside
//! `--rejection cmc2003`, a degrees-of-freedom value beside the Gaussian law,
//! a schedule with rejection off.

use std::path::PathBuf;

use anyhow::{Result, bail};
use empyrean::{
    CovarianceInformation, DebiasingConfig, DebiasingResolution, NightlyScheme, NightlyScope,
    NoiseModel, RejectionConfig, RejectionKind, RejectionSchedule, SigmaPolicy, SigmaScope,
    WeightingConfig, WeightingLayer, WeightingPreset,
};

/// The weighting preset.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightingArg {
    /// The engine's default: the VFCC2017 rules and nightly law with the
    /// stated-sigma rule for station 274 ahead of them.
    Empyrean,
    /// The VFCC2017 scheme as the paper states it.
    Vfcc2017,
    /// One sigma for every row (`--default-sigma-arcsec`, 1 arcsec by
    /// default), no station rules, no nightly law.
    Uniform,
}

/// How a rule's sigma combines with a reported one.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigmaPolicyArg {
    /// A reported sigma is kept; the rule's applies to a row that states none.
    DefaultOnly,
    /// The larger of the reported sigma and the rule's.
    Floor,
    /// The rule's sigma replaces a reported one.
    Replace,
}

/// The law a night is deweighted by.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum NightlySchemeArg {
    /// The paper's law: unchanged for four rows or fewer, then sigma times
    /// the square root of N over 4.
    Paper,
    /// The older full-batch law: sigma times the square root of N.
    FullBatch,
}

/// The rows a nightly layer batches and deweights.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum NightlyScopeArg {
    /// Every optical row.
    EveryRow,
    /// The CCD-class rows (mode CCD, TDI or CMO), as the paper states it.
    CcdRows,
}

/// The observation-error law.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorLawArg {
    /// The Gaussian law (default).
    Gaussian,
    /// A Student-t law; needs `--error-law-nu`.
    StudentT,
    /// A per-station-night latent-scale law; needs `--error-law-nu`. The
    /// engine refuses a fit configured with it.
    NightScale,
}

/// The information matrix a non-Gaussian fit inverts.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CovarianceInformationArg {
    /// The observed information (default).
    Observed,
    /// The expected (Fisher) information.
    Expected,
}

/// The outlier rejection.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectionArg {
    /// Information-loss-weighted adaptive rejection (default).
    Adaptive,
    /// The Carpino, Milani and Chesley (2003) chi-square gate with hysteresis.
    #[value(name = "cmc2003")]
    Cmc2003,
    /// The CMC2003 mechanics at blunder scale: removes data errors only.
    Blunder,
    /// No rejection: a single fit.
    Off,
}

/// The order a rejection run removes rows in.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleArg {
    /// The engine's own choice (default): worst row first, with a fall-back.
    Auto,
    /// One row per pass, the worst first.
    WorstFirst,
    /// Every row over its gate at once.
    Simultaneous,
}

/// The debiasing table resolution.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DebiasingResolutionArg {
    /// The standard table (default).
    Standard,
    /// The high-resolution table; needs `--debiasing-table`.
    Hires,
}

/// The weighting and error-law controls, shared by `determine` and `plan`: the
/// two commands weight rows by the one computation.
#[derive(clap::Args, Debug, Clone, Default, PartialEq)]
pub struct WeightingArgs {
    /// Weighting preset (default: empyrean).
    #[arg(long, value_enum)]
    pub weighting: Option<WeightingArg>,

    /// Sigma (arcsec) of every row under `--weighting uniform` (default 1).
    #[arg(long)]
    pub default_sigma_arcsec: Option<f64>,

    /// How a rule's sigma combines with a reported one (default: the
    /// preset's own, floor).
    #[arg(long, value_enum)]
    pub sigma_policy: Option<SigmaPolicyArg>,

    /// Station rules of your own, one per row of a CSV file: a sigma, a scope,
    /// a scale, a time window or an error law for one station. The columns
    /// are `obs_code` (required), `sigma_ra_arcsec` and `sigma_dec_arcsec`
    /// (both or neither), `sigma_scope` (`every_row` or `stated_only`),
    /// `start_mjd` and `end_mjd` with `time_scale` (`utc` or `tdb`), `scale`
    /// (default 1) and `error_law` (`gaussian`, `student_t` or `night_scale`)
    /// with `error_law_nu`. An empty cell leaves the field to the engine; an
    /// unknown column is refused by name. Lines starting with `#` are
    /// comments.
    #[arg(long, value_name = "FILE")]
    pub station_rules: Option<PathBuf>,

    /// Remove the preset's own nightly layer: no night is deweighted.
    #[arg(long)]
    pub no_nightly: bool,

    /// The law a night is deweighted by. With `--nightly-gap-days` or
    /// `--nightly-scope` it installs a nightly layer of its own in place of
    /// the preset's (default: paper).
    #[arg(long, value_enum)]
    pub nightly_scheme: Option<NightlySchemeArg>,

    /// The gap (days) that separates two nights (default 0.5).
    #[arg(long)]
    pub nightly_gap_days: Option<f64>,

    /// The rows the nightly layer covers (default: ccd-rows, the paper's).
    #[arg(long, value_enum)]
    pub nightly_scope: Option<NightlyScopeArg>,

    /// The observation-error law (default: gaussian).
    #[arg(long, value_enum)]
    pub error_law: Option<ErrorLawArg>,

    /// Degrees of freedom (greater than 2) of a heavy-tailed `--error-law`.
    #[arg(long)]
    pub error_law_nu: Option<f64>,

    /// The information matrix a non-Gaussian fit inverts (default: observed).
    #[arg(long, value_enum)]
    pub covariance_information: Option<CovarianceInformationArg>,
}

/// The weighting, error-law, rejection and debiasing controls.
#[derive(clap::Args, Debug, Clone, Default, PartialEq)]
pub struct FitControlArgs {
    #[command(flatten)]
    pub weights: WeightingArgs,

    /// The outlier rejection (default: adaptive).
    #[arg(long, value_enum)]
    pub rejection: Option<RejectionArg>,

    /// Adaptive gate: the base chi-square threshold (default 9.21).
    #[arg(long)]
    pub chi2_base: Option<f64>,

    /// Adaptive gate: the information-loss weight (default 1).
    #[arg(long)]
    pub rejection_lambda: Option<f64>,

    /// Adaptive gate: the cap on the effective threshold (default 100).
    #[arg(long)]
    pub rejection_max_threshold: Option<f64>,

    /// CMC2003 gate: reject above this chi-square (default 8).
    #[arg(long)]
    pub chi2_rej: Option<f64>,

    /// CMC2003 gate: recover below this chi-square (default 7).
    #[arg(long)]
    pub chi2_rec: Option<f64>,

    /// The order rows are removed in (default: auto).
    #[arg(long, value_enum)]
    pub rejection_schedule: Option<ScheduleArg>,

    /// The most rows one rejection run may remove (default: no cap).
    #[arg(long)]
    pub max_rejected_rows: Option<usize>,

    /// Do not correct the catalogue biases.
    #[arg(long)]
    pub no_debiasing: bool,

    /// Path to the debiasing table (`bias.dat`) in place of the default lookup.
    #[arg(long)]
    pub debiasing_table: Option<PathBuf>,

    /// The debiasing table resolution (default: standard).
    #[arg(long, value_enum)]
    pub debiasing_resolution: Option<DebiasingResolutionArg>,
}

impl WeightingArgs {
    /// The weighting the options ask for, or the refusal that names the
    /// option that does not apply.
    pub fn weighting_config(&self) -> Result<WeightingConfig> {
        let preset = match self.weighting {
            None | Some(WeightingArg::Empyrean) => WeightingPreset::Empyrean,
            Some(WeightingArg::Vfcc2017) => WeightingPreset::VFCC2017,
            Some(WeightingArg::Uniform) => WeightingPreset::None,
        };
        let uniform = preset == WeightingPreset::None;
        let mut cfg = WeightingConfig {
            preset,
            ..WeightingConfig::default()
        };

        if let Some(sigma) = self.default_sigma_arcsec {
            if !uniform {
                bail!(
                    "--default-sigma-arcsec applies only to --weighting uniform: the \
                     {} preset assigns its own sigmas",
                    if preset == WeightingPreset::VFCC2017 {
                        "vfcc2017"
                    } else {
                        "empyrean"
                    }
                );
            }
            cfg.default_sigma_arcsec = sigma;
        }
        cfg.sigma_policy = self.sigma_policy.map(|p| match p {
            SigmaPolicyArg::DefaultOnly => SigmaPolicy::DefaultOnly,
            SigmaPolicyArg::Floor => SigmaPolicy::Floor,
            SigmaPolicyArg::Replace => SigmaPolicy::Replace,
        });

        if let Some(path) = &self.station_rules {
            let text = std::fs::read_to_string(path)
                .map_err(|e| anyhow::anyhow!("--station-rules {}: {e}", path.display()))?;
            cfg.additional_layers.extend(
                parse_station_rules(&text)
                    .map_err(|e| anyhow::anyhow!("--station-rules {}: {e}", path.display()))?,
            );
        }

        let nightly_flags = self.nightly_scheme.is_some()
            || self.nightly_gap_days.is_some()
            || self.nightly_scope.is_some();
        if self.no_nightly {
            if nightly_flags {
                bail!(
                    "--no-nightly removes the nightly layer; it contradicts \
                     --nightly-scheme, --nightly-gap-days and --nightly-scope, which install one"
                );
            }
            if uniform {
                bail!(
                    "--no-nightly has nothing to remove: --weighting uniform carries no \
                     nightly layer"
                );
            }
            cfg.preset_nightly = false;
        }
        if nightly_flags {
            cfg.additional_layers
                .push(WeightingLayer::NightlyDeweighting {
                    max_gap_days: self.nightly_gap_days.unwrap_or(0.5),
                    scope: match self.nightly_scope {
                        None | Some(NightlyScopeArg::CcdRows) => NightlyScope::CcdRows,
                        Some(NightlyScopeArg::EveryRow) => NightlyScope::EveryRow,
                    },
                    scheme: match self.nightly_scheme {
                        None | Some(NightlySchemeArg::Paper) => NightlyScheme::VFCC2017,
                        Some(NightlySchemeArg::FullBatch) => NightlyScheme::FullBatch,
                    },
                });
        }

        let law = match (self.error_law, self.error_law_nu) {
            (None | Some(ErrorLawArg::Gaussian), None) => NoiseModel::Gaussian,
            (None | Some(ErrorLawArg::Gaussian), Some(_)) => bail!(
                "--error-law-nu applies only to --error-law student-t or night-scale: the \
                 Gaussian law has no degrees of freedom"
            ),
            (Some(ErrorLawArg::StudentT), Some(nu)) => NoiseModel::StudentT { nu },
            (Some(ErrorLawArg::NightScale), Some(nu)) => NoiseModel::NightScale { nu },
            (Some(ErrorLawArg::StudentT), None) => {
                bail!("--error-law student-t needs --error-law-nu (greater than 2)")
            }
            (Some(ErrorLawArg::NightScale), None) => {
                bail!("--error-law night-scale needs --error-law-nu (greater than 2)")
            }
        };
        cfg.noise_model = law;
        if let Some(info) = self.covariance_information {
            if law == NoiseModel::Gaussian {
                bail!(
                    "--covariance-information applies only to a non-Gaussian --error-law: \
                     under the Gaussian law both choices are the Gauss-Newton normal matrix"
                );
            }
            cfg.covariance_information = match info {
                CovarianceInformationArg::Observed => CovarianceInformation::Observed,
                CovarianceInformationArg::Expected => CovarianceInformation::Expected,
            };
        }
        Ok(cfg)
    }
}

impl FitControlArgs {
    /// Whether any control was given. The daemon carries none of them, so a
    /// run that sets one is served in-process.
    pub fn is_set(&self) -> bool {
        self != &Self::default()
    }

    /// Refuse every option that does not apply, before any expensive work.
    pub fn validate(&self) -> Result<()> {
        self.weighting_config()?;
        self.rejection_config()?;
        self.debiasing_config()?;
        Ok(())
    }

    /// The weighting the options ask for, or the refusal that names the
    /// option that does not apply.
    pub fn weighting_config(&self) -> Result<WeightingConfig> {
        self.weights.weighting_config()
    }

    /// The rejection the options ask for, or the refusal that names the
    /// option that does not apply.
    pub fn rejection_config(&self) -> Result<RejectionConfig> {
        let mut cfg = RejectionConfig::default();
        let (name, kind, enabled) = match self.rejection {
            None | Some(RejectionArg::Adaptive) => ("adaptive", RejectionKind::Adaptive, true),
            Some(RejectionArg::Cmc2003) => ("cmc2003", RejectionKind::CMC2003, true),
            Some(RejectionArg::Blunder) => ("blunder", RejectionKind::Blunder, true),
            Some(RejectionArg::Off) => ("off", RejectionKind::Adaptive, false),
        };
        cfg.kind = kind;
        // Left out, the choice stays the engine's (`None`); named, it is
        // declared.
        cfg.enabled = self.rejection.map(|_| enabled);

        let adaptive_flags: [(&str, bool); 3] = [
            ("--chi2-base", self.chi2_base.is_some()),
            ("--rejection-lambda", self.rejection_lambda.is_some()),
            (
                "--rejection-max-threshold",
                self.rejection_max_threshold.is_some(),
            ),
        ];
        let cmc_flags: [(&str, bool); 2] = [
            ("--chi2-rej", self.chi2_rej.is_some()),
            ("--chi2-rec", self.chi2_rec.is_some()),
        ];
        for (flag, set) in adaptive_flags {
            if set && !(enabled && kind == RejectionKind::Adaptive) {
                bail!(
                    "{flag} is a threshold of the adaptive gate; it does not apply to --rejection {name}"
                );
            }
        }
        for (flag, set) in cmc_flags {
            if set && !(enabled && kind == RejectionKind::CMC2003) {
                bail!(
                    "{flag} is a threshold of the cmc2003 gate; it does not apply to --rejection {name}"
                );
            }
        }
        if let Some(v) = self.chi2_base {
            cfg.chi2_base = v;
        }
        if let Some(v) = self.rejection_lambda {
            cfg.lambda = v;
        }
        if let Some(v) = self.rejection_max_threshold {
            cfg.max_threshold = v;
        }
        if let Some(v) = self.chi2_rej {
            cfg.chi2_rej = v;
        }
        if let Some(v) = self.chi2_rec {
            cfg.chi2_rec = v;
        }
        if !enabled {
            if self.rejection_schedule.is_some() {
                bail!("--rejection-schedule does not apply to --rejection off: no row is removed");
            }
            if self.max_rejected_rows.is_some() {
                bail!("--max-rejected-rows does not apply to --rejection off: no row is removed");
            }
        }
        cfg.schedule = match self.rejection_schedule {
            None | Some(ScheduleArg::Auto) => None,
            Some(ScheduleArg::WorstFirst) => Some(RejectionSchedule::WorstFirst),
            Some(ScheduleArg::Simultaneous) => Some(RejectionSchedule::Simultaneous),
        };
        cfg.max_rejected_rows = self.max_rejected_rows;
        Ok(cfg)
    }

    /// The debiasing the options ask for, or the refusal that names the
    /// option that does not apply.
    pub fn debiasing_config(&self) -> Result<DebiasingConfig> {
        let mut cfg = DebiasingConfig::default();
        if self.no_debiasing {
            if self.debiasing_table.is_some() || self.debiasing_resolution.is_some() {
                bail!(
                    "--no-debiasing turns the correction off; it contradicts \
                     --debiasing-table and --debiasing-resolution"
                );
            }
            cfg.enabled = false;
            return Ok(cfg);
        }
        let hires = self.debiasing_resolution == Some(DebiasingResolutionArg::Hires);
        if hires && self.debiasing_table.is_none() {
            bail!(
                "--debiasing-resolution hires needs --debiasing-table: the default lookup \
                 loads the standard table only"
            );
        }
        if hires {
            cfg.resolution = DebiasingResolution::Hires;
        }
        cfg.bias_dat_path = self.debiasing_table.clone();
        Ok(cfg)
    }
}

/// The columns of a station-rules file, in the order the help states them.
pub const STATION_RULE_COLUMNS: [&str; 10] = [
    "obs_code",
    "sigma_ra_arcsec",
    "sigma_dec_arcsec",
    "sigma_scope",
    "start_mjd",
    "end_mjd",
    "time_scale",
    "scale",
    "error_law",
    "error_law_nu",
];

/// Parse a station-rules file: a header of column names and one rule per row,
/// every field of the library's `WeightingLayer::ObservatoryRule` carried by
/// a column. The columns may come in any order and any but `obs_code` may be
/// left out or left empty. Every refusal names the line and the column.
pub fn parse_station_rules(text: &str) -> Result<Vec<WeightingLayer>> {
    let mut lines = text
        .lines()
        .enumerate()
        .map(|(i, l)| (i + 1, l.trim()))
        .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'));
    let Some((header_line, header)) = lines.next() else {
        bail!("the file is empty: it needs a header of column names");
    };
    let columns: Vec<&str> = header.split(',').map(str::trim).collect();
    for (i, c) in columns.iter().enumerate() {
        if !STATION_RULE_COLUMNS.contains(c) {
            bail!(
                "line {header_line}: unknown column {c:?} (column {}); the columns are {}",
                i + 1,
                STATION_RULE_COLUMNS.join(", ")
            );
        }
        if columns[..i].contains(c) {
            bail!("line {header_line}: column {c:?} appears twice");
        }
    }
    if !columns.contains(&"obs_code") {
        bail!("line {header_line}: the header has no obs_code column");
    }
    let mut rules = Vec::new();
    for (line_no, line) in lines {
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        if cells.len() != columns.len() {
            bail!(
                "line {line_no}: {} cells for the {} columns of the header",
                cells.len(),
                columns.len()
            );
        }
        let cell = |name: &str| -> Option<&str> {
            columns
                .iter()
                .position(|c| *c == name)
                .map(|i| cells[i])
                .filter(|v| !v.is_empty())
        };
        let number = |name: &str| -> Result<Option<f64>> {
            cell(name)
                .map(|v| {
                    v.parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| {
                            anyhow::anyhow!("line {line_no}: column {name}: {v:?} is not a number")
                        })
                })
                .transpose()
        };
        let Some(obs_code) = cell("obs_code") else {
            bail!("line {line_no}: column obs_code is empty");
        };
        let sigma = match (number("sigma_ra_arcsec")?, number("sigma_dec_arcsec")?) {
            (Some(ra), Some(dec)) => {
                if ra <= 0.0 || dec <= 0.0 {
                    bail!(
                        "line {line_no}: columns sigma_ra_arcsec and sigma_dec_arcsec must be positive"
                    );
                }
                Some([ra, dec])
            }
            (None, None) => None,
            (Some(_), None) => bail!(
                "line {line_no}: column sigma_dec_arcsec is empty beside sigma_ra_arcsec: a \
                 rule states both sigmas or neither"
            ),
            (None, Some(_)) => bail!(
                "line {line_no}: column sigma_ra_arcsec is empty beside sigma_dec_arcsec: a \
                 rule states both sigmas or neither"
            ),
        };
        let sigma_scope = match cell("sigma_scope") {
            None => SigmaScope::default(),
            Some("every_row") => SigmaScope::EveryRow,
            Some("stated_only") => SigmaScope::StatedOnly,
            Some(other) => bail!(
                "line {line_no}: column sigma_scope: {other:?} is not every_row or stated_only"
            ),
        };
        if sigma.is_none() && cell("sigma_scope").is_some() {
            bail!(
                "line {line_no}: column sigma_scope has nothing to scope: the rule states no sigma"
            );
        }
        let (start, end) = (number("start_mjd")?, number("end_mjd")?);
        let epoch = |mjd: Option<f64>| -> Result<Option<empyrean::Epoch>> {
            let Some(mjd) = mjd else { return Ok(None) };
            let scale = match cell("time_scale") {
                Some("utc") => empyrean::TimeScale::UTC,
                Some("tdb") => empyrean::TimeScale::TDB,
                Some(other) => {
                    bail!("line {line_no}: column time_scale: {other:?} is not utc or tdb")
                }
                None => bail!(
                    "line {line_no}: column time_scale is empty beside start_mjd or end_mjd: a \
                     bare date has no scale"
                ),
            };
            Ok(Some(empyrean::Epoch::new(mjd, scale)))
        };
        let (start_epoch, end_epoch) = (epoch(start)?, epoch(end)?);
        if start.is_none() && end.is_none() && cell("time_scale").is_some() {
            bail!("line {line_no}: column time_scale has no start_mjd or end_mjd to apply to");
        }
        let scale = number("scale")?.unwrap_or(1.0);
        if scale <= 0.0 {
            bail!("line {line_no}: column scale must be positive (got {scale})");
        }
        let nu = number("error_law_nu")?;
        let noise_model = match (cell("error_law"), nu) {
            (None, None) => None,
            (None, Some(_)) => {
                bail!("line {line_no}: column error_law_nu is set but error_law is empty")
            }
            (Some("gaussian"), None) => Some(NoiseModel::Gaussian),
            (Some("gaussian"), Some(_)) => bail!(
                "line {line_no}: column error_law_nu does not apply to error_law gaussian: the \
                 Gaussian law has no degrees of freedom"
            ),
            (Some("student_t"), Some(nu)) => Some(NoiseModel::StudentT { nu }),
            (Some("night_scale"), Some(nu)) => Some(NoiseModel::NightScale { nu }),
            (Some(l @ ("student_t" | "night_scale")), None) => bail!(
                "line {line_no}: column error_law_nu is empty: error_law {l} needs its degrees \
                 of freedom (greater than 2)"
            ),
            (Some(other), _) => bail!(
                "line {line_no}: column error_law: {other:?} is not gaussian, student_t or \
                 night_scale"
            ),
        };
        rules.push(WeightingLayer::ObservatoryRule {
            obs_code: obs_code.to_string(),
            sigma,
            sigma_scope,
            start_epoch,
            end_epoch,
            scale,
            noise_model,
        });
    }
    if rules.is_empty() {
        bail!("the file has a header and no rule");
    }
    Ok(rules)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn refused(args: FitControlArgs) -> String {
        let w = args.weighting_config().map(|_| ());
        let r = args.rejection_config().map(|_| ());
        let d = args.debiasing_config().map(|_| ());
        [w, r, d]
            .into_iter()
            .find_map(|x| x.err())
            .map(|e| e.to_string())
            .expect("an option is refused")
    }

    #[test]
    fn a_rule_row_is_the_rule_the_library_states() {
        let rules = parse_station_rules(
            "# every field of the rule\n\
             obs_code,sigma_ra_arcsec,sigma_dec_arcsec,sigma_scope,start_mjd,end_mjd,time_scale,scale,error_law,error_law_nu\n\
             274,0.5,0.4,stated_only,59000.5,60000,utc,2,student_t,5\n",
        )
        .unwrap();
        assert_eq!(
            rules,
            vec![WeightingLayer::ObservatoryRule {
                obs_code: "274".to_string(),
                sigma: Some([0.5, 0.4]),
                sigma_scope: SigmaScope::StatedOnly,
                start_epoch: Some(empyrean::Epoch::new(59000.5, empyrean::TimeScale::UTC)),
                end_epoch: Some(empyrean::Epoch::new(60000.0, empyrean::TimeScale::UTC)),
                scale: 2.0,
                noise_model: Some(NoiseModel::StudentT { nu: 5.0 }),
            }]
        );
        // Columns in any order, the optional ones left out.
        let rules = parse_station_rules("scale,obs_code\n3,F51\n").unwrap();
        assert_eq!(
            rules,
            vec![WeightingLayer::ObservatoryRule {
                obs_code: "F51".to_string(),
                sigma: None,
                sigma_scope: SigmaScope::EveryRow,
                start_epoch: None,
                end_epoch: None,
                scale: 3.0,
                noise_model: None,
            }]
        );
    }

    #[test]
    fn a_station_rules_file_that_is_wrong_is_refused_by_name() {
        let cases = [
            ("", "empty"),
            ("obs_code,sigma\n274,1\n", "unknown column \"sigma\""),
            ("scale\n2\n", "no obs_code column"),
            ("obs_code,obs_code\n274,274\n", "appears twice"),
            ("obs_code\n", "no rule"),
            ("obs_code,scale\n274\n", "1 cells for the 2 columns"),
            ("obs_code,scale\n,2\n", "column obs_code is empty"),
            ("obs_code,scale\n274,x\n", "column scale"),
            ("obs_code,scale\n274,0\n", "column scale must be positive"),
            (
                "obs_code,sigma_ra_arcsec\n274,1\n",
                "column sigma_dec_arcsec is empty",
            ),
            (
                "obs_code,sigma_scope\n274,stated_only\n",
                "nothing to scope",
            ),
            (
                "obs_code,start_mjd\n274,59000\n",
                "column time_scale is empty",
            ),
            (
                "obs_code,start_mjd,time_scale\n274,59000,gps\n",
                "column time_scale",
            ),
            (
                "obs_code,error_law\n274,student_t\n",
                "column error_law_nu is empty",
            ),
            (
                "obs_code,error_law,error_law_nu\n274,gaussian,4\n",
                "does not apply to error_law gaussian",
            ),
            ("obs_code,error_law\n274,cauchy\n", "column error_law"),
        ];
        for (text, needle) in cases {
            let e = parse_station_rules(text).expect_err(text).to_string();
            assert!(e.contains(needle), "{text:?}: {needle:?} not in {e:?}");
        }
    }

    #[test]
    fn no_option_is_the_engine_default() {
        let a = FitControlArgs::default();
        assert_eq!(a.weighting_config().unwrap(), WeightingConfig::default());
        assert_eq!(a.rejection_config().unwrap(), RejectionConfig::default());
        assert_eq!(a.debiasing_config().unwrap(), DebiasingConfig::default());
    }

    #[test]
    fn each_option_that_does_not_apply_is_refused_by_name() {
        let cases: Vec<(FitControlArgs, &str)> = vec![
            (
                FitControlArgs {
                    weights: WeightingArgs {
                        default_sigma_arcsec: Some(2.0),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--default-sigma-arcsec",
            ),
            (
                FitControlArgs {
                    weights: WeightingArgs {
                        no_nightly: true,
                        weighting: Some(WeightingArg::Uniform),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--no-nightly has nothing to remove",
            ),
            (
                FitControlArgs {
                    weights: WeightingArgs {
                        no_nightly: true,
                        nightly_scheme: Some(NightlySchemeArg::FullBatch),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--no-nightly removes",
            ),
            (
                FitControlArgs {
                    weights: WeightingArgs {
                        error_law_nu: Some(4.0),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--error-law-nu applies only",
            ),
            (
                FitControlArgs {
                    weights: WeightingArgs {
                        error_law: Some(ErrorLawArg::StudentT),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--error-law student-t needs --error-law-nu",
            ),
            (
                FitControlArgs {
                    weights: WeightingArgs {
                        covariance_information: Some(CovarianceInformationArg::Expected),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--covariance-information applies only",
            ),
            (
                FitControlArgs {
                    rejection: Some(RejectionArg::Cmc2003),
                    chi2_base: Some(9.0),
                    ..Default::default()
                },
                "--chi2-base is a threshold of the adaptive gate",
            ),
            (
                FitControlArgs {
                    chi2_rej: Some(9.0),
                    ..Default::default()
                },
                "--chi2-rej is a threshold of the cmc2003 gate",
            ),
            (
                FitControlArgs {
                    rejection: Some(RejectionArg::Off),
                    rejection_schedule: Some(ScheduleArg::Simultaneous),
                    ..Default::default()
                },
                "--rejection-schedule does not apply",
            ),
            (
                FitControlArgs {
                    rejection: Some(RejectionArg::Off),
                    max_rejected_rows: Some(3),
                    ..Default::default()
                },
                "--max-rejected-rows does not apply",
            ),
            (
                FitControlArgs {
                    no_debiasing: true,
                    debiasing_table: Some(PathBuf::from("bias.dat")),
                    ..Default::default()
                },
                "--no-debiasing turns the correction off",
            ),
            (
                FitControlArgs {
                    debiasing_resolution: Some(DebiasingResolutionArg::Hires),
                    ..Default::default()
                },
                "--debiasing-resolution hires needs --debiasing-table",
            ),
        ];
        for (args, needle) in cases {
            let msg = refused(args);
            assert!(msg.contains(needle), "{needle:?} not in {msg:?}");
        }
    }

    #[test]
    fn each_control_reaches_the_config() {
        let a = FitControlArgs {
            weights: WeightingArgs {
                weighting: Some(WeightingArg::Vfcc2017),
                sigma_policy: Some(SigmaPolicyArg::Replace),
                nightly_scheme: Some(NightlySchemeArg::FullBatch),
                nightly_gap_days: Some(0.3),
                nightly_scope: Some(NightlyScopeArg::EveryRow),
                error_law: Some(ErrorLawArg::StudentT),
                error_law_nu: Some(5.0),
                covariance_information: Some(CovarianceInformationArg::Expected),
                ..Default::default()
            },
            ..Default::default()
        };
        let w = a.weighting_config().unwrap();
        assert_eq!(w.preset, WeightingPreset::VFCC2017);
        assert_eq!(w.sigma_policy, Some(SigmaPolicy::Replace));
        assert_eq!(
            w.additional_layers,
            vec![WeightingLayer::NightlyDeweighting {
                max_gap_days: 0.3,
                scope: NightlyScope::EveryRow,
                scheme: NightlyScheme::FullBatch,
            }]
        );
        assert_eq!(w.noise_model, NoiseModel::StudentT { nu: 5.0 });
        assert_eq!(w.covariance_information, CovarianceInformation::Expected);
        assert!(w.preset_nightly);
        let off = FitControlArgs {
            weights: WeightingArgs {
                no_nightly: true,
                ..Default::default()
            },
            ..Default::default()
        }
        .weighting_config()
        .unwrap();
        assert!(!off.preset_nightly);

        let r = FitControlArgs {
            rejection: Some(RejectionArg::Cmc2003),
            chi2_rej: Some(9.0),
            chi2_rec: Some(6.0),
            rejection_schedule: Some(ScheduleArg::Simultaneous),
            max_rejected_rows: Some(4),
            ..Default::default()
        }
        .rejection_config()
        .unwrap();
        assert_eq!(r.kind, RejectionKind::CMC2003);
        assert_eq!((r.chi2_rej, r.chi2_rec), (9.0, 6.0));
        assert_eq!(r.schedule, Some(RejectionSchedule::Simultaneous));
        assert_eq!(r.max_rejected_rows, Some(4));
        let off = FitControlArgs {
            rejection: Some(RejectionArg::Off),
            ..Default::default()
        }
        .rejection_config()
        .unwrap();
        assert_eq!(off.enabled, Some(false));
    }
}
