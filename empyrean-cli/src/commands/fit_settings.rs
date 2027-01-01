//! The remaining fit settings of `empyrean determine`: every field of the Rust
//! wrapper's `ODConfig` that the weighting, rejection and debiasing options
//! (`fit_controls`) and the solve-for, photometry and station-bias options
//! of `determine` itself do not already reach.
//!
//! Every option is optional and names the engine's own default when left out;
//! an option left out changes nothing. An option that does not apply to the
//! fit as asked (an escalation threshold beside a fixed `--solve-for`, a
//! photometry option without `--photometry`, a station-bias option without
//! `--fit-station-biases`) is refused by name, never ignored. A value that the
//! library would read as "the engine's default" (zero) is refused too, so that
//! no option silently does nothing.

use anyhow::{Result, bail};
use empyrean::{Epoch, Frame, ODConfig, Origin, OriginPolicy, OutputEpoch, PhotometryModel};

use crate::TimeScaleArg;

/// The output epoch of the fitted orbit.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputEpochArg {
    /// The middle of the arc (default).
    MidArc,
    /// The last observation.
    LastObservation,
    /// The epoch of the initial orbit determination.
    IodEpoch,
}

/// What the variances a seed orbit declares mean to the fit.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeedPriorArg {
    /// Nothing the seed declares is read as a prior (default).
    StartingPoint,
    /// The variances the seed declares on a solved or considered non-state axis
    /// are that axis's prior.
    Parameters,
}

/// The coordinate representation the fitted orbit and its covariance are
/// delivered in.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RepresentationArg {
    /// Cartesian (default).
    Cartesian,
    /// Keplerian elements.
    Keplerian,
    /// Cometary elements.
    Cometary,
}

/// The photometric model of the post-fit H/G fit.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhotometryModelArg {
    /// The engine chooses from the data (default).
    Auto,
    /// H alone.
    HOnly,
    /// H and G.
    Hg,
    /// H and G12.
    Hg12,
    /// H, G1 and G2.
    Hg1g2,
}

/// The fit settings that are not weighting, rejection or debiasing controls.
#[derive(clap::Args, Debug, Clone, Default, PartialEq)]
pub struct FitSettingArgs {
    // ── Integration ─────────────────────────────────────────────────
    /// Integrator truncation-error tolerance (default: the distribution's
    /// 1e-7).
    #[arg(long)]
    pub epsilon: Option<f64>,

    /// Threads for a batch (default: every available core; 0 is the same).
    #[arg(long)]
    pub num_threads: Option<usize>,

    /// Bodies to leave out of the perturber set, by name (`earth`, `mars`,
    /// `asteroid_433`, ...). Repeatable.
    #[arg(long = "exclude-perturber", value_name = "BODY")]
    pub exclude_perturber: Vec<String>,

    // ── Frame, origin, epoch, representation ────────────────────────
    /// Frame of the fitted orbit (default: icrf).
    #[arg(long)]
    pub frame: Option<String>,

    /// The central body the fit is made about: `auto` (default, the
    /// heliocentric-to-geocentric cascade) or a body by name.
    #[arg(long)]
    pub origin: Option<String>,

    /// The epoch the fitted orbit is delivered at (default: mid-arc). A fixed
    /// epoch is `--output-epoch-mjd` with `--output-epoch-scale`.
    #[arg(long, value_enum)]
    pub output_epoch: Option<OutputEpochArg>,

    /// A fixed output epoch, as a modified Julian date in
    /// `--output-epoch-scale`.
    #[arg(long)]
    pub output_epoch_mjd: Option<f64>,

    /// The time scale of `--output-epoch-mjd`.
    #[arg(long, value_enum)]
    pub output_epoch_scale: Option<TimeScaleArg>,

    /// The representation the fitted orbit and covariance are delivered in
    /// (default: cartesian).
    #[arg(long, value_enum)]
    pub output_representation: Option<RepresentationArg>,

    /// What the variances a seed orbit declares mean to the fit (default:
    /// starting-point). `parameters` reads them as priors on the solved
    /// non-state axes; `--solve-for dt|amrat|non-grav-amrat` runs its second
    /// pass this way, so naming `starting-point` with one is refused.
    #[arg(long, value_enum)]
    pub seed_prior: Option<SeedPriorArg>,

    // ── Initial orbit determination ─────────────────────────────────
    /// Gauss triplets tried (default 10).
    #[arg(long)]
    pub max_triplet_attempts: Option<u32>,

    /// The longest span (days) of a Gauss triplet (default 30).
    #[arg(long)]
    pub max_triplet_span_days: Option<f64>,

    /// The gap (days) that splits an arc into oppositions (default 90).
    #[arg(long)]
    pub opposition_gap_days: Option<f64>,

    /// Do not split the arc into oppositions.
    #[arg(long)]
    pub no_opposition_split: bool,

    /// The longest arc (days) used for initial orbit determination
    /// (default 30).
    #[arg(long)]
    pub max_iod_arc_days: Option<f64>,

    /// The curvature signal-to-noise threshold (default 3).
    #[arg(long)]
    pub curvature_snr_threshold: Option<f64>,

    /// The largest sigma(a)/|a| an initial orbit may have and be kept
    /// (default 1).
    #[arg(long)]
    pub max_iod_fractional_sigma_a: Option<f64>,

    /// Do not run the co-orbital lane of initial orbit determination.
    #[arg(long)]
    pub no_coorbital: bool,

    // ── Differential correction ─────────────────────────────────────
    /// The convergence tolerance on the undamped Gauss-Newton step's
    /// quadratic form (default: the engine's, 1e-10).
    #[arg(long)]
    pub convergence_tol: Option<f64>,

    /// Refuse to truncate a sub-arc the fit cannot reconcile, and fail
    /// instead.
    #[arg(long)]
    pub no_arc_truncation: bool,

    /// Choose the force-model tier from the initial orbit.
    #[arg(long)]
    pub auto_force_model: bool,

    /// Permit solving a thrust segment whose burn is not bracketed by
    /// observations.
    #[arg(long)]
    pub allow_unbracketed_maneuvers: bool,

    // ── Escalation (under `--solve-for auto`) ───────────────────────
    /// Escalate when the reduced chi-square exceeds this (default 10).
    #[arg(long)]
    pub escalation_reduced_chi2: Option<f64>,

    /// Escalate when the along-track to cross-track ratio exceeds this
    /// (default 3).
    #[arg(long)]
    pub escalation_at_ct_ratio: Option<f64>,

    /// The shortest arc (days) that may escalate (default 30).
    #[arg(long)]
    pub escalation_min_arc_days: Option<f64>,

    /// The fewest observations that may escalate (default 50).
    #[arg(long)]
    pub escalation_min_obs: Option<u32>,

    // ── Acceptability ───────────────────────────────────────────────
    /// The largest acceptable reduced chi-square (default 3).
    #[arg(long)]
    pub accept_reduced_chi2: Option<f64>,

    /// The largest acceptable RMS (arcsec) (default 1).
    #[arg(long)]
    pub accept_rms_arcsec: Option<f64>,

    /// The largest acceptable along-track to cross-track ratio (default 3).
    #[arg(long)]
    pub accept_at_ct_ratio: Option<f64>,

    /// The shortest acceptable arc (days) (default 7).
    #[arg(long)]
    pub accept_min_arc_days: Option<f64>,

    /// The largest acceptable sigma(a)/|a| (default 0.1).
    #[arg(long)]
    pub accept_fractional_sigma_a: Option<f64>,

    /// The smallest fraction of the observations a fit may keep and still be
    /// acceptable (default 0.5).
    #[arg(long)]
    pub accept_min_selected_fraction: Option<f64>,

    /// The smallest fraction of the arc's span the kept observations must
    /// cover (default 0.8).
    #[arg(long)]
    pub accept_min_selected_arc_fraction: Option<f64>,

    /// The longest stretch, in days, between the last kept observation and
    /// the end of the arc that an acceptable fit may leave (default 30).
    #[arg(long)]
    pub accept_max_trailing_gap_days: Option<f64>,

    // ── Station biases (with `--fit-station-biases`) ────────────────
    /// The prior sigma (arcsec) of a station bias (default 0.3).
    #[arg(long)]
    pub station_bias_sigma_arcsec: Option<f64>,

    /// The fewest observations a station needs for a bias (default 5).
    #[arg(long)]
    pub station_bias_min_obs: Option<usize>,

    // ── Photometry (with `--photometry`) ────────────────────────────
    /// The photometric model (default: auto).
    #[arg(long, value_enum)]
    pub photometry_model: Option<PhotometryModelArg>,

    /// The lightcurve scatter (magnitudes) added to each magnitude's sigma
    /// (default: the engine's).
    #[arg(long)]
    pub photometry_sigma_lightcurve: Option<f64>,

    /// Fit the magnitudes of rows the orbit fit rejected too.
    #[arg(long)]
    pub photometry_include_rejected: bool,

    /// The iteration cap of the robust photometric fit (default: the
    /// engine's).
    #[arg(long)]
    pub photometry_max_irls_iterations: Option<u32>,

    /// The Huber threshold of the robust photometric fit (default: the
    /// engine's).
    #[arg(long)]
    pub photometry_huber_k: Option<f64>,
}

/// What the rest of `determine` has decided, which decides which options
/// apply.
#[derive(Debug, Clone, Copy)]
pub struct FitContext {
    /// `--solve-for auto` (the default): the only mode that escalates.
    pub solve_for_auto: bool,
    /// `--fit-station-biases` was given.
    pub fit_station_biases: bool,
    /// `--photometry` was given.
    pub photometry: bool,
}

fn positive(flag: &str, v: Option<f64>) -> Result<Option<f64>> {
    match v {
        Some(x) if !(x.is_finite() && x > 0.0) => {
            bail!(
                "{flag} must be a positive number (got {x}): zero would mean the engine's default"
            )
        }
        other => Ok(other),
    }
}

fn at_least_one(flag: &str, v: Option<u32>) -> Result<Option<u32>> {
    match v {
        Some(0) => bail!("{flag} must be at least 1: zero would mean the engine's default"),
        other => Ok(other),
    }
}

impl FitSettingArgs {
    /// Whether any setting was given. The daemon carries none of them, so a
    /// run that sets one is served in-process.
    pub fn is_set(&self) -> bool {
        self != &Self::default()
    }

    /// The names of the options that apply only under a condition, and are
    /// given without it, refused before any expensive work.
    pub fn validate(&self, ctx: FitContext) -> Result<()> {
        let mut cfg = ODConfig::default();
        if ctx.photometry {
            cfg.photometry = Some(empyrean::PhotometryConfig::default());
        }
        self.apply(&mut cfg, ctx)
    }

    /// Write every option that was given onto `cfg`, refusing by name the ones
    /// that do not apply.
    pub fn apply(&self, cfg: &mut ODConfig, ctx: FitContext) -> Result<()> {
        // Integration.
        if let Some(v) = positive("--epsilon", self.epsilon)? {
            cfg.epsilon = v;
        }
        if let Some(n) = self.num_threads {
            cfg.num_threads = n;
        }
        for name in &self.exclude_perturber {
            cfg.excluded_perturbers.push(
                name.parse::<Origin>()
                    .map_err(|e| anyhow::anyhow!("--exclude-perturber {name:?}: {e}"))?,
            );
        }

        // Frame, origin, epoch, representation.
        if let Some(f) = &self.frame {
            cfg.frame = f
                .parse::<Frame>()
                .map_err(|e| anyhow::anyhow!("--frame {f:?}: {e} (icrf, eclipticj2000, itrf93)"))?;
        }
        if let Some(o) = &self.origin {
            cfg.origin = if o.trim().eq_ignore_ascii_case("auto") {
                OriginPolicy::Auto
            } else {
                OriginPolicy::Explicit(
                    o.parse::<Origin>()
                        .map_err(|e| anyhow::anyhow!("--origin {o:?}: {e} (or auto)"))?,
                )
            };
        }
        match (
            self.output_epoch,
            self.output_epoch_mjd,
            self.output_epoch_scale,
        ) {
            (Some(_), Some(_), _) => {
                bail!("--output-epoch-mjd names a fixed epoch; it contradicts --output-epoch")
            }
            (None, None, Some(_)) => bail!(
                "--output-epoch-scale is the scale of --output-epoch-mjd, which was not given"
            ),
            (None, Some(_), None) => bail!(
                "--output-epoch-mjd needs --output-epoch-scale (utc or tdb): a bare date has no scale"
            ),
            (Some(e), None, scale) => {
                if scale.is_some() {
                    bail!(
                        "--output-epoch-scale is the scale of --output-epoch-mjd, \
                         which was not given"
                    );
                }
                cfg.output_epoch = match e {
                    OutputEpochArg::MidArc => OutputEpoch::MidArc,
                    OutputEpochArg::LastObservation => OutputEpoch::LastObservation,
                    OutputEpochArg::IodEpoch => OutputEpoch::IODEpoch,
                };
            }
            (None, Some(mjd), Some(scale)) => {
                if !mjd.is_finite() {
                    bail!("--output-epoch-mjd must be finite (got {mjd})");
                }
                cfg.output_epoch = OutputEpoch::Epoch(Epoch::new(mjd, scale.to_empyrean()));
            }
            (None, None, None) => {}
        }
        if let Some(r) = self.output_representation {
            cfg.output_representation = match r {
                RepresentationArg::Cartesian => empyrean::Representation::Cartesian,
                RepresentationArg::Keplerian => empyrean::Representation::Keplerian,
                RepresentationArg::Cometary => empyrean::Representation::Cometary,
            };
        }

        if let Some(p) = self.seed_prior {
            cfg.seed_prior = match p {
                SeedPriorArg::StartingPoint => empyrean::SeedPrior::StartingPoint,
                SeedPriorArg::Parameters => empyrean::SeedPrior::Parameters,
            };
        }

        // Initial orbit determination.
        if let Some(v) = at_least_one("--max-triplet-attempts", self.max_triplet_attempts)? {
            cfg.iod.max_triplet_attempts = v;
        }
        if let Some(v) = positive("--max-triplet-span-days", self.max_triplet_span_days)? {
            cfg.iod.max_triplet_span_days = v;
        }
        if self.no_opposition_split && self.opposition_gap_days.is_some() {
            bail!(
                "--no-opposition-split turns the split off; it contradicts --opposition-gap-days"
            );
        }
        if self.no_opposition_split {
            cfg.iod.opposition_gap_days = -1.0;
        } else if let Some(v) = positive("--opposition-gap-days", self.opposition_gap_days)? {
            cfg.iod.opposition_gap_days = v;
        }
        if let Some(v) = positive("--max-iod-arc-days", self.max_iod_arc_days)? {
            cfg.iod.max_iod_arc_days = v;
        }
        if let Some(v) = positive("--curvature-snr-threshold", self.curvature_snr_threshold)? {
            cfg.iod.curvature_snr_threshold = v;
        }
        if let Some(v) = positive(
            "--max-iod-fractional-sigma-a",
            self.max_iod_fractional_sigma_a,
        )? {
            cfg.iod.max_iod_fractional_sigma_a = v;
        }
        if self.no_coorbital {
            cfg.coorbital_enabled = false;
        }

        // Differential correction.
        if let Some(v) = positive("--convergence-tol", self.convergence_tol)? {
            cfg.convergence_tol = v;
        }
        if self.no_arc_truncation {
            cfg.allow_arc_truncation = false;
        }
        if self.auto_force_model {
            cfg.auto_force_model = true;
        }
        if self.allow_unbracketed_maneuvers {
            cfg.allow_unbracketed_maneuvers = true;
        }

        // Escalation.
        let escalation: [(&str, bool); 4] = [
            (
                "--escalation-reduced-chi2",
                self.escalation_reduced_chi2.is_some(),
            ),
            (
                "--escalation-at-ct-ratio",
                self.escalation_at_ct_ratio.is_some(),
            ),
            (
                "--escalation-min-arc-days",
                self.escalation_min_arc_days.is_some(),
            ),
            ("--escalation-min-obs", self.escalation_min_obs.is_some()),
        ];
        for (flag, given) in escalation {
            if given && !ctx.solve_for_auto {
                bail!(
                    "{flag} tunes the automatic escalation, which only --solve-for auto runs; \
                     it does not apply to the solve-for set asked for"
                );
            }
        }
        if let Some(v) = positive("--escalation-reduced-chi2", self.escalation_reduced_chi2)? {
            cfg.auto_escalation.reduced_chi2 = v;
        }
        if let Some(v) = positive("--escalation-at-ct-ratio", self.escalation_at_ct_ratio)? {
            cfg.auto_escalation.at_ct_ratio = v;
        }
        if let Some(v) = positive("--escalation-min-arc-days", self.escalation_min_arc_days)? {
            cfg.auto_escalation.min_arc_days = v;
        }
        if let Some(v) = at_least_one("--escalation-min-obs", self.escalation_min_obs)? {
            cfg.auto_escalation.min_n_obs = v;
        }

        // Acceptability.
        if let Some(v) = positive("--accept-reduced-chi2", self.accept_reduced_chi2)? {
            cfg.acceptability.reduced_chi2 = v;
        }
        if let Some(v) = positive("--accept-rms-arcsec", self.accept_rms_arcsec)? {
            cfg.acceptability.rms_arcsec = v;
        }
        if let Some(v) = positive("--accept-at-ct-ratio", self.accept_at_ct_ratio)? {
            cfg.acceptability.at_ct_ratio = v;
        }
        if let Some(v) = positive("--accept-min-arc-days", self.accept_min_arc_days)? {
            cfg.acceptability.min_arc_days = v;
        }
        if let Some(v) = positive(
            "--accept-fractional-sigma-a",
            self.accept_fractional_sigma_a,
        )? {
            cfg.acceptability.fractional_sigma_a = v;
        }
        if let Some(v) = positive(
            "--accept-min-selected-fraction",
            self.accept_min_selected_fraction,
        )? {
            cfg.acceptability.min_selected_fraction = v;
        }
        if let Some(v) = positive(
            "--accept-min-selected-arc-fraction",
            self.accept_min_selected_arc_fraction,
        )? {
            cfg.acceptability.min_selected_arc_fraction = v;
        }
        if let Some(v) = positive(
            "--accept-max-trailing-gap-days",
            self.accept_max_trailing_gap_days,
        )? {
            cfg.acceptability.max_trailing_gap_days = v;
        }

        // Station biases.
        let station: [(&str, bool); 2] = [
            (
                "--station-bias-sigma-arcsec",
                self.station_bias_sigma_arcsec.is_some(),
            ),
            (
                "--station-bias-min-obs",
                self.station_bias_min_obs.is_some(),
            ),
        ];
        for (flag, given) in station {
            if given && !ctx.fit_station_biases {
                bail!("{flag} requires --fit-station-biases: the bias prior is read only there");
            }
        }
        if let Some(v) = positive(
            "--station-bias-sigma-arcsec",
            self.station_bias_sigma_arcsec,
        )? {
            cfg.station_radec.sigma_prior_arcsec = v;
        }
        if let Some(n) = self.station_bias_min_obs {
            if n == 0 {
                bail!(
                    "--station-bias-min-obs must be at least 1: zero would mean the engine's default"
                );
            }
            cfg.station_radec.min_obs_per_station = n;
        }

        // Photometry.
        let photometry: [(&str, bool); 5] = [
            ("--photometry-model", self.photometry_model.is_some()),
            (
                "--photometry-sigma-lightcurve",
                self.photometry_sigma_lightcurve.is_some(),
            ),
            (
                "--photometry-include-rejected",
                self.photometry_include_rejected,
            ),
            (
                "--photometry-max-irls-iterations",
                self.photometry_max_irls_iterations.is_some(),
            ),
            ("--photometry-huber-k", self.photometry_huber_k.is_some()),
        ];
        for (flag, given) in photometry {
            if given && !ctx.photometry {
                bail!("{flag} requires --photometry: it tunes the post-fit photometric fit");
            }
        }
        if let Some(p) = cfg.photometry.as_mut() {
            if let Some(m) = self.photometry_model {
                p.model = match m {
                    PhotometryModelArg::Auto => PhotometryModel::Auto,
                    PhotometryModelArg::HOnly => PhotometryModel::HOnly,
                    PhotometryModelArg::Hg => PhotometryModel::HG,
                    PhotometryModelArg::Hg12 => PhotometryModel::HG12,
                    PhotometryModelArg::Hg1g2 => PhotometryModel::HG1G2,
                };
            }
            if let Some(v) = positive(
                "--photometry-sigma-lightcurve",
                self.photometry_sigma_lightcurve,
            )? {
                p.sigma_lightcurve = v;
            }
            if self.photometry_include_rejected {
                p.include_rejected = true;
            }
            if let Some(v) = at_least_one(
                "--photometry-max-irls-iterations",
                self.photometry_max_irls_iterations,
            )? {
                p.max_irls_iterations = v;
            }
            if let Some(v) = positive("--photometry-huber-k", self.photometry_huber_k)? {
                p.huber_k = v;
            }
        }
        Ok(())
    }
}
