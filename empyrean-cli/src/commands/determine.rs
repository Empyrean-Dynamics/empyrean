//! `empyrean determine`: fit orbits to ADES astrometry.
//!
//! Batch-first: the ADES file is grouped by object identifier and every
//! object is fitted. The command writes one row per delivered object to
//! `fitted_orbits`, one row per **input** object to `fit_summary`
//! (delivered or not), and the residuals of every delivered fit tagged
//! with the object they belong to. Nothing is discarded on the way out.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use empyrean::{DetermineResults, FitSummaryRow, OrbitBatch};

use super::engine_args::SpkArgs;
use super::{DataOptions, load_context_with_spk};
use crate::io::output::{self, OutputFormat};
use crate::{ForceModel, UncertaintyMethodArg};

/// Every object delivered a fit.
pub const EXIT_ALL_DELIVERED: i32 = 0;
/// Some objects delivered and some failed. The outputs are written; the
/// failures are named on stderr and carried in `fit_summary`.
pub const EXIT_PARTIAL: i32 = 3;
/// The batch ran and no object delivered a fit. `fit_summary` still
/// records every attempt and why it failed.
pub const EXIT_NONE_DELIVERED: i32 = 4;

/// Which parameters differential correction solves for. `dt` / `amrat` /
/// `non-grav-amrat` (and any `--thrust-segments`) map to the wide
/// `Explicit` solve; the rest to the coarse solve-for set.
#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SolveForArg {
    /// Escalate state-only → non-grav automatically on a poor fit.
    #[default]
    Auto,
    /// Solve the 6-element state only.
    StateOnly,
    /// State + Marsden A1/A2/A3 non-grav coefficients.
    NonGrav,
    /// State + Marsden + the non-grav time delay DT.
    Dt,
    /// State + SRP AMRAT.
    #[value(name = "amrat")]
    AMRAT,
    /// State + Marsden + SRP AMRAT.
    #[value(name = "non-grav-amrat")]
    NonGravAMRAT,
}

#[derive(clap::Args)]
pub struct DetermineArgs {
    /// Path to ADES PSV observation file.
    pub ades_file: PathBuf,

    /// Force model tier.
    #[arg(long, default_value = "standard")]
    pub force_model: ForceModel,

    /// Maximum differential correction iterations (default: the engine's, 100).
    #[arg(long, value_parser = super::at_least_one_count)]
    pub max_iterations: Option<u32>,

    /// Parameters to solve for.
    #[arg(long, value_enum, default_value_t = SolveForArg::Auto)]
    pub solve_for: SolveForArg,

    /// Uncertainty method for the fitted covariance (same spelling and
    /// values as `propagate --uncertainty-method`). The fit is first-order
    /// by construction: `first-order` is delivered and `auto` resolves to
    /// it (reported on the fit's warnings); `second-order`, `sigma-point`
    /// and `monte-carlo` are refused by name rather than downgraded.
    #[arg(long, value_enum, default_value_t = UncertaintyMethodArg::FirstOrder)]
    pub uncertainty_method: UncertaintyMethodArg,

    /// Form the expansion index of the row the fit delivers at a date outside
    /// its data hull. Off by default: only `--uncertainty-method auto` forms
    /// it, so a default fit does not pay for a second-order run. The index
    /// says whether the delivered first-order covariance still describes the
    /// distribution at that date; forming it costs one extra second-order
    /// propagation of the orbit, and without it the row reads "no curvature
    /// propagated". A date inside the hull flies nothing, so the flag does
    /// nothing there. No value changes. Runs in-process; the daemon fast path
    /// is skipped when this is set.
    #[arg(long)]
    pub assess_expansion_validity: bool,

    /// SRP area-to-mass ratio AMRAT (m²/kg), the fittable SRP parameter.
    /// Priors the SRP slot on the seed orbit. Required with
    /// `--solve-for amrat` or `--solve-for non-grav-amrat`.
    #[arg(long)]
    pub amrat: Option<f64>,

    /// SRP radiation coefficient Cr for the AMRAT prior (default 1.0 when
    /// `--amrat` is given). Used with `--solve-for amrat` or
    /// `--solve-for non-grav-amrat`.
    #[arg(long)]
    pub cr: Option<f64>,

    /// Prior variance on AMRAT ((m²/kg)²), which opens the AMRAT column in the
    /// refine. Required with `--solve-for amrat` or
    /// `--solve-for non-grav-amrat`.
    #[arg(long)]
    pub amrat_variance: Option<f64>,

    /// Non-grav time delay DT (days), the fittable delay parameter. Priors
    /// the DT value on the seed orbit; omit to keep the seed's fitted value.
    /// Used with `--solve-for dt`.
    #[arg(long)]
    pub dt: Option<f64>,

    /// Prior variance on the non-grav time delay DT (days²), which opens the DT
    /// column in the refine. Required with `--solve-for dt`.
    #[arg(long)]
    pub dt_variance: Option<f64>,

    /// Number of thrust Δv segments to solve (0 = none): the first N arcs of
    /// `--thrust-arcs`, whose burn windows must be bracketed by observations.
    /// Needs `--thrust-arcs` (the burns to solve) and `--thrust-variance` (the
    /// prior that opens their columns).
    #[arg(long, default_value = "0")]
    pub thrust_segments: u32,

    /// JSON file holding the burn record of the object (the file `propagate
    /// --thrust-arcs` reads): its thrust arcs, the Δv corrections to start
    /// from and the frame they are stated in. The fit flies the record from
    /// its seed orbit. The file belongs to one object: observations of more
    /// than one are refused by name. Runs in this process.
    #[arg(long, value_name = "FILE")]
    pub thrust_arcs: Option<PathBuf>,

    /// Prior variance on each Δv component of every solved burn ((au/day)^2),
    /// the diagonal of the prior on the seed's joint that opens the burn
    /// columns. Required with `--thrust-segments`.
    #[arg(long, value_name = "VARIANCE")]
    pub thrust_variance: Option<f64>,

    /// Write the burn record the fit delivers (the arcs, the solved
    /// corrections and their frame) to this JSON file, in the format
    /// `--thrust-arcs` reads. A fit that solved burns and is given no such
    /// option says so.
    #[arg(long, value_name = "FILE")]
    pub thrust_output: Option<PathBuf>,

    /// Solve a per-station RA/Dec bias for every station with enough
    /// observations, and the TT minus UT1 window offsets of rows below the
    /// Earth-orientation floor, marginalised over the orbit. Writes
    /// `nuisance_covariance` and `tt_minus_ut1_offsets` beside the summary.
    #[arg(long)]
    pub fit_station_biases: bool,

    /// Run a post-OD photometric H/G fit over the arc's magnitudes.
    #[arg(long)]
    pub photometry: bool,

    /// Supply a band→V conversion for the photometric fit, as
    /// `CODE=OFFSET:SIGMA` (e.g. `--band-conversion Lu=-1.41:0.30`).
    /// Repeatable. Each entry replaces a code the built-in MPC Magnitude
    /// Bands table carries or adds one it does not (the LSST
    /// `Lu Lg Lr Li Lz Ly` carry no default and are refused by name until
    /// supplied). Requires `--photometry`.
    #[arg(long = "band-conversion", value_name = "CODE=OFFSET:SIGMA")]
    pub band_conversion: Vec<String>,

    /// Extra SPK kernels.
    #[command(flatten)]
    pub spk: SpkArgs,

    /// Output directory. Receives `fitted_orbits.<format>` (one row per
    /// delivered object), `fit_summary.parquet` AND `fit_summary.csv`
    /// (one row per input object, delivered or failed), and
    /// `residuals.<format>` (every delivered fit's residuals, tagged
    /// with their object_id).
    #[arg(long, default_value = ".")]
    pub out_dir: PathBuf,

    /// Output file format for the fitted orbits + residuals. The
    /// per-object `fit_summary` is always written as both parquet and
    /// CSV regardless of this setting, so it can be read at a terminal
    /// without a parquet tool.
    #[arg(long, value_enum, default_value_t = OutputFormat::Parquet)]
    pub format: OutputFormat,

    /// Weighting, error law, outlier rejection and debiasing.
    #[command(flatten)]
    pub controls: Box<super::fit_controls::FitControlArgs>,

    /// Every other fit setting: integration, frame, origin, epoch, initial
    /// orbit determination, convergence, escalation, acceptability, station
    /// biases and photometry.
    #[command(flatten)]
    pub settings: Box<super::fit_settings::FitSettingArgs>,
}

impl DetermineArgs {
    /// The iteration cap: the one given, else the engine's own.
    pub fn max_iterations(&self) -> u32 {
        self.max_iterations
            .unwrap_or_else(|| empyrean::ODConfig::default().max_iterations)
    }
}

/// Non-grav time delay ΔT axis: bit 3 of the packed-joint axis table
/// (only alongside the Marsden axes, bits 0-2).
const DT_AXIS_BIT: u32 = 3;
/// SRP area-to-mass-ratio axis: bit 4 of the packed-joint axis table.
const AMRAT_AXIS_BIT: u32 = 4;
/// First thrust axis: bit 5 + 3·s + c of the packed-joint axis table is the
/// Δv component c (x/y/z) of burn s.
const THRUST_AXIS_BIT: u32 = 5;

/// Append parameter axes to a packed joint as diagonal prior variances
/// (zero cross terms), preserving everything the seed already carries.
///
/// This is how the refine opens a parameter column now that the per-param
/// `amrat_variance` / `dt_variance` fields are gone: the variance on a
/// parameter's own diagonal is the prior that opens its column. Append-only:
/// each new axis bit must exceed every bit already present, because the
/// packed columns are ordered by ascending axis bit. That holds for the
/// CLI's axes: the ΔT (bit 3) and AMRAT (bit 4) axes always follow the
/// Marsden axes (bits 0-2) a seed may carry, so a new column lands at the
/// end of the triangle. A bit already present, or one that would not
/// append after the seed's highest bit, is refused by name rather than
/// misplaced.
// Packed-triangle index arithmetic with mirrored (i, j)/(j, i) assignment;
// the explicit indices carry the symmetry an iterator form would obscure,
// the same shape as the wrapper's `PackedJoint::state_block`.
#[allow(clippy::needless_range_loop)]
fn append_prior_axes(
    base: &empyrean::PackedJoint,
    new_axes: &[(u32, f64)],
) -> Result<empyrean::PackedJoint> {
    use empyrean::{AxisLayout, PackedJoint};

    let mut axes = new_axes.to_vec();
    axes.sort_by_key(|&(bit, _)| bit);
    let max_present = (0..32u32)
        .rev()
        .find(|b| base.layout.present & (1 << b) != 0);
    for &(bit, _) in &axes {
        if base.layout.present & (1 << bit) != 0 {
            anyhow::bail!("parameter axis bit {bit} is already present on the seed joint");
        }
        if let Some(m) = max_present
            && bit <= m
        {
            anyhow::bail!(
                "parameter axis bit {bit} would not append after the seed's highest present \
                 bit {m} (packed columns are ordered by ascending axis bit)"
            );
        }
    }

    let old_w = base.width as usize;
    let new_w = old_w + axes.len();
    // Expand the seed's packed lower triangle to a dense symmetric matrix,
    // then set the new parameter diagonals and re-pack.
    let mut full = vec![vec![0.0f64; new_w]; new_w];
    for i in 0..old_w {
        for j in 0..=i {
            let idx = i * (i + 1) / 2 + j;
            let v = base.tri.get(idx).copied().unwrap_or(0.0);
            full[i][j] = v;
            full[j][i] = v;
        }
    }
    for (k, &(_, var)) in axes.iter().enumerate() {
        full[old_w + k][old_w + k] = var;
    }
    let mut tri = Vec::with_capacity(new_w * (new_w + 1) / 2);
    for i in 0..new_w {
        for j in 0..=i {
            tri.push(full[i][j]);
        }
    }
    let mut present = base.layout.present;
    for &(bit, _) in &axes {
        present |= 1 << bit;
    }
    Ok(PackedJoint {
        layout: AxisLayout {
            present,
            considered: base.layout.considered,
            marginalized: base.layout.marginalized,
        },
        width: new_w as u8,
        tri,
        kind: base.kind,
        quality: base.quality,
        functional: base.functional,
        provenance: base.provenance,
        asserted_source: base.asserted_source,
        // The widened joint is one this tool built, not one the engine
        // stamped, so it carries no index.
        expansion_index: None,
    })
}

/// The `(marsden, dt, amrat)` fit axes a coarse [`SolveForArg`] expands to.
/// Shared by [`build_solve_for`] and the refine-path priming so the wide
/// solve and the priors that open its columns never drift apart.
fn solve_for_axes(mode: SolveForArg) -> (bool, bool, bool) {
    match mode {
        SolveForArg::Auto | SolveForArg::StateOnly => (false, false, false),
        SolveForArg::NonGrav => (true, false, false),
        SolveForArg::Dt => (true, true, false),
        SolveForArg::AMRAT => (false, false, true),
        SolveForArg::NonGravAMRAT => (true, false, true),
    }
}

/// Map a requested axis onto its disposition.
///
/// This CLI opens an axis or leaves it out, so it only ever produces
/// `Solved` or `Fixed`. The third disposition, `Considered` (not
/// estimated, but its prior uncertainty still reaches the posterior
/// through its measurement partials) has no flag here yet. It is a
/// distinct modelling statement rather than a shade of "off", so it
/// wants its own surface rather than an overloading of these flags.
fn disposition(requested: bool) -> empyrean::ParamDisposition {
    if requested {
        empyrean::ParamDisposition::Solved
    } else {
        empyrean::ParamDisposition::Fixed
    }
}

/// Build the wrapper's `SolveForParams` from the CLI selection. Any axis
/// the coarse variants can't name (DT / AMRAT / thrust) becomes an
/// `Explicit` solve, at parity with empyrean-core.
///
/// An over-budget thrust request is refused rather than clamped: the
/// wrapper's `with_leading_thrust` returns an error instead of
/// saturating, because silently fitting three of four requested burns
/// would marginalize the fourth without a word.
fn build_solve_for(mode: SolveForArg, thrust_segments: u32) -> Result<empyrean::SolveForParams> {
    use empyrean::{SolveFor, SolveForParams};
    if mode == SolveForArg::Auto && thrust_segments == 0 {
        return Ok(SolveForParams::Auto);
    }
    let (marsden, dt, amrat) = solve_for_axes(mode);
    if !dt && !amrat && thrust_segments == 0 {
        return Ok(if marsden {
            SolveForParams::StateAndNonGrav
        } else {
            SolveForParams::StateOnly
        });
    }
    let solve_for = SolveFor {
        marsden: [disposition(marsden); 3],
        dt: disposition(dt),
        amrat: disposition(amrat),
        ..Default::default()
    }
    .with_leading_thrust(thrust_segments as usize)
    .map_err(|e| anyhow::anyhow!("--thrust-segments {thrust_segments}: {e}"))?;
    Ok(SolveForParams::Explicit(solve_for))
}

/// Reject an invocation whose prior flags don't match the requested
/// `--solve-for` axis. Two failure modes, both loud:
///   * a prior was set for an axis that isn't being solved (it would be
///     silently ignored), or
///   * a refine-path axis (DT / AMRAT) is requested without the prior
///     variance that opens its column.
///
/// Runs before any context load so a misconfigured call fails fast.
fn validate_prior_flags(args: &DetermineArgs) -> Result<()> {
    let (_marsden, dt_axis, amrat_axis) = solve_for_axes(args.solve_for);

    // Priors set without a matching axis: fail rather than silently drop a
    // value the user deliberately provided.
    if !amrat_axis {
        if args.amrat.is_some() {
            anyhow::bail!(
                "--amrat is only used with --solve-for amrat or --solve-for non-grav-amrat"
            );
        }
        if args.cr.is_some() {
            anyhow::bail!("--cr is only used with --solve-for amrat or --solve-for non-grav-amrat");
        }
        if args.amrat_variance.is_some() {
            anyhow::bail!(
                "--amrat-variance is only used with --solve-for amrat or --solve-for non-grav-amrat"
            );
        }
    }
    if !dt_axis {
        if args.dt.is_some() {
            anyhow::bail!("--dt is only used with --solve-for dt");
        }
        if args.dt_variance.is_some() {
            anyhow::bail!("--dt-variance is only used with --solve-for dt");
        }
    }

    // A requested refine-path axis needs its prior to open the column.
    if amrat_axis {
        if args.amrat.is_none() {
            anyhow::bail!(
                "an AMRAT solve requires --amrat <m^2/kg> (the SRP area-to-mass ratio to prior)"
            );
        }
        if args.amrat_variance.is_none() {
            anyhow::bail!(
                "an AMRAT solve requires --amrat-variance <(m^2/kg)^2> to open the AMRAT column"
            );
        }
    }
    if dt_axis && args.dt_variance.is_none() {
        anyhow::bail!("--solve-for dt requires --dt-variance <days^2> to open the DT column");
    }
    if (dt_axis || amrat_axis || args.thrust_segments > 0)
        && args.settings.seed_prior == Some(super::fit_settings::SeedPriorArg::StartingPoint)
    {
        anyhow::bail!(
            "--seed-prior starting-point contradicts --solve-for dt, amrat and non-grav-amrat \
             and --thrust-segments: their second pass reads the declared variances as priors \
             (seed-prior parameters)"
        );
    }
    validate_thrust_flags(args)
}

/// Refuse a burn request that names a burn it cannot fly or a prior it
/// cannot place, before any expensive work: `--thrust-segments` with no
/// record to solve, a prior variance with nothing to open, and an output with
/// no record to write.
fn validate_thrust_flags(args: &DetermineArgs) -> Result<()> {
    if args.thrust_segments > 0 && args.thrust_arcs.is_none() {
        anyhow::bail!(
            "--thrust-segments {} solves the Δv of burns, and no burn is given: add \
             --thrust-arcs FILE, the JSON record of the object's thrust arcs, the Δv \
             corrections to start from and their frame (the file `propagate --thrust-arcs` reads)",
            args.thrust_segments
        );
    }
    if args.thrust_segments == 0 && args.thrust_variance.is_some() {
        anyhow::bail!("--thrust-variance is only used with --thrust-segments");
    }
    if let Some(v) = args.thrust_variance
        && !(v.is_finite() && v > 0.0)
    {
        anyhow::bail!("--thrust-variance must be a positive, finite variance; got {v}");
    }
    if args.thrust_output.is_some() && args.thrust_arcs.is_none() {
        anyhow::bail!(
            "--thrust-output writes the burn record of a fit, and no burn is given: add \
             --thrust-arcs FILE"
        );
    }
    Ok(())
}

/// The burn record named by `--thrust-arcs`, read by the reader `propagate`
/// uses, and checked against what the fit will solve: every burn the fit
/// solves must be an arc of the file with a Δv correction to start from and a
/// frame to state it in. `None` when no file is named.
pub(crate) fn load_thrust_record(args: &DetermineArgs) -> Result<Option<empyrean::ThrustParams>> {
    let Some(path) = &args.thrust_arcs else {
        return Ok(None);
    };
    let record = crate::io::thrust_input::load_thrust_params(path)?;
    let solved = args.thrust_segments as usize;
    if solved > record.arcs.len() {
        anyhow::bail!(
            "--thrust-segments {solved} solves the first {solved} burns, and {} holds {} arc(s)",
            path.display(),
            record.arcs.len()
        );
    }
    if solved > record.dv_corrections.len() {
        anyhow::bail!(
            "--thrust-segments {solved} solves the Δv corrections of the first {solved} burns \
             from the values {} gives, and it gives {}: state a \"dv_corrections\" entry per \
             solved arc (the start of the solve, [0, 0, 0] for none) and the \"dv_frame\" they \
             are in",
            path.display(),
            record.dv_corrections.len()
        );
    }
    Ok(Some(record))
}

/// Refuse a burn record given to the observations of more than one object:
/// the file belongs to one object, and every other would be fitted against a
/// burn that is not its own.
pub(crate) fn require_one_object(
    args: &DetermineArgs,
    observations: &empyrean::Observations,
) -> Result<()> {
    let Some(path) = &args.thrust_arcs else {
        return Ok(());
    };
    let mut ids: Vec<String> = observations
        .iter()
        .filter_map(|o| o.object_id().map(str::to_owned))
        .chain(
            observations
                .radar()
                .into_iter()
                .filter_map(|r| r.object_id().map(str::to_owned)),
        )
        .collect();
    ids.sort();
    ids.dedup();
    if ids.len() > 1 {
        anyhow::bail!(
            "--thrust-arcs {} belongs to one object, and {} carries observations of {}: {}. Give \
             it the observations of the object whose burns it records",
            path.display(),
            args.ades_file.display(),
            ids.len(),
            ids.join(", ")
        );
    }
    Ok(())
}

/// After the fit: write the burn record it delivered to `--thrust-output`, or,
/// when it solved burns and was asked for no file, say so on one line.
pub(crate) fn report_thrust_record(results: &DetermineResults, args: &DetermineArgs) -> Result<()> {
    for (object_id, fit) in results.delivered() {
        let solved = fit
            .dispositions
            .thrust
            .iter()
            .filter(|d| d.is_solved())
            .count();
        match (&args.thrust_output, &fit.orbit.thrust) {
            (Some(path), Some(record)) => {
                crate::io::thrust_input::write_thrust_params(path, record)?;
                eprintln!(
                    "  Thrust record of {object_id}: {} ({} arc(s), {solved} solved)",
                    path.display(),
                    record.arcs.len()
                );
            }
            (Some(path), None) => eprintln!(
                "  Thrust record of {object_id}: not written to {}: the fit delivered no burn \
                 record",
                path.display()
            ),
            (None, _) if solved > 0 => eprintln!(
                "  The fit of {object_id} solved {solved} burn(s); add --thrust-output FILE to \
                 write the solved record, the file --thrust-arcs reads"
            ),
            (None, _) => {}
        }
    }
    Ok(())
}

/// Observations belonging to one ADES object.
///
/// The engine groups a batch by `permID` → `provID` → `trkSub`; this
/// partitions the same way (via [`empyrean::Observation::object_id`]) so
/// the per-object slice the refine path fits is exactly the slice the
/// determine pass fitted.
pub(crate) fn observations_for_object(
    all: &empyrean::Observations,
    object_id: &str,
) -> Result<empyrean::Observations> {
    let optical: Vec<empyrean::Observation> = all
        .iter()
        .filter(|o| o.object_id() == Some(object_id))
        .collect();
    let radar: Vec<empyrean::RadarObservation> = all
        .radar()
        .into_iter()
        .filter(|r| r.object_id() == Some(object_id))
        .collect();
    empyrean::Observations::from_arrays(&optical, &radar)
        .with_context(|| format!("failed to slice observations for object {object_id}"))
}

/// Run the determine → prime → refine two-pass used when a refine-path axis
/// (DT or AMRAT) is requested. Pass 1 is the coarse batch solve *without*
/// that axis; the priors from the flags are then attached to each delivered
/// object's re-feedable `result.orbit`, and pass 2 is the wide Bayesian
/// refine of that object against **its own** observations.
///
/// Assumes [`validate_prior_flags`] has already accepted `args`, so the
/// required prior flags for the requested axes are present.
/// Parse the repeatable `--band-conversion CODE=OFFSET:SIGMA` specs into a
/// [`empyrean::BandConversions`] layered onto the MPC Magnitude Bands
/// table. Each spec replaces a code the table carries or adds one it does
/// not; a malformed spec is a loud refusal naming the offending value.
fn parse_band_conversions(specs: &[String]) -> Result<empyrean::BandConversions> {
    let mut table = empyrean::BandConversions::default();
    for spec in specs {
        let (code, rest) = spec.split_once('=').ok_or_else(|| {
            anyhow::anyhow!("--band-conversion {spec:?}: expected CODE=OFFSET:SIGMA")
        })?;
        let (offset, sigma) = rest.split_once(':').ok_or_else(|| {
            anyhow::anyhow!(
                "--band-conversion {spec:?}: expected CODE=OFFSET:SIGMA (missing :SIGMA)"
            )
        })?;
        let code = code.trim();
        if code.is_empty() {
            anyhow::bail!("--band-conversion {spec:?}: CODE is empty");
        }
        let offset_to_v: f64 = offset.trim().parse().map_err(|_| {
            anyhow::anyhow!("--band-conversion {spec:?}: offset {offset:?} is not a number")
        })?;
        let sigma: f64 = sigma.trim().parse().map_err(|_| {
            anyhow::anyhow!("--band-conversion {spec:?}: sigma {sigma:?} is not a number")
        })?;
        table = table.with(code, empyrean::BandConversion { offset_to_v, sigma });
    }
    Ok(table)
}

/// The photometry config for a run: `None` unless `--photometry` is set,
/// otherwise the engine defaults carrying any `--band-conversion` entries.
/// `--band-conversion` without `--photometry` is a loud refusal: the band
/// table is only read by the photometric fit.
/// The fit's configuration: the engine's default, with every option the
/// command line gave. `solve_for` is the one the pass being built solves for.
fn fit_config(
    args: &DetermineArgs,
    solve_for: empyrean::SolveForParams,
) -> Result<empyrean::ODConfig> {
    let mut cfg = empyrean::ODConfig {
        force_model: args.force_model.to_empyrean(),
        max_iterations: args.max_iterations(),
        solve_for,
        photometry: photometry_config(args)?,
        uncertainty_method: args.uncertainty_method.to_empyrean(),
        assess_expansion_validity: args.assess_expansion_validity,
        fit_station_biases: args.fit_station_biases,
        weighting: args.controls.weighting_config()?,
        rejection: args.controls.rejection_config()?,
        debiasing: args.controls.debiasing_config()?,
        ..empyrean::ODConfig::default()
    };
    args.settings.apply(&mut cfg, fit_context(args))?;
    Ok(cfg)
}

/// What the rest of the command line decides about which settings apply.
fn fit_context(args: &DetermineArgs) -> super::fit_settings::FitContext {
    super::fit_settings::FitContext {
        solve_for_auto: args.solve_for == SolveForArg::Auto,
        fit_station_biases: args.fit_station_biases,
        photometry: args.photometry,
    }
}

fn photometry_config(args: &DetermineArgs) -> Result<Option<empyrean::PhotometryConfig>> {
    if !args.photometry {
        if !args.band_conversion.is_empty() {
            anyhow::bail!(
                "--band-conversion requires --photometry: the band→V table is only read by \
                 the post-OD photometric fit"
            );
        }
        return Ok(None);
    }
    Ok(Some(empyrean::PhotometryConfig {
        band_conversions: parse_band_conversions(&args.band_conversion)?,
        ..empyrean::PhotometryConfig::default()
    }))
}

/// Attach the priors of a refine-path solve (DT, AMRAT) to a seed orbit: the
/// variance of each opened axis rides the orbit's packed joint, and the value
/// rides the orbit. An orbit solved state-only passes through unchanged.
/// Assumes [`validate_prior_flags`] accepted `args`.
pub(crate) fn prime_seed(
    seed: &empyrean::Orbit,
    object_id: &str,
    args: &DetermineArgs,
    thrust: Option<&empyrean::ThrustParams>,
) -> Result<empyrean::Orbit> {
    let (_marsden, dt_axis, amrat_axis) = solve_for_axes(args.solve_for);
    // Prime: attach the requested priors to the seed orbit. The prior
    // variance is the trigger that opens each wide column in the refine.
    // Under 0.11.0 a parameter's prior variance rides the seed orbit's
    // packed joint (the AMRAT axis = bit 4, the non-grav ΔT axis = bit 3),
    // the removed `amrat_variance` / `dt_variance` fields had no home.
    // The parameter VALUE still rides `with_srp` / `with_non_grav_dt`;
    // only its prior variance moved onto the joint. Collect the requested
    // axes and append them once, in ascending bit order, to whatever the
    // seed already carries (state-only, or state + Marsden).
    let mut primed = seed.clone();
    let mut prior_axes: Vec<(u32, f64)> = Vec::new();
    if amrat_axis {
        // Present by construction: validate_prior_flags required both.
        let amrat = args
            .amrat
            .expect("validate_prior_flags requires --amrat for an AMRAT solve");
        let amrat_variance = args
            .amrat_variance
            .expect("validate_prior_flags requires --amrat-variance for an AMRAT solve");
        primed = primed.with_srp(amrat, args.cr.unwrap_or(1.0));
        prior_axes.push((AMRAT_AXIS_BIT, amrat_variance));
    }
    if dt_axis {
        let dt_variance = args
            .dt_variance
            .expect("validate_prior_flags requires --dt-variance for a DT solve");
        // Use the supplied DT as the value prior when given; otherwise keep
        // whatever the seed carries (None from a StateAndNonGrav pass 1).
        if let Some(dt) = args.dt {
            primed = primed.with_non_grav_dt(Some(dt));
        }
        prior_axes.push((DT_AXIS_BIT, dt_variance));
    }
    // The burn record rides the orbit; the prior on each solved burn rides the
    // joint's thrust axes, one diagonal 3x3 per segment (axis bit 5 + 3s + c).
    if let Some(record) = thrust {
        primed = primed.with_thrust(Some(record.clone()));
        // A seeded fit hands the record back on the orbit whose id is the object's.
        if primed.orbit_id.is_none() {
            primed.orbit_id = Some(object_id.to_string());
        }
        if args.thrust_segments > 0 {
            // A seed that is itself a burn fit already carries the burns'
            // posterior on its joint: that is their prior, and a second one is
            // refused, not stacked. A seed without it needs the variance.
            let bits = THRUST_AXIS_BIT..THRUST_AXIS_BIT + 3 * args.thrust_segments;
            let present = seed.covariance.as_ref().map_or(0, |j| j.layout.present);
            let carried = bits.clone().filter(|b| present & (1 << b) != 0).count();
            match (carried, args.thrust_variance) {
                (0, Some(variance)) => {
                    for bit in bits {
                        prior_axes.push((bit, variance));
                    }
                }
                (0, None) => anyhow::bail!(
                    "--thrust-segments {} requires --thrust-variance <(au/day)^2>, the prior \
                     variance on each Δv component that opens the burn columns: the seed orbit \
                     of {object_id} carries no burn axes on its covariance",
                    args.thrust_segments
                ),
                (n, None) if n == bits.len() => {}
                (n, Some(_)) if n == bits.len() => anyhow::bail!(
                    "--thrust-variance is refused: the seed orbit of {object_id} already carries \
                     the burn axes of its first {} burn(s) on its covariance, and that posterior \
                     is their prior; drop --thrust-variance",
                    args.thrust_segments
                ),
                (n, _) => anyhow::bail!(
                    "the seed orbit of {object_id} carries {n} of the {} Δv axes of the first {} \
                     burn(s): give it all of them or none",
                    bits.len(),
                    args.thrust_segments
                ),
            }
        }
    }
    if !prior_axes.is_empty() {
        let base = primed.covariance.clone().ok_or_else(|| {
            anyhow::anyhow!(
                "seed orbit for {object_id} carries no covariance to prior the requested \
                 parameter axis onto"
            )
        })?;
        primed = primed.with_covariance(append_prior_axes(&base, &prior_axes)?);
    }
    Ok(primed)
}

fn run_refine_path(
    ctx: &empyrean::Context,
    observations: &empyrean::Observations,
    args: &DetermineArgs,
) -> Result<DetermineResults> {
    use empyrean::{DetermineEntry, DetermineFailure, DetermineFailureKind};

    let (marsden, _, _) = solve_for_axes(args.solve_for);
    let thrust = load_thrust_record(args)?;

    // Pass 1: the coarse solve WITHOUT the refine-path axis: state, plus the
    // Marsden non-grav when the wide solve needs it. Its `result.orbit`
    // re-feeds as a Cartesian orbit carrying state + covariance (and the
    // fitted non-grav 3×3 covariance when Marsden was solved), which is what
    // primes the non-grav column for a DT refine.
    let base_solve = if marsden {
        empyrean::SolveForParams::StateAndNonGrav
    } else {
        empyrean::SolveForParams::StateOnly
    };
    let base_config = fit_config(args, base_solve)?;
    eprintln!(
        "  Pass 1 (seed): {}",
        if marsden {
            "state + non-grav"
        } else {
            "state-only"
        }
    );
    let seeds = ctx
        .determine(observations, None, &base_config)
        .map_err(crate::commands::with_orbit_context)
        .context("refine-path pass 1 (seed solve) failed")?;

    // The second pass is a determination that starts from the primed seed and
    // reads the variances the seed declares as priors on the opened axes.
    let mut wide_config = fit_config(args, build_solve_for(args.solve_for, args.thrust_segments)?)?;
    wide_config.seed_prior = empyrean::SeedPrior::Parameters;
    eprintln!(
        "  Pass 2 (seeded fit): opening the requested column(s) for {} object(s)",
        seeds.delivered_count()
    );

    // Pass 2 runs per object. A seed that failed in pass 1 keeps its own
    // failure; it is never replaced by a refine error it never reached.
    let mut entries: Vec<DetermineEntry> = Vec::with_capacity(seeds.len());
    for entry in seeds.iter() {
        let object_id = entry.object_id.clone();
        let seed = match &entry.outcome {
            Ok(fit) => fit,
            Err(failure) => {
                entries.push(DetermineEntry {
                    object_id,
                    outcome: Err(failure.clone()),
                });
                continue;
            }
        };

        let primed = prime_seed(&seed.orbit, &object_id, args, thrust.as_ref())?;

        let object_obs = observations_for_object(observations, &object_id)?;
        let outcome = match ctx.determine(
            &object_obs,
            Some(std::slice::from_ref(&primed)),
            &wide_config,
        ) {
            // One object in, one entry out: its own outcome, success or failure.
            Ok(batch) => match batch.iter().next() {
                Some(e) => e.outcome.clone(),
                None => Err(DetermineFailure {
                    object_id: object_id.clone(),
                    message: "seeded fit returned no entry for the object".to_string(),
                    kind: DetermineFailureKind::OD,
                    od_error: None,
                    iod_error: None,
                    category: None,
                    od_detail: None,
                }),
            },
            Err(e) => Err(DetermineFailure {
                object_id: object_id.clone(),
                message: format!("seeded fit failed: {}", e.message),
                kind: DetermineFailureKind::OD,
                od_error: None,
                iod_error: None,
                category: None,
                od_detail: None,
            }),
        };
        entries.push(DetermineEntry { object_id, outcome });
    }

    Ok(DetermineResults::from_entries(
        entries,
        seeds.unmatched_orbit_ids().to_vec(),
    ))
}

/// Print the per-object outcome table, then list the failures.
///
/// The table is the command's primary human output: one line per object
/// the batch attempted, so a partially successful run reads as such
/// rather than as a success with a shorter orbit file.
fn report_batch(results: &DetermineResults) {
    eprintln!(
        "\n  {:<16} {:>9} {:>5} {:>8} {:>8} {:>6} {:>6} {:>7} {:>7}",
        "Object", "Converged", "Iter", "RMS_RA\"", "RMS_Dec\"", "Obs", "Sel", "Fit", "Extrap"
    );
    eprintln!("  {}", "-".repeat(84));
    for entry in results.iter() {
        match &entry.outcome {
            Ok(fit) => {
                let s = &fit.summary;
                eprintln!(
                    "  {:<16} {:>9} {:>5} {:>8.2} {:>8.2} {:>6} {:>6} {:>7} {:>7}",
                    entry.object_id,
                    if fit.converged { "yes" } else { "no" },
                    fit.iterations,
                    s.rms_ra_arcsec,
                    s.rms_dec_arcsec,
                    s.num_obs,
                    s.num_selected,
                    yes_no(fit.acceptability.fit_acceptable),
                    yes_no(fit.acceptability.extrapolation_acceptable),
                );
            }
            Err(_) => {
                eprintln!(
                    "  {:<16} {:>9} {:>5} {:>8} {:>8} {:>6} {:>6} {:>7} {:>7}",
                    entry.object_id, "FAILED", "-", "-", "-", "-", "-", "-", "-"
                );
            }
        }
    }

    // What each delivered fit warns about, and the other solutions its
    // window held: a fit that warns or is ambiguous says so on screen.
    for line in warning_lines(results) {
        eprintln!("{line}");
    }

    // A fit asked for a date outside its data was solved at its own epoch and
    // flown to the date: say so, with the kind of row it delivers and the
    // destruction probability at each encounter on the way.
    for line in delivery_lines(results) {
        eprintln!("{line}");
    }

    // Failures last and in full, so they are the last thing on screen.
    let failures: Vec<_> = results.failures().collect();
    if !failures.is_empty() {
        eprintln!(
            "\n  {} of {} object(s) produced no orbit:",
            failures.len(),
            results.len()
        );
        for f in failures {
            eprintln!("    {}: {}", f.object_id, f.message);
            if let Some(cause) = &f.iod_error {
                eprintln!("      initial orbit cause: {}", cause.describe());
            }
            if let Some(detail) = &f.od_detail {
                eprintln!("      cause: {}", detail.describe());
            }
            if let Some(category) = &f.category {
                eprintln!(
                    "      category: {} ({})",
                    category.name(),
                    category.error_code()
                );
            }
        }
    }
    if !results.unmatched_orbit_ids().is_empty() {
        eprintln!(
            "\n  {} seed orbit(s) matched no observations and constrained nothing: {}",
            results.unmatched_orbit_ids().len(),
            results.unmatched_orbit_ids().join(", ")
        );
    }
}

/// One line per fit whose orbit was transported to a date outside its data:
/// the epoch it was solved at, the covariance kind the delivered row carries,
/// why `Auto` chose it and the destruction probability at each encounter on
/// the way.
fn delivery_lines(results: &DetermineResults) -> Vec<String> {
    let mut lines = Vec::new();
    for (object_id, fit) in results.delivered() {
        let empyrean::Delivery::Transported {
            kind,
            auto_basis,
            possible_destructions,
        } = &fit.delivery
        else {
            continue;
        };
        let fit_epoch = fit
            .fit_epoch
            .mjd_tdb()
            .map_or("unknown".to_string(), |v| format!("{v:.6}"));
        let mut line = format!(
            "  {object_id}: solved at MJD TDB {fit_epoch}, delivered as the engine's flight of that \
             posterior ({} covariance)",
            kind.name()
        );
        if let Some(b) = auto_basis {
            line.push_str(&format!("; auto basis {}", b.base.name()));
            if let Some(c) = &b.climb {
                line.push_str(&format!(", climbed by {}", c.name()));
            }
        }
        lines.push(line);
        for d in possible_destructions {
            let probability = |v: f64| {
                if v.is_finite() {
                    format!("{v:.4}")
                } else {
                    "not measured".to_string()
                }
            };
            lines.push(format!(
                "    the {} encounter at MJD TDB {} destroyed the object with probability {} (at most {})",
                d.body,
                d.encounter_epoch
                    .mjd_tdb()
                    .map_or("unknown".to_string(), |v| format!("{v:.4}")),
                probability(d.destruction_probability),
                probability(d.destruction_probability_upper),
            ));
        }
    }
    lines
}

/// One line per warning of each delivered fit, and one per object whose
/// initial-orbit window held other solutions. Empty when nothing warns.
fn warning_lines(results: &DetermineResults) -> Vec<String> {
    let mut lines = Vec::new();
    for (object_id, fit) in results.delivered() {
        for w in &fit.od_warnings {
            lines.push(format!("  warning: {object_id}: {}", w.message));
        }
        let sm = &fit.summary;
        if sm.num_radar_selected + sm.num_radar_rejected > 0 {
            lines.push(format!(
                "  note: {object_id}: radar rows kept {}, rejected {}; chi-square optical {:.3} ({} dof), radar {:.3}",
                sm.num_radar_selected, sm.num_radar_rejected, sm.optical_chi2, sm.optical_dof, sm.radar_chi2
            ));
        }
        if !fit.not_debiased.is_empty() {
            let reasons: Vec<String> = fit
                .not_debiased
                .iter()
                .map(|c| format!("{} {}", c.reason.name(), c.n_obs))
                .collect();
            lines.push(format!(
                "  note: {object_id}: optical rows not debiased: {}",
                reasons.join(", ")
            ));
        }
        if let Some(sel) = &fit.non_grav_selection {
            let mut line = format!(
                "  note: {object_id}: captured-object model: capture {}; delivered {}",
                sel.capture.name(),
                sel.delivered.name()
            );
            if let Some(k) = &fit.cr_area_to_mass {
                line.push_str(&format!(
                    "; C_R A/m = {:.6e} +/- {:.2e} m^2/kg",
                    k.value, k.sigma
                ));
            }
            lines.push(line);
        }
        if let Some(why) = fit.acceptability.why_not_acceptable() {
            lines.push(format!(
                "  note: {object_id}: the fit is not acceptable: {why}"
            ));
        }
        if let Some(alternates) = &fit.alternate_solutions
            && !alternates.is_empty()
        {
            lines.push(format!(
                "  note: {object_id}: the initial orbit's window held {} other solution(s) flown through the arc; see the alternate solutions of the result",
                alternates.len()
            ));
        }
    }
    lines
}

fn yes_no(v: bool) -> &'static str {
    if v { "yes" } else { "no" }
}

/// What each delivered fit was weighted and rejected with, as the engine
/// recorded it (read off the fit, not the request): the published table, the
/// sigma policy, the nightly layer or its absence, and the rejection gate.
fn report_weighting_used(results: &DetermineResults) {
    for (object_id, fit) in results.delivered() {
        let w = &fit.weighting_used;
        let nightly = match &w.nightly {
            Some(n) => format!(
                "{} law, gap {} d, {}",
                n.scheme.name(),
                n.max_gap_days,
                n.scope.name()
            ),
            None => "none".to_string(),
        };
        eprintln!(
            "  {object_id}: weights {} (sigma policy {}), nightly layer {}, rejection {}, {} pass(es)",
            w.table.name(),
            w.sigma_policy.name(),
            nightly,
            fit.rejection_name(),
            fit.rejection_passes,
        );
    }
}

/// Per-object wide-fitting readback for the axes that were solved. Each
/// line appears only when that axis was actually solved; a missing line
/// reads as "not recovered", never a zero.
fn report_wide_axes(results: &DetermineResults) {
    for (object_id, fit) in results.delivered() {
        let mut printed_header = false;
        let header = |printed: &mut bool| {
            if !*printed {
                eprintln!("\n  {object_id}:");
                *printed = true;
            }
        };
        if let Some(sc) = &fit.solved_covariance {
            header(&mut printed_header);
            eprintln!("    Solved covariance width: {}", sc.width);
        }
        if let Some(sig) = &fit.non_grav_significance {
            header(&mut printed_header);
            match (&sig.unscored_message, sig.statistic, sig.critical) {
                (Some(why), _, _) => {
                    eprintln!("    Wider fit: not judged ({}); {}", sig.test.as_str(), why)
                }
                (None, Some(stat), Some(crit)) => eprintln!(
                    "    Wider fit: {} statistic {stat:.2} against {crit:.2} at level {:e}; {}",
                    sig.test.as_str(),
                    sig.level,
                    if sig.delivered {
                        "delivered with its coefficients solved"
                    } else {
                        "not delivered"
                    }
                ),
                _ => eprintln!(
                    "    Wider fit: {} judged; {}",
                    sig.test.as_str(),
                    if sig.delivered {
                        "delivered"
                    } else {
                        "not delivered"
                    }
                ),
            }
        }
        if fit.geodesic_declines.count > 0
            && let Some(last) = &fit.geodesic_declines.last
        {
            header(&mut printed_header);
            eprintln!(
                "    Geodesic correction declined {} time(s); last: {}",
                fit.geodesic_declines.count,
                last.name()
            );
        }
        if !fit.tt_minus_ut1_offsets.is_empty() {
            header(&mut printed_header);
            for o in &fit.tt_minus_ut1_offsets {
                eprintln!(
                    "    TT-UT1 window {}: {:+.4} +/- {:.4} s ({} of {} rows fit)",
                    o.window_index, o.offset_s, o.sigma_s, o.n_rows_fit, o.n_rows
                );
            }
        }
        if let Some(dt) = fit.dt_delta {
            header(&mut printed_header);
            eprintln!("    Non-grav time delay  ΔDT = {dt:.4} d");
        }
        if let Some(a) = fit.amrat_delta {
            header(&mut printed_header);
            eprintln!("    SRP AMRAT correction     = {a:.4e} m^2/kg");
        }
        // Indexed by DECLARED segment, so an entry is `None` where that
        // burn was not solved. Printing zeros there would read as a
        // fitted correction of exactly zero, which is a result the fit
        // never produced.
        for (i, dv) in fit.thrust_delta_m_per_s.iter().enumerate() {
            header(&mut printed_header);
            match dv {
                Some(dv) => eprintln!(
                    "    Thrust dv[{i}] = [{:.3}, {:.3}, {:.3}] m/s",
                    dv[0], dv[1], dv[2]
                ),
                None => eprintln!("    Thrust dv[{i}] = not solved"),
            }
        }
        if let Some(ph) = &fit.photometry {
            header(&mut printed_header);
            // Honest 1σ on H from the fit's parameter covariance (H is slot 0).
            let h_sigma = ph.covariance.map(|c| c[0][0].sqrt());
            eprintln!(
                "{}",
                photometry_line(
                    ph.model_used,
                    ph.h,
                    h_sigma,
                    ph.slope1,
                    ph.slope2,
                    ph.reduced_chi2
                )
            );
        }
    }
}

/// The photometry line of a fit's report: H (with its 1σ when the fit has
/// one) and the slope parameters of the model actually fitted, each under its
/// own name: `G` for HG, `G12` for HG12, `G1` and `G2` for HG1G2, none for
/// the H-only model (its slope is fixed, not fitted).
fn photometry_line(
    model: empyrean::PhotometryModel,
    h: f64,
    h_sigma: Option<f64>,
    slope1: f64,
    slope2: f64,
    reduced_chi2: f64,
) -> String {
    use empyrean::PhotometryModel as M;
    let slopes = match model {
        M::HG => format!("  G = {slope1:.3}"),
        M::HG12 => format!("  G12 = {slope1:.3}"),
        M::HG1G2 => format!("  G1 = {slope1:.3}  G2 = {slope2:.3}"),
        M::HOnly | M::Auto => String::new(),
    };
    let h = match h_sigma {
        Some(sigma) => format!("{h:.3} ± {sigma:.3}"),
        None => format!("{h:.3}"),
    };
    format!("    Photometry: H = {h}{slopes}  (model {model:?}, chi2_r {reduced_chi2:.2})")
}

/// Write the three batch artifacts.
///
/// Shared with the daemon so both paths produce byte-identical output
/// sets. Rows are emitted in the batch's `object_id` order, which the
/// engine already sorted, so the files are a deterministic function of
/// the input rather than of its row order.
pub fn write_batch_outputs(
    out_dir: &Path,
    results: &DetermineResults,
    format: OutputFormat,
) -> Result<()> {
    std::fs::create_dir_all(out_dir).context("failed to create output directory")?;

    let mut writes = output::WriteSet::default();
    let fitted_batch = batch_orbit_rows(results);
    writes.attempt(output::write_orbits(
        out_dir,
        "fitted_orbits",
        &fitted_batch,
        format,
    ));

    // The posteriors: the fit itself, at its own epoch, of every fit whose
    // orbit was transported to a date outside its data. Written only when
    // there is one; the file is what a refit, a refine or a plan reads as its
    // prior, never a transported (possibly sampled) row.
    let posteriors = batch_posterior_rows(results);
    if !posteriors.is_empty() {
        writes.attempt(output::write_orbits(
            out_dir,
            "posteriors",
            &posteriors,
            format,
        ));
    }

    // Fit summary: one row per INPUT object, delivered or not. Always
    // written in BOTH formats: parquet for downstream tooling, CSV so the
    // run can be read at a terminal without a parquet reader.
    let summary_rows = FitSummaryRow::from_results(results);
    let summary_parquet = out_dir.join("fit_summary.parquet");
    writes.attempt(
        empyrean::write_fit_summary_parquet(&summary_parquet, &summary_rows)
            .with_context(|| format!("failed to write {}", summary_parquet.display())),
    );
    let summary_csv = out_dir.join("fit_summary.csv");
    writes.attempt(
        empyrean::write_fit_summary_csv(&summary_csv, &summary_rows)
            .with_context(|| format!("failed to write {}", summary_csv.display())),
    );
    eprintln!(
        "  {} + {} ({} rows)",
        summary_parquet.display(),
        summary_csv
            .file_name()
            .unwrap_or_default()
            .to_string_lossy(),
        summary_rows.len()
    );

    // The nuisance covariance and the TT minus UT1 window offsets of every
    // delivered fit, in both formats like the summary. A run whose fits
    // solved no nuisance parameter writes the files with no rows.
    let nuisance_rows = results.nuisance_covariance_rows();
    let nuisance_parquet = out_dir.join("nuisance_covariance.parquet");
    writes.attempt(
        empyrean::write_nuisance_covariance_parquet(&nuisance_parquet, &nuisance_rows)
            .with_context(|| format!("failed to write {}", nuisance_parquet.display())),
    );
    let nuisance_csv = out_dir.join("nuisance_covariance.csv");
    writes.attempt(
        empyrean::write_nuisance_covariance_csv(&nuisance_csv, &nuisance_rows)
            .with_context(|| format!("failed to write {}", nuisance_csv.display())),
    );
    let offset_rows = results.tt_minus_ut1_offset_rows();
    let offsets_parquet = out_dir.join("tt_minus_ut1_offsets.parquet");
    writes.attempt(
        empyrean::write_tt_minus_ut1_offsets_parquet(&offsets_parquet, &offset_rows)
            .with_context(|| format!("failed to write {}", offsets_parquet.display())),
    );
    let offsets_csv = out_dir.join("tt_minus_ut1_offsets.csv");
    writes.attempt(
        empyrean::write_tt_minus_ut1_offsets_csv(&offsets_csv, &offset_rows)
            .with_context(|| format!("failed to write {}", offsets_csv.display())),
    );
    eprintln!(
        "  nuisance_covariance.parquet + csv ({} rows), tt_minus_ut1_offsets.parquet + csv ({} rows)",
        nuisance_rows.len(),
        offset_rows.len()
    );

    let residuals = batch_residual_rows(results);
    let resid_path = out_dir.join(format!("residuals.{}", format_extension(format)));
    writes.attempt(output::write_residuals(&resid_path, &residuals, format));
    eprintln!("  {} ({} rows)", resid_path.display(), residuals.len());

    writes.finish()
}

/// The fitted-orbit rows: one per DELIVERED object, identified by its
/// ADES designation. `fit.orbit` is already a re-feedable `Orbit`
/// carrying state + covariance + non-grav, so it is written as-is.
///
/// A failed object contributes no row; the orbit file is orbits. Which
/// objects are missing, and why, is `fit_summary`'s job.
fn batch_orbit_rows(results: &DetermineResults) -> OrbitBatch {
    let mut orbits = Vec::new();
    let mut orbit_ids = Vec::new();
    let mut object_ids = Vec::new();
    for (object_id, fit) in results.delivered() {
        orbits.push(fit.orbit.clone());
        orbit_ids.push(object_id.to_string());
        object_ids.push(Some(object_id.to_string()));
    }
    OrbitBatch {
        orbits,
        orbit_ids,
        object_ids,
    }
}

/// The posterior rows of the fits that were transported, in table order,
/// identified like the fitted orbits. A solved fit's posterior is its
/// fitted orbit and is not repeated.
fn batch_posterior_rows(results: &DetermineResults) -> OrbitBatch {
    let mut orbits = Vec::new();
    let mut orbit_ids = Vec::new();
    let mut object_ids = Vec::new();
    for (object_id, fit) in results.delivered() {
        if fit.delivery.is_transported() {
            orbits.push(fit.posterior.clone());
            orbit_ids.push(object_id.to_string());
            object_ids.push(Some(object_id.to_string()));
        }
    }
    OrbitBatch {
        orbits,
        orbit_ids,
        object_ids,
    }
}

/// Every delivered fit's residual rows, concatenated in table order.
/// Each row carries the `object_id` of the fit it came from, so the flat
/// file stays attributable.
fn batch_residual_rows(results: &DetermineResults) -> Vec<empyrean::ObservationResidual> {
    results
        .delivered()
        .flat_map(|(_, fit)| fit.residuals.iter().cloned())
        .collect()
}

/// The process exit code for any finished batch, from its delivery count.
///
/// The one place the `0` / `3` / `4` convention lives: `0` only when every
/// input item delivered, `4` when the batch ran but none did (an empty
/// batch delivered nothing either), `3` for a partial. Shared verbatim by
/// `determine`, `propagate` and `ephemeris`: one helper, no per-command
/// sibling, so the three commands cannot drift apart on what a partial
/// run's exit code is.
pub fn batch_exit_code(delivered: usize, total: usize) -> i32 {
    if delivered == 0 {
        EXIT_NONE_DELIVERED
    } else if delivered == total {
        EXIT_ALL_DELIVERED
    } else {
        EXIT_PARTIAL
    }
}

/// The process exit code for a finished batch: success only when every
/// object delivered.
pub fn exit_code_for(results: &DetermineResults) -> i32 {
    batch_exit_code(results.delivered_count(), results.len())
}

/// Refuse a fit command line that contradicts itself, before any expensive
/// work.
pub(crate) fn validate_fit_args(args: &DetermineArgs) -> Result<()> {
    validate_prior_flags(args)?;
    args.controls.validate()?;
    args.settings.validate(fit_context(args))
}

/// The fit config of a solve with the parameters the command line names.
pub(crate) fn wide_fit_config(args: &DetermineArgs) -> Result<empyrean::ODConfig> {
    fit_config(args, build_solve_for(args.solve_for, args.thrust_segments)?)
}

/// Read the ADES file of a fit command, refusing it with the file, line and
/// column the reader names.
pub(crate) fn read_observations(
    ctx: &empyrean::Context,
    args: &DetermineArgs,
) -> Result<empyrean::Observations> {
    let path_str = args.ades_file.display().to_string();
    let observations = ctx.read_ades(&path_str).map_err(|e| {
        anyhow::anyhow!(
            "failed to read ADES file {}",
            crate::commands::ades_refusal_text(&path_str, &e)
        )
    })?;
    eprintln!(
        "Read {} observation(s) from {}",
        observations.len(),
        args.ades_file.display()
    );
    Ok(observations)
}

/// Report a batch of fits, write the files and exit with the batch's
/// verdict: the end of `determine` and of `refine`.
pub(crate) fn finish(results: &DetermineResults, args: &DetermineArgs) -> Result<()> {
    report_batch(results);
    report_weighting_used(results);
    report_wide_axes(results);

    write_batch_outputs(&args.out_dir, results, args.format)?;
    eprintln!("\n  Output: {}/", args.out_dir.display());
    report_thrust_record(results, args)?;

    let code = exit_code_for(results);
    if code != EXIT_ALL_DELIVERED {
        std::process::exit(code);
    }
    Ok(())
}

pub fn run(data: &DataOptions, args: DetermineArgs) -> Result<()> {
    // Reject a mismatched prior/axis combination before any expensive work.
    validate_fit_args(&args)?;
    // `determine` seeds from a ballistic solve, which carries no burn axes: the
    // prior that opens them must be given now, not found missing after pass 1.
    if args.thrust_segments > 0 && args.thrust_variance.is_none() {
        anyhow::bail!(
            "--thrust-segments {} requires --thrust-variance <(au/day)^2>, the prior variance on \
             each Δv component that opens the burn columns",
            args.thrust_segments
        );
    }

    // A refine-path axis (DT / AMRAT) needs a prior on the seed orbit, so it
    // runs as a determine → prime → refine two-pass instead of a single solve.
    let (_marsden, dt_axis, amrat_axis) = solve_for_axes(args.solve_for);
    let needs_refine_path = dt_axis || amrat_axis || args.thrust_arcs.is_some();

    // The daemon protocol only carries force_model + max_iterations, so a
    // fitting request (non-grav / DT / AMRAT / thrust / photometry) must
    // run in-process; the daemon can't express it yet. A non-default
    // `--uncertainty-method` is in the same bucket: the daemon request
    // carries no uncertainty field, so serving a non-`FirstOrder` request
    // through it would silently ignore the method (and drop the typed
    // refusal a richer method is owed). Route it in-process instead.
    //
    // `--no-refresh` also runs in-process: a running daemon's context was
    // built under its own policy and cannot honour a strict-offline
    // request retroactively, so serving it would quietly ignore the flag.
    let non_default_uncertainty =
        !matches!(args.uncertainty_method, UncertaintyMethodArg::FirstOrder);
    let uses_fitting = args.solve_for != SolveForArg::Auto
        || args.thrust_segments > 0
        || args.thrust_arcs.is_some()
        || args.photometry
        || args.spk.is_set()
        || non_default_uncertainty
        || args.assess_expansion_validity
        || args.controls.is_set()
        || args.settings.is_set();
    if !uses_fitting && data.daemon_eligible() {
        let request = crate::daemon::protocol::Request::Determine {
            ades_path: args.ades_file.display().to_string(),
            force_model: args.force_model.as_str().to_string(),
            max_iterations: args.max_iterations(),
            out_dir: args.out_dir.display().to_string(),
            format: super::propagate::format_to_str(args.format).into(),
        };
        if let Some(resp) = crate::daemon::client::try_request(&request) {
            if resp.success {
                return crate::daemon::client::finish_batch(&resp);
            } else {
                anyhow::bail!("daemon error: {}", resp.error.unwrap_or_default());
            }
        }
    }

    // In-process fallback.
    let ctx = load_context_with_spk(data, &args.spk)?;

    let path_str = args.ades_file.display().to_string();
    let observations = ctx.read_ades(&path_str).map_err(|e| {
        anyhow::anyhow!(
            "failed to read ADES file {}",
            crate::commands::ades_refusal_text(&path_str, &e)
        )
    })?;
    eprintln!(
        "Read {} observation(s) from {}",
        observations.len(),
        args.ades_file.display()
    );

    require_one_object(&args, &observations)?;

    eprintln!("Running orbit determination...");
    let t1 = Instant::now();
    let results = if needs_refine_path {
        // DT / AMRAT: coarse seed solve, prime the requested priors, then
        // the wide Bayesian refine. See `run_refine_path`.
        run_refine_path(&ctx, &observations, &args)?
    } else {
        let config = fit_config(
            &args,
            build_solve_for(args.solve_for, args.thrust_segments)?,
        )?;
        ctx.determine(&observations, None, &config)
            .map_err(crate::commands::with_orbit_context)
            .context("orbit determination failed")?
    };
    eprintln!(
        "OD complete ({:.1}s): {} of {} object(s) delivered",
        t1.elapsed().as_secs_f64(),
        results.delivered_count(),
        results.len()
    );

    finish(&results, &args)
}

fn format_extension(fmt: OutputFormat) -> &'static str {
    match fmt {
        OutputFormat::Parquet => "parquet",
        OutputFormat::Json => "json",
        OutputFormat::Csv => "csv",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empyrean::SolveForParams;

    /// Each model's report names that model's own slopes: G12 is not "G1",
    /// and HG1G2's second slope is not dropped.
    #[test]
    fn the_photometry_line_names_each_models_own_slopes() {
        use empyrean::PhotometryModel as M;
        let line = |m| photometry_line(m, 19.512, None, 0.11, 0.62, 1.25);
        assert!(line(M::HG).contains("  G = 0.110  "), "{}", line(M::HG));
        assert!(
            line(M::HG12).contains("  G12 = 0.110  ") && !line(M::HG12).contains("G1 ="),
            "{}",
            line(M::HG12)
        );
        assert!(
            line(M::HG1G2).contains("  G1 = 0.110  G2 = 0.620  "),
            "{}",
            line(M::HG1G2)
        );
        assert!(
            !line(M::HOnly).contains("G = ") && !line(M::HOnly).contains("G1"),
            "{}",
            line(M::HOnly)
        );
        assert!(
            photometry_line(M::HG12, 19.512, Some(0.031), 0.11, 0.62, 1.25)
                .contains("H = 19.512 ± 0.031  G12"),
        );
    }

    /// A minimal `DetermineArgs` with every prior flag unset, `solve_for`
    /// caller-chosen. Only the fields the prior-flag logic reads matter.
    fn args_with(solve_for: SolveForArg) -> DetermineArgs {
        DetermineArgs {
            ades_file: PathBuf::from("obs.psv"),
            force_model: ForceModel::Standard,
            max_iterations: None,
            solve_for,
            amrat: None,
            cr: None,
            amrat_variance: None,
            dt: None,
            dt_variance: None,
            thrust_segments: 0,
            thrust_arcs: None,
            thrust_variance: None,
            thrust_output: None,
            fit_station_biases: false,
            photometry: false,
            band_conversion: Vec::new(),
            spk: SpkArgs::default(),
            uncertainty_method: UncertaintyMethodArg::FirstOrder,
            assess_expansion_validity: false,
            out_dir: PathBuf::from("."),
            format: OutputFormat::Parquet,
            controls: Default::default(),
            settings: Default::default(),
        }
    }

    /// The expansion-index switch is off by default and reaches the fit's
    /// config when `--assess-expansion-validity` is given.
    #[test]
    fn the_expansion_switch_reaches_the_fit_config() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Harness {
            #[command(flatten)]
            args: DetermineArgs,
        }
        let off = Harness::parse_from(["determine", "obs.psv"]).args;
        assert!(!off.assess_expansion_validity);
        let cfg = fit_config(&off, empyrean::SolveForParams::Auto).unwrap();
        assert!(!cfg.assess_expansion_validity);
        let on = Harness::parse_from(["determine", "obs.psv", "--assess-expansion-validity"]).args;
        let cfg = fit_config(&on, empyrean::SolveForParams::Auto).unwrap();
        assert!(cfg.assess_expansion_validity);
    }

    /// Wire-compat for the `--solve-for` value strings: renaming the variants
    /// to all-caps acronyms (`AMRAT` / `NonGravAMRAT`) must not move the CLI
    /// words, which are pinned by `#[value(name = ...)]`.
    #[test]
    fn solve_for_cli_words_are_stable() {
        use clap::ValueEnum;
        assert_eq!(
            SolveForArg::AMRAT.to_possible_value().unwrap().get_name(),
            "amrat"
        );
        assert_eq!(
            SolveForArg::NonGravAMRAT
                .to_possible_value()
                .unwrap()
                .get_name(),
            "non-grav-amrat"
        );
        assert_eq!(
            SolveForArg::from_str("amrat", true).unwrap(),
            SolveForArg::AMRAT
        );
        assert_eq!(
            SolveForArg::from_str("non-grav-amrat", true).unwrap(),
            SolveForArg::NonGravAMRAT
        );
    }

    #[test]
    fn axes_match_coarse_variants() {
        assert_eq!(
            solve_for_axes(SolveForArg::StateOnly),
            (false, false, false)
        );
        assert_eq!(solve_for_axes(SolveForArg::NonGrav), (true, false, false));
        assert_eq!(solve_for_axes(SolveForArg::Dt), (true, true, false));
        assert_eq!(solve_for_axes(SolveForArg::AMRAT), (false, false, true));
        assert_eq!(
            solve_for_axes(SolveForArg::NonGravAMRAT),
            (true, false, true)
        );
    }

    /// The disposition an axis the CLI did not request must carry.
    ///
    /// `Fixed`, not `Considered`: an unrequested axis is marginalized
    /// out and changes no number, whereas a considered axis would
    /// inflate the posterior through its measurement partials. This CLI
    /// has no flag for the latter, so it must never produce it by
    /// accident.
    const OFF: empyrean::ParamDisposition = empyrean::ParamDisposition::Fixed;
    const ON: empyrean::ParamDisposition = empyrean::ParamDisposition::Solved;

    #[test]
    fn wide_solve_for_opens_the_expected_columns() {
        let explicit = |mode| match build_solve_for(mode, 0).expect("no thrust requested") {
            SolveForParams::Explicit(s) => s,
            other => panic!("expected an explicit solve, got {other:?}"),
        };

        // DT: Marsden + DT columns open.
        let dt = explicit(SolveForArg::Dt);
        assert_eq!((dt.marsden, dt.dt, dt.amrat), ([ON; 3], ON, OFF));
        assert!(dt.thrust.iter().all(|d| *d == OFF));

        // AMRAT alone: only the AMRAT column.
        let amrat = explicit(SolveForArg::AMRAT);
        assert_eq!((amrat.marsden, amrat.dt, amrat.amrat), ([OFF; 3], OFF, ON));
        assert!(amrat.thrust.iter().all(|d| *d == OFF));

        // Non-grav + AMRAT: Marsden + AMRAT.
        let both = explicit(SolveForArg::NonGravAMRAT);
        assert_eq!((both.marsden, both.dt, both.amrat), ([ON; 3], OFF, ON));
        assert!(both.thrust.iter().all(|d| *d == OFF));
    }

    #[test]
    fn thrust_segments_open_the_leading_burns() {
        let SolveForParams::Explicit(s) = build_solve_for(SolveForArg::StateOnly, 2).unwrap()
        else {
            panic!("a thrust request must produce an explicit solve");
        };
        assert_eq!(s.solved_thrust_segments(), 2);
        assert_eq!(s.thrust[0], ON);
        assert_eq!(s.thrust[1], ON);
        assert_eq!(s.thrust[2], OFF);
    }

    #[test]
    fn an_over_budget_thrust_request_is_refused_not_clamped() {
        // Clamping would fit three of the four requested burns and
        // marginalize the fourth without a word.
        let err = build_solve_for(SolveForArg::StateOnly, 4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("--thrust-segments 4"), "{msg}");
        assert!(msg.contains("maximum"), "{msg}");
    }

    #[test]
    fn amrat_solve_requires_amrat_and_variance() {
        // No priors at all.
        let err = validate_prior_flags(&args_with(SolveForArg::AMRAT)).unwrap_err();
        assert!(err.to_string().contains("--amrat"), "{err}");

        // AMRAT value but no variance.
        let mut a = args_with(SolveForArg::AMRAT);
        a.amrat = Some(3.0e-3);
        let err = validate_prior_flags(&a).unwrap_err();
        assert!(err.to_string().contains("--amrat-variance"), "{err}");

        // Both present: accepted (Cr defaults later).
        a.amrat_variance = Some(1.0e-8);
        assert!(validate_prior_flags(&a).is_ok());
    }

    #[test]
    fn dt_solve_requires_variance() {
        // DT axis with no variance.
        let err = validate_prior_flags(&args_with(SolveForArg::Dt)).unwrap_err();
        assert!(err.to_string().contains("--dt-variance"), "{err}");

        // Variance present: accepted even without an explicit --dt value.
        let mut a = args_with(SolveForArg::Dt);
        a.dt_variance = Some(1.0e-2);
        assert!(validate_prior_flags(&a).is_ok());
    }

    #[test]
    fn non_grav_amrat_solve_requires_amrat_priors() {
        let mut a = args_with(SolveForArg::NonGravAMRAT);
        assert!(validate_prior_flags(&a).is_err());
        a.amrat = Some(3.0e-3);
        a.amrat_variance = Some(1.0e-8);
        assert!(validate_prior_flags(&a).is_ok());
    }

    #[test]
    fn prior_without_matching_axis_is_rejected() {
        // AMRAT prior set but state-only solve.
        let mut a = args_with(SolveForArg::StateOnly);
        a.amrat = Some(3.0e-3);
        let err = validate_prior_flags(&a).unwrap_err();
        assert!(err.to_string().contains("--amrat"), "{err}");

        // Cr set but no AMRAT axis.
        let mut a = args_with(SolveForArg::NonGrav);
        a.cr = Some(1.2);
        let err = validate_prior_flags(&a).unwrap_err();
        assert!(err.to_string().contains("--cr"), "{err}");

        // DT prior set but AMRAT (not DT) solve.
        let mut a = args_with(SolveForArg::AMRAT);
        a.amrat = Some(3.0e-3);
        a.amrat_variance = Some(1.0e-8);
        a.dt_variance = Some(1.0e-2);
        let err = validate_prior_flags(&a).unwrap_err();
        assert!(err.to_string().contains("--dt-variance"), "{err}");
    }

    /// The exit code is the batch's verdict: 0 only when every object
    /// the input named produced an orbit. A partially successful run
    /// must not look like a success, because its orbit file is shorter
    /// than its input.
    #[test]
    fn exit_code_reports_partial_and_total_failure_distinctly() {
        use empyrean::{DetermineEntry, DetermineFailure, DetermineFailureKind, DetermineResults};

        fn failed(id: &str) -> DetermineEntry {
            DetermineEntry {
                object_id: id.to_string(),
                outcome: Err(DetermineFailure {
                    object_id: id.to_string(),
                    message: "no viable IOD seed".to_string(),
                    kind: DetermineFailureKind::IOD,
                    od_error: None,
                    iod_error: None,
                    category: None,
                    od_detail: None,
                }),
            }
        }

        // Every object failed.
        let none = DetermineResults::from_entries(vec![failed("A"), failed("B")], Vec::new());
        assert_eq!(exit_code_for(&none), EXIT_NONE_DELIVERED);

        // An empty batch delivered nothing either.
        let empty = DetermineResults::from_entries(Vec::new(), Vec::new());
        assert_eq!(exit_code_for(&empty), EXIT_NONE_DELIVERED);

        // The three codes are distinct so a script can tell them apart.
        assert_ne!(EXIT_ALL_DELIVERED, EXIT_PARTIAL);
        assert_ne!(EXIT_ALL_DELIVERED, EXIT_NONE_DELIVERED);
        assert_ne!(EXIT_PARTIAL, EXIT_NONE_DELIVERED);
        // ...and none of them collides with anyhow's exit code for a
        // hard error (1), which means "the run did not happen".
        for code in [EXIT_PARTIAL, EXIT_NONE_DELIVERED] {
            assert_ne!(code, 1);
        }
    }

    /// A failed object contributes no orbit row and no residual rows,
    /// but the batch's other objects are unaffected.
    #[test]
    fn failed_objects_contribute_no_orbit_or_residual_rows() {
        use empyrean::{DetermineEntry, DetermineFailure, DetermineFailureKind, DetermineResults};

        let entries = vec![DetermineEntry {
            object_id: "K25A00B".to_string(),
            outcome: Err(DetermineFailure {
                object_id: "K25A00B".to_string(),
                message: "no viable IOD seed".to_string(),
                kind: DetermineFailureKind::IOD,
                od_error: None,
                iod_error: None,
                category: None,
                od_detail: None,
            }),
        }];
        let results = DetermineResults::from_entries(entries, Vec::new());

        assert_eq!(batch_orbit_rows(&results).len(), 0);
        assert_eq!(batch_residual_rows(&results).len(), 0);
        // The object still exists in the batch; it is only absent from
        // the orbit file.
        assert_eq!(results.len(), 1);
        assert_eq!(FitSummaryRow::from_results(&results).len(), 1);
    }

    #[test]
    fn no_priors_needed_for_coarse_solves() {
        for mode in [
            SolveForArg::Auto,
            SolveForArg::StateOnly,
            SolveForArg::NonGrav,
        ] {
            assert!(validate_prior_flags(&args_with(mode)).is_ok());
        }
    }

    /// `--band-conversion CODE=OFFSET:SIGMA` parses into the table, replacing
    /// or adding a code; the supplied offset/σ ride through.
    #[test]
    fn band_conversion_specs_parse_into_the_table() {
        let specs = vec!["Lu=-1.41:0.30".to_string(), "r=0.25:0.05".to_string()];
        let table = parse_band_conversions(&specs).expect("valid specs parse");
        let entries: std::collections::BTreeMap<_, _> = table
            .entries()
            .map(|(c, v)| (c.to_string(), (v.offset_to_v, v.sigma)))
            .collect();
        assert_eq!(entries["Lu"], (-1.41, 0.30));
        assert_eq!(entries["r"], (0.25, 0.05));
    }

    /// A malformed spec is a loud refusal naming the offending value.
    #[test]
    fn malformed_band_conversion_specs_are_refused() {
        assert!(parse_band_conversions(&["Lu".to_string()]).is_err());
        assert!(parse_band_conversions(&["Lu=-1.41".to_string()]).is_err());
        assert!(parse_band_conversions(&["Lu=x:0.3".to_string()]).is_err());
        assert!(parse_band_conversions(&["=0.1:0.3".to_string()]).is_err());
        assert!(parse_band_conversions(&["Lu=-1.41:y".to_string()]).is_err());
    }

    /// The band table is only read by the photometric fit: a
    /// `--band-conversion` with no `--photometry` is refused, and
    /// `--photometry` alone carries the MPC table (no supplied rows).
    #[test]
    fn band_conversion_requires_photometry() {
        let mut args = args_with(SolveForArg::Auto);
        args.band_conversion = vec!["Lu=-1.41:0.30".to_string()];
        assert!(photometry_config(&args).is_err());

        args.photometry = true;
        let pc = photometry_config(&args).expect("photometry + band conversion builds");
        let pc = pc.expect("photometry enabled");
        assert_eq!(pc.band_conversions.entries().count(), 1);

        let mut plain = args_with(SolveForArg::Auto);
        plain.photometry = true;
        let pc = photometry_config(&plain).unwrap().unwrap();
        assert!(pc.band_conversions.is_empty());
    }
}
