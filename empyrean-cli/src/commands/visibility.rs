//! `empyrean visibility`: when and whether each orbit of a file is observable
//! from a set of sites.
//!
//! The command runs the library's own survey
//! ([`empyrean::Context::compute_visibility`]) once per orbit and writes every
//! table of the result under the name of its Python class: the per-epoch
//! points, the observable windows, the nights, the anchors and the
//! per-observatory summary. A survey that fails for one orbit fails the call
//! and writes nothing. It always runs in this process: the daemon has no
//! request for it.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use super::engine_args::SpkArgs;
use super::planning_args::PlanningArgs;
use super::{DataOptions, load_context_with_spk};
use crate::TimeScaleArg;
use crate::io::output::OutputFormat;
use crate::io::{orbit_input, rows, sites};

/// Minutes in a day: `--step-minutes` is the step of the survey in minutes,
/// the library takes it in days.
const MINUTES_PER_DAY: f64 = 1440.0;

/// Survey when each orbit of a file is observable from a set of sites.
///
/// Reads the orbit file, a JSON sites file (a list of sites with the fields
/// of `empyrean.ObservatoryConfig`) and a window, and writes
/// `visibility_points`, `visibility_windows`, `nights`, `visibility_anchors`
/// and `observatory_summary`, one table each, in `--format`. Runs in this
/// process.
#[derive(clap::Args)]
pub struct VisibilityArgs {
    /// Path to an orbits file (.parquet, .json or .csv), such as the
    /// `fitted_orbits` a fit wrote.
    #[arg(long)]
    pub input: PathBuf,

    /// JSON file listing the sites: one object per site with `obs_code`,
    /// `sigma_arcsec`, `max_apparent_mag` and `min_elongation_deg`, and
    /// optionally `min_elevation_deg`, `max_sun_altitude_deg`, the four
    /// twilight thresholds (all four or none) and `explicit_anchor_utc` (a
    /// UTC MJD). An unknown, missing or out-of-range field is refused with
    /// the site and the field.
    #[arg(long)]
    pub sites: PathBuf,

    /// Start of the survey window (MJD), in the scale given by `--scale`.
    #[arg(long, value_parser = super::finite_mjd)]
    pub start: f64,

    /// End of the survey window (MJD), in the scale given by `--scale`.
    #[arg(long, value_parser = super::finite_mjd)]
    pub end: f64,

    /// Time scale of `--start` and `--end` (`utc` or `tdb`). Required: an MJD
    /// carries no scale. Every epoch of the tables comes back in it.
    #[arg(long, value_enum)]
    pub scale: TimeScaleArg,

    /// Grid step of the survey, in minutes. Each twilight, midnight and
    /// transit epoch is refined off the grid to one second.
    #[arg(long, value_parser = super::positive_number)]
    pub step_minutes: f64,

    /// The force model, tolerance and uncertainty method of the survey.
    #[command(flatten)]
    pub planning: PlanningArgs,

    /// Worker threads (default: every core; 0 is every core too).
    #[arg(long)]
    pub num_threads: Option<usize>,

    /// Extra SPK kernels.
    #[command(flatten)]
    pub spk: SpkArgs,

    /// Output directory.
    #[arg(long, default_value = ".")]
    pub out_dir: PathBuf,

    /// Output file format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Parquet)]
    pub format: OutputFormat,
}

pub fn run(data: &DataOptions, args: VisibilityArgs) -> Result<()> {
    // Refuse a contradictory request before anything expensive.
    let sites = sites::read_sites(&args.sites)?;
    // A survey weights no observation: a weighting option here would be
    // accepted and ignored, so it is refused by name.
    if args.planning.weights != super::fit_controls::WeightingArgs::default() {
        bail!(
            "visibility weights no observation: --weighting and the other weighting options              belong to `empyrean plan`"
        );
    }
    let mut config = args.planning.config()?;
    config.observatories = sites;
    config.num_threads = args.num_threads.filter(|n| *n > 0);
    let step_days = args.step_minutes / MINUTES_PER_DAY;
    let start = args.scale.epoch(args.start);
    let end = args.scale.epoch(args.end);

    let ctx = load_context_with_spk(data, &args.spk)?;
    let mut batch = orbit_input::load_orbits(&None, &Some(args.input.clone()))?;
    orbit_input::attach_ids(&mut batch);
    eprintln!(
        "Surveying {} orbit(s) from {} site(s) between MJD {:.2} and {:.2} {}...",
        batch.len(),
        config.observatories.len(),
        args.start,
        args.end,
        args.scale.as_str()
    );
    let mut results = Vec::with_capacity(batch.len());
    for orbit in &batch.orbits {
        let id = orbit.orbit_id.as_deref();
        let result = ctx
            .compute_visibility(orbit, id, start, end, step_days, &config)
            .map_err(super::with_orbit_context)
            .with_context(|| {
                format!(
                    "visibility failed for orbit_id {:?}",
                    id.unwrap_or("(no id)")
                )
            })?;
        results.push(result);
    }

    let tables = rows::visibility_tables(&results, args.scale.to_empyrean())?;
    let mut writes = crate::io::output::WriteSet::default();
    for (stem, table) in [
        ("visibility_points", &tables.points),
        ("visibility_windows", &tables.windows),
        ("nights", &tables.nights),
        ("visibility_anchors", &tables.anchors),
        ("observatory_summary", &tables.observatories),
    ] {
        writes.attempt(table.write(&args.out_dir, stem, args.format));
    }
    writes.finish()
}
