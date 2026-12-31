//! `empyrean impacts` and `empyrean b-planes`: the impact probabilities and
//! the B-planes of the close approaches an orbit file flies into, for one
//! method or several in one call.
//!
//! Both commands run the library's own calls
//! ([`empyrean::Context::compute_impact_probabilities`] and
//! [`empyrean::Context::compute_b_planes`]) and write the table each returns,
//! under the column names the Python tables carry. They always run in this
//! process: the daemon has no request for them.

use std::path::PathBuf;

use anyhow::{Context, Result};
use empyrean::{Origin, UncertaintyMethod};

use super::engine_args::{SampleArgs, SpkArgs};
use super::{DataOptions, load_context_with_spk};
use crate::io::output::OutputFormat;
use crate::io::{auto, orbit_input, rows, warnings};
use crate::{TimeScaleArg, UncertaintyMethodArg};

/// The options `impacts` and `b-planes` share.
#[derive(clap::Args)]
pub struct EncounterArgs {
    /// Object names to query from JPL SBDB.
    #[arg(long = "object-id", num_args = 1..)]
    pub object_ids: Option<Vec<String>>,

    /// Path to an orbits file (.parquet, .json, or .csv), such as the
    /// `fitted_orbits` a fit wrote.
    #[arg(long, conflicts_with = "object_ids")]
    pub input: Option<PathBuf>,

    /// End of the window each orbit is flown through (MJD), interpreted in
    /// the scale given by `--scale`.
    #[arg(long, value_parser = super::finite_mjd)]
    pub end_epoch: f64,

    /// Time scale of `--end-epoch` (`utc` or `tdb`). Required: an MJD carries
    /// no scale. The epochs of the rows come back in this scale.
    #[arg(long, value_enum)]
    pub scale: TimeScaleArg,

    /// Uncertainty methods, comma separated; one full propagation runs per
    /// method and each row names the method that made it (`first-order`,
    /// `second-order`, `sigma-point`, `monte-carlo`, `gaussian-mixture`,
    /// `auto`). Row counts are not comparable across methods.
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        default_values_t = [UncertaintyMethodArg::FirstOrder]
    )]
    pub uncertainty_method: Vec<UncertaintyMethodArg>,

    /// The samples and the seed of `monte-carlo`, which they are refused
    /// without.
    #[command(flatten)]
    pub sample: SampleArgs,

    /// Bodies to watch, comma separated or repeated (`Earth`, `Moon`,
    /// `asteroid_99942`). Default: every body the engine has.
    #[arg(long = "body", value_delimiter = ',', value_name = "BODY")]
    pub body: Vec<String>,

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

/// Compute the impact probabilities of an orbit file.
///
/// Writes `impact_probabilities.<format>`, one row per method, orbit and
/// body, `warnings.json` (every warning with the method that raised it) and
/// `auto.json` (what `auto` decided, with its method; empty lists under any
/// other method). Runs in this process.
#[derive(clap::Args)]
pub struct ImpactsArgs {
    #[command(flatten)]
    pub common: EncounterArgs,
}

/// Compute the B-planes of an orbit file.
///
/// Writes `b_planes.<format>`, one row per method, orbit and body, and
/// `warnings.json` (every warning with the method that raised it) and
/// `auto.json` (as `impacts` writes it). Runs in this process.
#[derive(clap::Args)]
pub struct BPlanesArgs {
    #[command(flatten)]
    pub common: EncounterArgs,
}

/// What the command line asks of the library, refused by name where it
/// contradicts itself.
struct Request {
    methods: Vec<UncertaintyMethod>,
    bodies: Vec<Origin>,
}

fn request(args: &EncounterArgs) -> Result<Request> {
    let methods = args.sample.methods(&args.uncertainty_method)?;
    let bodies = args
        .body
        .iter()
        .map(|b| {
            b.parse::<Origin>()
                .map_err(|e| anyhow::anyhow!("--body {b:?}: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Request { methods, bodies })
}

/// The caller's own ids on rows the engine labelled by position
/// (`orbit_3`): the Python call recovers them the same way.
fn recover(fabricated: &str, batch: &empyrean::OrbitBatch) -> (String, Option<String>) {
    let index = fabricated
        .strip_prefix("orbit_")
        .and_then(|n| n.parse::<usize>().ok())
        .filter(|&i| i < batch.orbit_ids.len());
    match index {
        Some(i) => (
            batch.orbit_ids[i].clone(),
            batch
                .object_ids
                .get(i)
                .cloned()
                .flatten()
                .filter(|s| !s.is_empty()),
        ),
        None => (fabricated.to_string(), None),
    }
}

fn prepare(
    data: &DataOptions,
    args: &EncounterArgs,
) -> Result<(empyrean::Context, empyrean::OrbitBatch, Request)> {
    let request = request(args)?;
    let ctx = load_context_with_spk(data, &args.spk)?;
    let mut batch = orbit_input::load_orbits(&args.object_ids, &args.input)?;
    orbit_input::attach_ids(&mut batch);
    Ok((ctx, batch, request))
}

pub fn run_impacts(data: &DataOptions, args: ImpactsArgs) -> Result<()> {
    let args = args.common;
    let (ctx, batch, request) = prepare(data, &args)?;
    let end = args.scale.epoch(args.end_epoch);
    eprintln!(
        "Flying {} orbit(s) to MJD {:.1} under {} method(s)...",
        batch.len(),
        args.end_epoch,
        request.methods.len()
    );
    let result = ctx
        .compute_impact_probabilities(&batch.orbits, end, &request.methods, &request.bodies)
        .map_err(super::with_orbit_context)
        .context("impact probabilities failed")?;
    let mut table_rows = result.rows.clone();
    for r in &mut table_rows {
        let (orbit_id, object_id) = recover(&r.orbit_id, &batch);
        r.orbit_id = orbit_id;
        r.object_id = object_id.unwrap_or_default();
    }
    eprintln!("\n  {} impact probability row(s)", table_rows.len());
    warnings::report_method_warnings(&result.warnings);
    auto::report_method_auto(&result.auto, &batch.orbit_ids);
    let mut writes = crate::io::output::WriteSet::default();
    writes.attempt(rows::impact_table(&table_rows).write(
        &args.out_dir,
        "impact_probabilities",
        args.format,
    ));
    writes.attempt(warnings::write_method_warnings(
        &args.out_dir,
        "warnings",
        &result.warnings,
    ));
    // What `Auto` decided, written with its empty lists under any other
    // method so a reused directory never keeps an earlier run's decision.
    writes.attempt(auto::write_method_auto(
        &args.out_dir,
        "auto",
        &result.auto,
        &batch.orbit_ids,
    ));
    writes.finish()
}

pub fn run_b_planes(data: &DataOptions, args: BPlanesArgs) -> Result<()> {
    let args = args.common;
    let (ctx, batch, request) = prepare(data, &args)?;
    let end = args.scale.epoch(args.end_epoch);
    eprintln!(
        "Flying {} orbit(s) to MJD {:.1} under {} method(s)...",
        batch.len(),
        args.end_epoch,
        request.methods.len()
    );
    let result = ctx
        .compute_b_planes(&batch.orbits, end, &request.methods, &request.bodies)
        .map_err(super::with_orbit_context)
        .context("B-planes failed")?;
    let mut table_rows = result.rows.clone();
    for r in &mut table_rows {
        r.orbit_id = recover(&r.orbit_id, &batch).0;
    }
    eprintln!("\n  {} B-plane row(s)", table_rows.len());
    warnings::report_method_warnings(&result.warnings);
    auto::report_method_auto(&result.auto, &batch.orbit_ids);
    let mut writes = crate::io::output::WriteSet::default();
    writes.attempt(rows::b_plane_table(&table_rows).write(&args.out_dir, "b_planes", args.format));
    writes.attempt(warnings::write_method_warnings(
        &args.out_dir,
        "warnings",
        &result.warnings,
    ));
    // What `Auto` decided, written with its empty lists under any other
    // method so a reused directory never keeps an earlier run's decision.
    writes.attempt(auto::write_method_auto(
        &args.out_dir,
        "auto",
        &result.auto,
        &batch.orbit_ids,
    ));
    writes.finish()
}
