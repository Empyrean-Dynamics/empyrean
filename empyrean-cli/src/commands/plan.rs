//! `empyrean plan`: how much each candidate observation would tighten an
//! orbit.
//!
//! The command runs the library's own evaluation
//! ([`empyrean::Context::evaluate_plan`]) once per orbit of the file and
//! writes every table and record of the results under the names of the Python
//! `PlanResult`: `plan_metrics`, `plan_candidates`, `plan_ephemeris`,
//! `plan_survival`, `plan_escalation_triggers`, `plan_branch_gains`,
//! `plan_planning_warnings` and `plan_products`, each with the orbit id of the
//! plan its rows belong to, a `plan.json` with the scalars and the nested
//! statements of each plan, and `warnings.json`. It always runs in this
//! process: the daemon has no request for it.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};

use super::engine_args::SpkArgs;
use super::planning_args::PlanningArgs;
use super::{DataOptions, load_context_with_spk};
use crate::io::output::OutputFormat;
use crate::io::{orbit_input, plan_input, plan_rows, warnings};

/// Evaluate a plan of candidate observations against each orbit of a file.
///
/// Reads the orbits, each with a covariance (the information prior every
/// candidate is folded into), and a candidate file (`--observations`, a CSV
/// with the columns `kind`, `epoch_mjd`, `scale`, `station`,
/// `sigma_ra_arcsec`, `sigma_dec_arcsec`, `receive_station`, `mode`,
/// `bandwidth_hz`, `freq_resolution_hz` and `snr`; a column the row's kind
/// does not use is empty). Writes one table per part of the result in
/// `--format`, `plan.json` and `warnings.json`. Runs in this process.
#[derive(clap::Args)]
pub struct PlanArgs {
    /// Path to an orbits file (.parquet, .json or .csv), such as the
    /// `fitted_orbits` a fit wrote. Every orbit must carry a covariance.
    #[arg(long)]
    pub input: PathBuf,

    /// The candidate observations: a CSV file, one row each.
    #[arg(long)]
    pub observations: PathBuf,

    /// The force model, tolerance and uncertainty method of the plan.
    #[command(flatten)]
    pub planning: PlanningArgs,

    /// Extra SPK kernels.
    #[command(flatten)]
    pub spk: SpkArgs,

    /// Output directory.
    #[arg(long, default_value = ".")]
    pub out_dir: PathBuf,

    /// Output file format of the tables.
    #[arg(long, value_enum, default_value_t = OutputFormat::Parquet)]
    pub format: OutputFormat,
}

pub fn run(data: &DataOptions, args: PlanArgs) -> Result<()> {
    // Refuse a contradictory request before anything expensive.
    let planned = plan_input::read_plan(&args.observations)?;
    let config = args.planning.config()?;

    let mut batch = orbit_input::load_orbits(&None, &Some(args.input.clone()))?;
    orbit_input::attach_ids(&mut batch);
    // The covariance is the information prior: an orbit without one is named
    // before any is evaluated, and nothing is written.
    for (i, orbit) in batch.orbits.iter().enumerate() {
        if orbit.covariance.is_none() && orbit.state.covariance.is_none() {
            bail!(
                "orbit_id {:?} in {} carries no covariance; a plan folds each candidate into the \
                 covariance of the orbit it evaluates, so fit the orbit or attach one",
                batch.orbit_ids[i],
                args.input.display()
            );
        }
    }

    let ctx = load_context_with_spk(data, &args.spk)?;
    eprintln!(
        "Evaluating {} candidate observation(s) against {} orbit(s)...",
        planned.len(),
        batch.len()
    );
    let mut plans = Vec::with_capacity(batch.len());
    for orbit in &batch.orbits {
        let id = orbit.orbit_id.as_deref();
        let plan = ctx
            .evaluate_plan(orbit, id, &planned, &config)
            .map_err(super::with_orbit_context)
            .with_context(|| {
                format!("the plan failed for orbit_id {:?}", id.unwrap_or("(no id)"))
            })?;
        plans.push(plan);
    }

    let tables = plan_rows::plan_tables(&plans)?;
    let mut writes = crate::io::output::WriteSet::default();
    for (stem, table) in [
        ("plan_metrics", &tables.metrics),
        ("plan_candidates", &tables.candidates),
        ("plan_ephemeris", &tables.ephemeris),
        ("plan_survival", &tables.survival),
        ("plan_escalation_triggers", &tables.escalation_triggers),
        ("plan_branch_gains", &tables.branch_gains),
        ("plan_planning_warnings", &tables.planning_warnings),
        ("plan_products", &tables.products),
    ] {
        writes.attempt(table.write(&args.out_dir, stem, args.format));
    }
    writes.attempt(write_records(&args.out_dir, &plans));
    let tagged: Vec<(String, &empyrean::PropagationWarning)> = plans
        .iter()
        .flat_map(|p| p.warnings.iter().map(move |w| (p.orbit_id.clone(), w)))
        .collect();
    warnings::report_orbit_warnings(&tagged);
    writes.attempt(warnings::write_orbit_warnings(
        &args.out_dir,
        "warnings",
        "plan_orbit_id",
        &tagged,
    ));
    writes.finish()
}

fn write_records(dir: &std::path::Path, plans: &[empyrean::PlanResult]) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = dir.join("plan.json");
    std::fs::write(&path, plan_rows::plan_records_json(plans)?)
        .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {} ({} plan(s))", path.display(), plans.len());
    Ok(())
}
