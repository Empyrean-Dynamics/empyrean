use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};

use super::determine::batch_exit_code;
use super::engine_args::{FlightArgs, SpkArgs};
use super::{DataOptions, load_context_with_spk};
use crate::io::output::OutputFormat;
use crate::io::{orbit_input, output, status, warnings};
use crate::{ForceModel, UncertaintyMethodArg};

/// Why there is no `--compute-stm` here.
///
/// `compute_stm` now reaches the engine on the ephemeris path (the C-ABI
/// converter routes the ephemeris config through the shared propagation
/// converter), and its observable product is the observation-sensitivity
/// rows on `EphemerisResult::sensitivity`. This command has **no channel
/// for those rows**: `write_ephemeris` serializes `entries` only, and
/// nothing here reads `sensitivity`. Exposing the flag would accept the
/// request, pay for the hyperdual integration, and then discard every
/// partial it produced, accept-and-drop, the exact defect class the ABI
/// work removed.
///
/// # SB441-N16 bodies
///
/// An SB441-N16 body (1 Ceres, 2 Pallas, 4 Vesta, ...) at Standard tier is
/// both the target and one of its own perturbers. Name it with
/// `--exclude-perturber asteroid_1` (the perturber set then leaves it out) to
/// generate its ephemeris.
///
/// # Exit code
///
/// The batch's verdict, shared with `propagate` and `determine`: 0 when
/// every orbit delivered an ephemeris, 3 when some delivered and some
/// failed, 4 when the batch ran but none delivered. A per-orbit failure
/// does not end the batch; the failing orbit is named on stderr with its
/// reason and recorded in the status table, while the others still deliver.
#[derive(clap::Args)]
pub struct EphemerisArgs {
    /// Object names to query from JPL SBDB.
    #[arg(long = "object-id", num_args = 1..)]
    pub object_ids: Option<Vec<String>>,

    /// Path to an orbits file (.parquet, .json, .csv).
    #[arg(long, conflicts_with = "object_ids")]
    pub input: Option<PathBuf>,

    /// MPC observatory codes (comma-separated). States are computed in
    /// the ICRF / SSB construction basis, which is what ephemeris
    /// generation requires; the basis is not selectable here.
    #[arg(long, value_delimiter = ',', required = true)]
    pub observers: Vec<String>,

    /// Observation epoch (MJD), interpreted in the scale given by `--scale`.
    #[arg(long, value_parser = super::finite_mjd)]
    pub epoch: f64,

    /// Time scale of `--epoch` (`utc`, `ut` or `tdb`). Required: an MJD
    /// carries no scale, so it is stated rather than assumed. `ut` is an
    /// observation stamp before 1960-01-01 (a UTC stamp before it, and a UT
    /// stamp at or after it, are refused by name); the observer keeps the
    /// stamp, and the Earth's rotation reads it as UT1.
    #[arg(long, value_enum)]
    pub scale: EphemerisScale,

    /// Force model tier.
    #[arg(long, default_value = "standard")]
    pub force_model: ForceModel,

    /// Uncertainty method of the sky covariance.
    #[arg(long, value_enum, default_value_t = UncertaintyMethodArg::FirstOrder)]
    pub uncertainty_method: UncertaintyMethodArg,

    /// The method's samples and seed, the integrator tolerance and the
    /// perturbers to leave out.
    #[command(flatten)]
    pub flight: FlightArgs,

    /// Extra SPK kernels.
    #[command(flatten)]
    pub spk: SpkArgs,

    /// Output directory.
    #[arg(long, default_value = ".")]
    pub out_dir: PathBuf,

    /// Output file format.
    #[arg(long, value_enum, default_value_t = OutputFormat::Parquet)]
    pub format: OutputFormat,

    /// Form the expansion index of every sky row, under every uncertainty
    /// method. Off by default, so a default run does not pay
    /// for a second-order run; without it a row's index reads "no curvature
    /// propagated". The index says whether the first-order sky covariance
    /// still describes where the object can be; forming it costs one extra
    /// second-order propagation of each orbit. No value changes. Runs
    /// in-process; the daemon fast path is skipped when this is set.
    #[arg(long)]
    pub assess_expansion_validity: bool,
}

/// The scale of `--epoch`: the two of every other command, and `ut` for a
/// stamp before 1960.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum EphemerisScale {
    Utc,
    Ut,
    Tdb,
}

/// The ephemeris config a command line asks for; the daemon builds its own
/// from the same function.
pub fn ephemeris_config(
    force_model: empyrean::ForceModelTier,
    method: UncertaintyMethodArg,
    flight: &FlightArgs,
    assess_expansion_validity: bool,
) -> Result<empyrean::EphemerisConfig> {
    let mut config = empyrean::EphemerisConfig::with_force_model(force_model);
    config.propagation.uncertainty_method = flight.method(method)?;
    flight.apply(&mut config.propagation)?;
    config.propagation.assess_expansion_validity = assess_expansion_validity;
    Ok(config)
}

pub fn run(data: &DataOptions, args: EphemerisArgs) -> Result<()> {
    // Refuse a contradictory option before anything expensive.
    let config = ephemeris_config(
        args.force_model.to_empyrean(),
        args.uncertainty_method,
        &args.flight,
        args.assess_expansion_validity,
    )?;
    // The requested instant, in the caller's scale; the engine works in TDB,
    // so convert once here at the CLI boundary. A UT stamp is converted by
    // the engine, when the observers are built from it.
    let ut_stamp = args.scale == EphemerisScale::Ut;
    let target = match args.scale {
        EphemerisScale::Utc => Some(crate::TimeScaleArg::Utc.epoch(args.epoch)),
        EphemerisScale::Tdb => Some(crate::TimeScaleArg::Tdb.epoch(args.epoch)),
        EphemerisScale::Ut => None,
    };
    let epoch_mjd_tdb = match target {
        Some(t) => t
            .mjd_tdb()
            .context("could not interpret --epoch in the given --scale")?,
        None => f64::NAN,
    };
    // Try daemon first, unless a strict-offline context was requested,
    // which a running daemon's already-built context cannot honour. A UT
    // stamp is built from the stamp, which the daemon's TDB request carries
    // no way to say, so it runs in-process.
    if data.daemon_eligible() && !ut_stamp && !args.assess_expansion_validity && !args.spk.is_set()
    {
        let request = crate::daemon::protocol::Request::Ephemeris {
            object_ids: args.object_ids.clone(),
            input_path: args.input.as_ref().map(|p| p.display().to_string()),
            observers: args.observers.clone(),
            epoch: epoch_mjd_tdb,
            force_model: args.force_model.as_str().to_string(),
            uncertainty_method: args.uncertainty_method.as_str().to_string(),
            flight: args.flight.clone(),
            out_dir: args.out_dir.display().to_string(),
            format: super::propagate::format_to_str(args.format).into(),
        };
        if let Some(resp) = crate::daemon::client::try_request(&request) {
            if resp.success {
                eprintln!("{}", resp.message);
                return Ok(());
            } else {
                anyhow::bail!("daemon error: {}", resp.error.unwrap_or_default());
            }
        }
    }

    // In-process fallback.
    let ctx = load_context_with_spk(data, &args.spk)?;

    let mut batch = orbit_input::load_orbits(&args.object_ids, &args.input)?;
    // The rows carry the orbit's own id and object id, not a position.
    orbit_input::attach_ids(&mut batch);

    let obs_refs: Vec<&str> = args.observers.iter().map(|s| s.as_str()).collect();
    let at = match target {
        Some(t) => empyrean::ObserverEpoch::Tdb(t.mjd_tdb()?),
        None => empyrean::ObserverEpoch::Ut(args.epoch),
    };
    let observers = ctx
        .get_observers_at(
            &obs_refs,
            &[at],
            // The construction basis: these observers go straight into
            // ephemeris generation, which requires it.
            empyrean::Frame::ICRF,
            empyrean::Origin::SSB,
        )
        .context("failed to get observer states")?;
    eprintln!(
        "Observers: {} code(s) x 1 epoch(s) = {} state(s)",
        args.observers.len(),
        observers.len()
    );

    eprintln!("Generating ephemeris for {} orbit(s)...", batch.len());
    let t1 = Instant::now();
    // Keep the whole result: its per-orbit `outcomes` are the delivery
    // verdict a failed orbit is carried in, not just the delivered entries.
    let result = ctx
        .generate_ephemeris(&batch.orbits, &observers, &config)
        .map_err(crate::commands::with_orbit_context)
        .context("ephemeris generation failed")?;
    let entries = &result.entries;
    eprintln!("Ephemeris complete ({:.1}s)", t1.elapsed().as_secs_f64());

    // Per-orbit delivery accounting: one line per input orbit, failures in
    // full. A failed orbit is reported here rather than vanishing from a
    // shorter ephemeris file.
    let status_rows = status::status_rows(&result.outcomes, &batch.orbit_ids);
    status::report_status(&status_rows);
    warnings::report_warnings(&result.warnings);

    eprintln!("\n  Output: {}/", args.out_dir.display());
    let mut writes = output::WriteSet::default();
    writes.attempt(output::write_ephemeris(
        &args.out_dir,
        "ephemeris",
        entries,
        args.format,
    ));
    writes.attempt(status::write_status(
        &args.out_dir,
        "status",
        &status_rows,
        args.format,
    ));
    writes.attempt(warnings::write_warnings(
        &args.out_dir,
        "warnings",
        &result.warnings,
    ));
    writes.finish()?;

    eprintln!(
        "\n  Summary: {} orbit(s), {} observer(s), {} row(s)",
        batch.len(),
        args.observers.len(),
        entries.len()
    );

    // The exit code is the batch's verdict (shared helper): 0 all
    // delivered, 3 partial, 4 none.
    let code = batch_exit_code(status::delivered_count(&status_rows), status_rows.len());
    if code != super::determine::EXIT_ALL_DELIVERED {
        std::process::exit(code);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;

    #[derive(clap::Parser)]
    struct Harness {
        #[command(flatten)]
        args: EphemerisArgs,
    }

    /// Off by default; `--assess-expansion-validity` parses as a bare flag.
    #[test]
    fn the_expansion_switch_is_off_by_default_and_parses_when_given() {
        let base = [
            "ephemeris",
            "--observers",
            "500",
            "--epoch",
            "61000",
            "--scale",
            "tdb",
        ];
        assert!(!Harness::parse_from(base).args.assess_expansion_validity);
        let mut argv = base.to_vec();
        argv.push("--assess-expansion-validity");
        assert!(Harness::parse_from(argv).args.assess_expansion_validity);
    }
}
