use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use empyrean::{OrbitBatch, PropagationConfig, PropagationResult};

use super::determine::batch_exit_code;
use super::engine_args::{DenseArgs, FlightArgs, SpkArgs};
use super::{DataOptions, load_context_with_spk};
use crate::io::output::OutputFormat;
use crate::io::{auto, orbit_input, output, row_refusals, status, warnings};
use crate::{ForceModel, UncertaintyMethodArg};

/// Propagate orbits to a target epoch.
///
/// Batch-first: every input orbit is propagated and accounted for. A
/// per-orbit failure does not end the batch; the failing orbit is named on
/// stderr with its reason and recorded in the status table, while the other
/// orbits still deliver their states.
///
/// Exit code: 0 when every orbit delivered, 3 when some delivered and some
/// failed, 4 when the batch ran but none delivered.
#[derive(clap::Args)]
pub struct PropagateArgs {
    /// Object names to query from JPL SBDB.
    #[arg(long = "object-id", num_args = 1..)]
    pub object_ids: Option<Vec<String>>,

    /// Path to an orbits file (.parquet, .json, or .csv).
    #[arg(long, conflicts_with = "object_ids")]
    pub input: Option<PathBuf>,

    /// Target epoch (MJD), interpreted in the scale given by `--scale`.
    #[arg(long, value_parser = super::finite_mjd)]
    pub epoch: f64,

    /// Time scale of `--epoch` (`utc` or `tdb`). Required: an MJD carries no
    /// scale, so it is stated rather than assumed (an invocation without it
    /// fails loudly instead of being read as TDB).
    #[arg(long, value_enum)]
    pub scale: crate::TimeScaleArg,

    /// Force model tier.
    #[arg(long, default_value = "standard")]
    pub force_model: ForceModel,

    /// Uncertainty propagation method.
    #[arg(long, value_enum, default_value_t = UncertaintyMethodArg::FirstOrder)]
    pub uncertainty_method: UncertaintyMethodArg,

    /// The method's samples and seed, the integrator tolerance and the
    /// perturbers to leave out.
    #[command(flatten)]
    pub flight: FlightArgs,

    /// Dense output through close approaches, written to `encounters`.
    #[command(flatten)]
    pub dense: DenseArgs,

    /// Extra SPK kernels.
    #[command(flatten)]
    pub spk: SpkArgs,

    /// Output directory.
    #[arg(long, default_value = ".")]
    pub out_dir: PathBuf,

    /// Output file format for states + events.
    #[arg(long, value_enum, default_value_t = OutputFormat::Parquet)]
    pub format: OutputFormat,

    /// Print the resolved-kind tagged covariance series for each orbit
    /// (position 1σ, resolved kind, definiteness, solved width). Runs
    /// in-process; the daemon fast path is skipped when this is set.
    #[arg(long)]
    pub tagged_covariance: bool,

    /// Path to a JSON thrust file describing continuous-thrust arcs
    /// (finite burns / low-thrust). Applied to every orbit in the batch.
    /// Schema: `{ "arcs": [{ "start_mjd", "end_mjd", "scale", "thrust_n",
    /// "mass_kg", "isp_s"?, "steering", "sharpness", "central_body" }],
    /// "dv_corrections"?, "dv_frame"? }`. `scale` is `"utc"` or `"tdb"`. An MJD carries
    /// no scale, so it is stated and the arc times convert to TDB once at
    /// the FFI boundary. `steering` is
    /// `{ "type": "constant_rtn", "alpha_rad", "beta_rad" }`,
    /// `{ "type": "velocity_tangent" }`, or `{ "type": "inertial_fixed",
    /// "direction": [x, y, z], "frame": "icrf" }`. That `frame`, and `dv_frame`
    /// whenever `dv_corrections` is given, is `"icrf"` or `"ecliptic_j2000"`
    /// and has no default. `central_body` is a NAIF body code
    /// (10 = Sun, 399 = Earth, 301 = Moon); `isp_s` omitted = constant
    /// mass. Runs in-process; the daemon fast path is skipped when this
    /// is set so the thrust is never silently dropped.
    #[arg(long)]
    pub thrust_arcs: Option<PathBuf>,

    /// Switch per-substep event detection off
    /// (`EventConfig::detection_enabled = false`).
    ///
    /// The events file holds only the capture rows (they are read off the
    /// integrated path, not detected), and the propagation runs
    /// measurably faster, 1.5x on a 64-orbit covariance-free batch,
    /// because no observational detector is installed and the
    /// per-substep dispatch is skipped. The propagated states are
    /// unchanged: detection is observation, not dynamics. Runs
    /// in-process; the daemon fast path is skipped when this is set, so
    /// the flag is never silently dropped.
    #[arg(long)]
    pub no_events: bool,

    /// Form the expansion index of every row, under every uncertainty method.
    /// Off by default: only `--uncertainty-method auto` forms it, so a default
    /// run does not pay for a second-order run. The index says whether a row's
    /// first-order covariance still describes the distribution; a method that
    /// propagates no curvature (`first-order`, `sigma-point`, `monte-carlo`)
    /// cannot form it from its own flight, so this costs one extra
    /// second-order propagation of each orbit, and without it such a row's
    /// index reads "no curvature propagated". No value changes. Runs
    /// in-process; the daemon fast path is skipped when this is set.
    #[arg(long)]
    pub assess_expansion_validity: bool,
}

/// Astronomical unit in km (IAU 2012, exact). The tagged-covariance
/// matrices are au-based; position σ is reported in km.
const AU_KM: f64 = 149_597_870.7;

/// Whether these arguments may be served by a running daemon.
///
/// The daemon protocol returns a summary string and its wire request
/// carries neither thrust fields nor event fields, so three flags must
/// fall through to the in-process path rather than be silently ignored:
/// `--tagged-covariance` (the daemon cannot stream the per-epoch
/// series), `--thrust-arcs` (the burn would be dropped) and
/// `--no-events` (detection would run anyway and the caller would be
/// handed the events it asked not to pay for), and
/// `--assess-expansion-validity` (the daemon would not form the index).
///
/// Lifted out of [`run`] so the predicate can be asserted directly.
fn daemon_eligible(args: &PropagateArgs) -> bool {
    // `--spk` loads into a context, and a daemon's context is built once.
    !args.spk.is_set()
        && !args.tagged_covariance
        && args.thrust_arcs.is_none()
        && !args.no_events
        && !args.assess_expansion_validity
}

/// The propagation config these arguments ask for.
///
/// Lifted out of [`run`] so the mapping from flags to engine config has
/// exactly one definition and can be asserted directly, rather than
/// re-derived by a test that would then be checking itself.
fn propagation_config(args: &PropagateArgs) -> Result<PropagationConfig> {
    let mut config = super::engine_args::propagation_config(
        args.force_model.to_empyrean(),
        args.uncertainty_method,
        &args.flight,
        &args.dense,
    )?;
    // `--no-events` is the negation, the way `--no-refresh` is the negation
    // of `refresh`.
    config.events.detection_enabled = !args.no_events;
    config.assess_expansion_validity = args.assess_expansion_validity;
    Ok(config)
}

pub fn run(data: &DataOptions, args: PropagateArgs) -> Result<()> {
    // Refuse an unserviceable flag pairing before anything expensive.
    // The wrapper refuses it too, but only once a context is loaded,
    // and making a caller wait half a minute to be told its flags
    // contradict each other is a worse way to say the same thing.
    propagation_config(&args)?
        .validate()
        .context("--no-events is not compatible with this --uncertainty-method")?;

    // The requested target instant, in the caller's scale; convert to MJD
    // TDB once here at the CLI boundary (the daemon wire and the engine are
    // TDB).
    let target = args.scale.epoch(args.epoch);
    let epoch_mjd_tdb = target
        .mjd_tdb()
        .context("could not interpret --epoch in the given --scale")?;

    // Try daemon first, but only when neither the tagged-covariance
    // readback nor a thrust file is requested, and only when the caller
    // did not ask for a strict-offline context. The daemon protocol
    // returns a summary string and cannot stream the per-epoch series
    // (`--tagged-covariance`), and its wire request carries no thrust
    // fields, so `--thrust-arcs` must also fall through to the in-process
    // path below; sending it to the daemon would silently drop the burn.
    // `--no-refresh` falls through for the same reason: a daemon already
    // holding a context built under its own policy cannot honour the
    // request, and serving it anyway would quietly ignore the flag.
    // `--no-events` joins them: the wire request carries no event
    // fields, so a daemon would run detection anyway and hand back the
    // events the caller asked not to pay for.
    if daemon_eligible(&args) && data.daemon_eligible() {
        let request = crate::daemon::protocol::Request::Propagate {
            object_ids: args.object_ids.clone(),
            input_path: args.input.as_ref().map(|p| p.display().to_string()),
            epoch: epoch_mjd_tdb,
            force_model: args.force_model.as_str().to_string(),
            uncertainty_method: args.uncertainty_method.as_str().to_string(),
            flight: args.flight.clone(),
            dense: args.dense.clone(),
            out_dir: args.out_dir.display().to_string(),
            format: format_to_str(args.format).into(),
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

    let mut batch = orbit_input::load_orbits(&args.object_ids, &args.input)?;

    // Attach continuous-thrust parameters, if any. One thrust file
    // describes one `ThrustParams`, applied to every orbit in the batch.
    // The engine enforces the dv_corrections length contract at
    // propagation time; any violation surfaces below as a loud
    // `propagation failed` error rather than being repaired here. A burn
    // prior now rides the orbit's packed joint (its thrust axes), not a
    // separate correction-covariance carrier.
    if let Some(thrust_path) = &args.thrust_arcs {
        let thrust = crate::io::thrust_input::load_thrust_params(thrust_path)?;
        eprintln!(
            "Attaching {} thrust arc(s) to {} orbit(s)",
            thrust.arcs.len(),
            batch.len()
        );
        for orbit in batch.orbits.iter_mut() {
            orbit.thrust = Some(thrust.clone());
        }
    }

    orbit_input::attach_ids(&mut batch);

    let config = propagation_config(&args)?;

    eprintln!(
        "Propagating {} orbit(s) to MJD {:.1}...",
        batch.len(),
        args.epoch
    );
    let t1 = Instant::now();
    let result = ctx
        .propagate(&batch.orbits, &[target], &config)
        .map_err(crate::commands::with_orbit_context)
        .context("propagation failed")?;
    eprintln!("Propagation complete ({:.1}s)", t1.elapsed().as_secs_f64());

    print_event_summary(&result, args.no_events);

    if args.tagged_covariance {
        print_tagged_covariance_series(&batch, &result);
    }

    // Per-orbit delivery accounting: the batch's verdict, one line per
    // input orbit, plus the failures named in full. A failed orbit is
    // reported here rather than vanishing from a shorter states file.
    let status_rows = status::status_rows(&result.outcomes, &batch.orbit_ids);
    status::report_status(&status_rows);
    warnings::report_warnings(&result.warnings);
    auto::report_auto(&result, &batch.orbit_ids);
    row_refusals::report_row_refusals(&result, &batch.orbit_ids);

    eprintln!("\n  Output: {}/", args.out_dir.display());
    // Every file is written that can be: a states or events file that fails
    // to write must not take the run's own account of what it warned, or the
    // other files, with it. The failures are named together after the last
    // write.
    let mut writes = output::WriteSet::default();
    writes.attempt(warnings::write_warnings(
        &args.out_dir,
        "warnings",
        &result.warnings,
    ));
    // What `Auto` chose, written with its empty lists for any other method so
    // a reused directory never keeps an earlier run's decision.
    writes.attempt(auto::write_auto(
        &args.out_dir,
        "auto",
        &result,
        &batch.orbit_ids,
    ));
    // The rows whose covariance the engine refused, `[]` when none.
    writes.attempt(row_refusals::write_row_refusals(
        &args.out_dir,
        "row_refusals",
        &result,
        &batch.orbit_ids,
    ));
    let propagated = propagated_to_batch(&batch, &result);
    writes.attempt(output::write_orbits(
        &args.out_dir,
        "states",
        &propagated,
        args.format,
    ));
    writes.attempt(output::write_events(
        &args.out_dir,
        "events",
        &result.events,
        args.format,
    ));
    // The dense points are written when the run computed them: a file means
    // they were asked for, and an empty one means no close approach had any.
    if args.dense.dense_output {
        writes.attempt(output::write_encounters(
            &args.out_dir,
            "encounters",
            &result.encounters,
            args.format,
        ));
    }
    writes.attempt(status::write_status(
        &args.out_dir,
        "status",
        &status_rows,
        args.format,
    ));
    writes.finish()?;

    // The exit code is the batch's verdict (shared with `determine` and
    // `ephemeris`): 0 all delivered, 3 partial, 4 none.
    let code = batch_exit_code(status::delivered_count(&status_rows), status_rows.len());
    if code != super::determine::EXIT_ALL_DELIVERED {
        std::process::exit(code);
    }
    Ok(())
}

/// What an empty event list means, which is not one thing.
///
/// "No events detected" is a finding: the detectors ran and found
/// nothing. Under `--no-events` they never ran, and reporting the
/// finding would be reporting a search that did not happen.
fn empty_events_line(detection_off: bool) -> &'static str {
    if detection_off {
        "\n  Event detection was off (--no-events); no events were looked for."
    } else {
        "\n  No events detected."
    }
}

fn print_event_summary(result: &PropagationResult, detection_off: bool) {
    if result.events.is_empty() {
        eprintln!("{}", empty_events_line(detection_off));
    } else {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for ev in &result.events {
            *counts.entry(ev.event_type.as_str()).or_insert(0) += 1;
        }
        let mut sorted: Vec<_> = counts.into_iter().collect();
        sorted.sort_by_key(|(_, c)| std::cmp::Reverse(*c));
        eprintln!("\n  Events:");
        for (name, count) in &sorted {
            eprintln!("    {:<25} {}", name, count);
        }
    }
}

/// Print the resolved-kind tagged covariance series for every orbit.
///
/// One labelled block per orbit (by `orbit_id`); within a block one row
/// per output epoch with the epoch (MJD TDB), resolved covariance kind,
/// position 1σ in km, definiteness, and solved width. If an orbit's
/// series cannot be produced (e.g. the input orbit carried no
/// covariance), a one-line note is printed for that orbit and the
/// remaining orbits are still rendered.
fn print_tagged_covariance_series(input: &OrbitBatch, result: &PropagationResult) {
    use empyrean::{CovarianceKind, JointQuality};

    fn kind_str(kind: CovarianceKind) -> &'static str {
        match kind {
            CovarianceKind::Linear => "Linear",
            CovarianceKind::SecondOrder => "SecondOrder",
            CovarianceKind::Mixture => "Mixture",
            CovarianceKind::MonteCarlo => "MonteCarlo",
            CovarianceKind::SigmaPoint => "SigmaPoint",
        }
    }

    fn quality_str(quality: JointQuality) -> String {
        match quality {
            JointQuality::PositiveDefinite => "pos-def".to_string(),
            JointQuality::PositiveSemidefinite { rank, null_axes } => {
                format!("pos-semidef(rank={rank}, null_axes=0x{null_axes:x})")
            }
            JointQuality::Indefinite { min_eig_corr } => {
                format!("indefinite(min_eig_corr={min_eig_corr:.2e})")
            }
            JointQuality::Repaired { min_eig_corr } => {
                format!("repaired(min_eig_corr={min_eig_corr:.2e})")
            }
        }
    }

    eprintln!("\n  Tagged covariance (resolved kind):");
    for orbit_index in 0..input.len() {
        let label = input
            .orbit_ids
            .get(orbit_index)
            .cloned()
            .unwrap_or_else(|| format!("orbit_{orbit_index}"));
        eprintln!("\n  {label}");
        match result.covariance_series_cartesian(orbit_index) {
            Ok(series) => {
                eprintln!(
                    "    {:>14} {:>12} {:>12} {:>12} {:>12} {:>5} Quality",
                    "MJD_TDB", "Kind", "σx_km", "σy_km", "σz_km", "Width"
                );
                eprintln!("    {}", "-".repeat(78));
                for tagged in &series {
                    // Per-axis position 1σ: sqrt of the upper-left 3×3
                    // diagonal (au² → au) scaled to km. `matrix()` is the
                    // joint's derived read-only state-block view, so bind it
                    // once per row rather than re-deriving per axis.
                    let m = tagged.matrix();
                    let sigma_km = |i: usize| m[i][i].max(0.0).sqrt() * AU_KM;
                    let mjd = tagged.epoch.mjd_tdb().unwrap_or(f64::NAN);
                    // The engine's pre-retention mixture tallies ride beside the
                    // row's covariance; surface them inline only on a mixture
                    // row (a `-` is an engine-None count, never a fabricated 0),
                    // so the common non-mixture table stays uncluttered.
                    let mix = tagged
                        .mixture_tally
                        .as_ref()
                        .map(|t| {
                            let n = |v: Option<u32>| {
                                v.map(|x| x.to_string()).unwrap_or_else(|| "-".to_string())
                            };
                            format!(
                                "  [mix: n={} w={:.3} fail={} unres={} curv={} skylin={}]",
                                t.n_components_total,
                                t.weight_delivered,
                                n(t.n_failed),
                                n(t.n_unresolved),
                                n(t.n_curvature_refused),
                                n(t.n_sky_linearization_refused),
                            )
                        })
                        .unwrap_or_default();
                    eprintln!(
                        "    {:>14.5} {:>12} {:>12.3} {:>12.3} {:>12.3} {:>5} {}{}",
                        mjd,
                        kind_str(tagged.kind()),
                        sigma_km(0),
                        sigma_km(1),
                        sigma_km(2),
                        tagged.solved_width(),
                        quality_str(tagged.quality()),
                        mix,
                    );
                }
            }
            Err(e) => {
                eprintln!("    no tagged covariance available: {e}");
            }
        }
    }
}

/// Build an [`OrbitBatch`] of propagated states using the input batch's
/// orbit/object IDs (carried positionally) and the propagation result's
/// state vectors at the target epoch(s).
/// Build an [`OrbitBatch`] of propagated states, attributing each delivered
/// row to its input orbit through the engine's per-orbit blocks
/// ([`rows_for`](empyrean::PropagationResult::rows_for)), never a uniform
/// `i / n_times` grid. Shared by the in-process command and the daemon server
/// (one helper, no twin) so both channels attribute rows identically.
pub(crate) fn propagated_to_batch(input: &OrbitBatch, result: &PropagationResult) -> OrbitBatch {
    use empyrean::{CoordinateState, Orbit};
    let mut orbits = Vec::with_capacity(result.states.len());
    let mut orbit_ids = Vec::with_capacity(result.states.len());
    let mut object_ids = Vec::with_capacity(result.states.len());
    // Attribute each delivered row to its orbit through the engine's
    // per-orbit outcome blocks (`rows_for`), not a uniform `i / n_times`
    // grid: once an orbit fails or stops short its block is no longer a
    // clean `n_times` stride, so the former grid mapped every later state's
    // id/covariance to the wrong input orbit. A failed orbit contributes no
    // rows (`rows_for` is `None`); a delivered orbit's rows are its exact
    // block of `states`.
    for orbit_index in 0..result.num_orbits() {
        let Some(rows) = result.rows_for(orbit_index) else {
            continue;
        };
        let id = input
            .orbit_ids
            .get(orbit_index)
            .cloned()
            .unwrap_or_else(|| format!("orbit_{orbit_index}"));
        let obj = input.object_ids.get(orbit_index).cloned().flatten();
        let template = input.orbits.get(orbit_index).cloned();
        for state in rows {
            let mut cs = CoordinateState::cartesian(
                state.epoch,
                [
                    state.position[0],
                    state.position[1],
                    state.position[2],
                    state.velocity[0],
                    state.velocity[1],
                    state.velocity[2],
                ],
                state.frame,
                state.origin,
            );
            if let Some(c) = state.covariance {
                cs = cs.with_covariance(c);
            }
            // Carry the input orbit's non-grav + photometry forward; only
            // the state is replaced. Functional-update syntax so future
            // additions to `Orbit` (phot_system / h_mag / slope1 / slope2,
            // etc.) don't break this site.
            //
            // The joint is the PROPAGATED row's own, never the template's:
            // the template is the input orbit at its own epoch, and its joint
            // beside this row's state is a covariance at the wrong time (the
            // writers refuse the disagreement by name).
            let orbit = match &template {
                Some(t) => Orbit {
                    state: cs,
                    covariance: state.joint.clone(),
                    ..t.clone()
                },
                None => Orbit {
                    covariance: state.joint.clone(),
                    ..Orbit::new(cs)
                },
            };
            orbits.push(orbit);
            orbit_ids.push(id.clone());
            object_ids.push(obj.clone());
        }
    }
    OrbitBatch {
        orbits,
        orbit_ids,
        object_ids,
    }
}

/// Parse a daemon-wire uncertainty-method string. CLI-side input is
/// already validated by clap via [`UncertaintyMethodArg`]; this exists
/// for the daemon server, which receives the value as a JSON string
/// over the Unix socket and must reject anything outside the supported
/// set rather than silently coercing to FirstOrder.
pub(crate) fn parse_uncertainty_method(s: &str) -> Result<UncertaintyMethodArg, String> {
    match s {
        "first-order" | "first" => Ok(UncertaintyMethodArg::FirstOrder),
        "second-order" | "second" => Ok(UncertaintyMethodArg::SecondOrder),
        "sigma-point" => Ok(UncertaintyMethodArg::SigmaPoint),
        "monte-carlo" => Ok(UncertaintyMethodArg::MonteCarlo),
        "gaussian-mixture" => Ok(UncertaintyMethodArg::GaussianMixture),
        "auto" => Ok(UncertaintyMethodArg::Auto),
        _ => Err(format!(
            "unknown uncertainty method '{s}' (expected one of: first-order, second-order, sigma-point, monte-carlo, gaussian-mixture, auto)"
        )),
    }
}

pub(crate) fn format_to_str(fmt: OutputFormat) -> &'static str {
    match fmt {
        OutputFormat::Parquet => "parquet",
        OutputFormat::Json => "json",
        OutputFormat::Csv => "csv",
    }
}

pub(crate) fn parse_format(s: &str) -> OutputFormat {
    match s {
        "json" => OutputFormat::Json,
        "csv" => OutputFormat::Csv,
        _ => OutputFormat::Parquet,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_uncertainty_method_accepts_auto_and_takes_no_arguments() {
        assert!(matches!(
            parse_uncertainty_method("auto"),
            Ok(UncertaintyMethodArg::Auto)
        ));
        for refused in ["auto:0.05", "auto(threshold_first=0.05)", "Auto"] {
            assert!(parse_uncertainty_method(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn parse_uncertainty_method_accepts_all_four() {
        assert!(matches!(
            parse_uncertainty_method("first-order"),
            Ok(UncertaintyMethodArg::FirstOrder)
        ));
        assert!(matches!(
            parse_uncertainty_method("first"),
            Ok(UncertaintyMethodArg::FirstOrder)
        ));
        assert!(matches!(
            parse_uncertainty_method("second-order"),
            Ok(UncertaintyMethodArg::SecondOrder)
        ));
        assert!(matches!(
            parse_uncertainty_method("second"),
            Ok(UncertaintyMethodArg::SecondOrder)
        ));
        assert!(matches!(
            parse_uncertainty_method("sigma-point"),
            Ok(UncertaintyMethodArg::SigmaPoint)
        ));
        assert!(matches!(
            parse_uncertainty_method("monte-carlo"),
            Ok(UncertaintyMethodArg::MonteCarlo)
        ));
    }

    /// `empyrean serve` reads the method name through this parser while the
    /// command line reads it through `UncertaintyMethodArg`. Every method the
    /// command line offers must be a name the parser accepts, or a request to
    /// a running daemon refuses a method the command itself runs.
    #[test]
    fn serve_parses_every_method_the_command_line_offers() {
        use clap::ValueEnum as _;

        for arg in UncertaintyMethodArg::value_variants() {
            let name = arg.as_str();
            let parsed = parse_uncertainty_method(name)
                .unwrap_or_else(|e| panic!("the daemon refuses '{name}': {e}"));
            assert_eq!(
                parsed, *arg,
                "'{name}' parses to a different method than the command line gives it"
            );
        }
    }

    #[test]
    fn parse_uncertainty_method_rejects_unknown() {
        // Hidden-fallback regression: must error, not coerce to FirstOrder.
        let err = parse_uncertainty_method("agm").unwrap_err();
        assert!(err.contains("agm"), "error must echo bad input: {err}");
        let err = parse_uncertainty_method("").unwrap_err();
        assert!(
            err.contains("first-order"),
            "error must list valid set: {err}"
        );
    }

    /// `--no-events` must reach `EventConfig::detection_enabled`, and
    /// its absence must leave detection on. The flag exists to stop the
    /// engine paying for detectors the caller will not read; a flag that
    /// parsed but never reached the config would look identical from
    /// outside except for the wall-clock it was added to save.
    ///
    /// Driven from a real command line so the flag's spelling is part of
    /// what is pinned.
    #[test]
    fn no_events_maps_to_detection_enabled() {
        use clap::Parser as _;

        #[derive(clap::Parser)]
        struct Harness {
            #[command(flatten)]
            args: PropagateArgs,
        }

        let base = [
            "propagate",
            "--epoch",
            "61000",
            "--scale",
            "tdb",
            "--out-dir",
            "/tmp/x",
        ];
        let on = Harness::parse_from(base).args;
        assert!(
            propagation_config(&on)
                .expect("a valid config")
                .events
                .detection_enabled,
            "detection stays on when the flag is absent"
        );

        let off = Harness::parse_from(base.iter().copied().chain(["--no-events"])).args;
        assert!(
            !propagation_config(&off)
                .expect("a valid config")
                .events
                .detection_enabled,
            "--no-events must switch detection off"
        );
    }

    /// The flag must not be reachable through the daemon: the wire
    /// request carries no event fields, so a daemon would run detection
    /// anyway and hand back events the caller asked not to pay for.
    /// Same reasoning as `--tagged-covariance` and `--thrust-arcs`.
    ///
    /// Asserted against the predicate itself rather than against the
    /// source text that implements it; a text assertion would still
    /// pass if the gate were deleted and the words survived in a comment.
    #[test]
    fn no_events_falls_through_to_the_in_process_path() {
        let args = |no_events: bool, tagged_covariance: bool| {
            use clap::Parser as _;
            #[derive(clap::Parser)]
            struct Harness {
                #[command(flatten)]
                args: PropagateArgs,
            }
            let mut argv = vec![
                "propagate",
                "--epoch",
                "61000",
                "--scale",
                "tdb",
                "--out-dir",
                "/tmp/x",
            ];
            if no_events {
                argv.push("--no-events");
            }
            if tagged_covariance {
                argv.push("--tagged-covariance");
            }
            Harness::parse_from(argv).args
        };

        assert!(
            daemon_eligible(&args(false, false)),
            "a plain propagate is daemon-eligible"
        );
        assert!(
            !daemon_eligible(&args(true, false)),
            "--no-events must fall through to the in-process path"
        );
        assert!(
            !daemon_eligible(&args(false, true)),
            "--tagged-covariance still falls through (the control)"
        );
    }

    /// `--no-events` with an uncertainty method that resolves itself
    /// from detected close approaches is refused, and refused before any
    /// context is loaded.
    #[test]
    fn no_events_with_a_detection_driven_method_is_refused() {
        use clap::Parser as _;
        #[derive(clap::Parser)]
        struct Harness {
            #[command(flatten)]
            args: PropagateArgs,
        }
        let parse = |extra: &[&str]| {
            let mut argv = vec![
                "propagate",
                "--epoch",
                "61000",
                "--scale",
                "tdb",
                "--out-dir",
                "/tmp/x",
            ];
            argv.extend_from_slice(extra);
            Harness::parse_from(argv).args
        };

        let err = propagation_config(&parse(&["--no-events", "--uncertainty-method", "auto"]))
            .expect("a valid config")
            .validate()
            .expect_err("--no-events with auto must be refused");
        assert!(
            err.message.contains("uncertainty_method = Auto"),
            "the refusal must name the method: {}",
            err.message
        );

        // The controls: either flag alone is fine.
        propagation_config(&parse(&["--no-events"]))
            .expect("a valid config")
            .validate()
            .expect("--no-events alone is legal");
        propagation_config(&parse(&["--uncertainty-method", "auto"]))
            .expect("a valid config")
            .validate()
            .expect("auto alone is legal");
    }

    /// An empty event list under `--no-events` must not be reported as
    /// a finding. The detectors never ran; saying "no events detected"
    /// would claim a search that did not happen.
    #[test]
    fn an_empty_event_list_says_which_kind_of_empty_it_is() {
        assert!(
            empty_events_line(false).contains("No events detected"),
            "detection on: an empty list is a finding"
        );
        let off = empty_events_line(true);
        assert!(
            off.contains("--no-events") && off.contains("looked for"),
            "detection off: the line must say nothing was looked for, got {off:?}"
        );
    }

    #[test]
    fn arg_string_roundtrip() {
        // Every UncertaintyMethodArg's wire string must round-trip
        // through the daemon-side parser without silent coercion.
        for arg in [
            UncertaintyMethodArg::FirstOrder,
            UncertaintyMethodArg::SecondOrder,
            UncertaintyMethodArg::SigmaPoint,
            UncertaintyMethodArg::MonteCarlo,
        ] {
            parse_uncertainty_method(arg.as_str())
                .unwrap_or_else(|e| panic!("round-trip failed for {}: {e}", arg.as_str()));
        }
    }
}

#[cfg(test)]
mod expansion_switch_tests {
    use super::*;
    use clap::Parser as _;

    #[derive(clap::Parser)]
    struct Harness {
        #[command(flatten)]
        args: PropagateArgs,
    }

    fn parse(extra: &[&str]) -> PropagateArgs {
        let mut argv = vec![
            "propagate",
            "--epoch",
            "61000",
            "--scale",
            "tdb",
            "--out-dir",
            "/tmp/x",
        ];
        argv.extend_from_slice(extra);
        Harness::parse_from(argv).args
    }

    /// A default run does not ask for the expansion index and may use the
    /// daemon; `--assess-expansion-validity` reaches the config and keeps the
    /// run in-process, so the flag is never silently dropped.
    #[test]
    fn the_flag_is_off_by_default_and_reaches_the_config_when_given() {
        let default = parse(&[]);
        assert!(!default.assess_expansion_validity);
        assert!(
            !propagation_config(&default)
                .expect("a valid config")
                .assess_expansion_validity
        );
        assert!(daemon_eligible(&default));

        let asked = parse(&["--assess-expansion-validity"]);
        assert!(
            propagation_config(&asked)
                .expect("a valid config")
                .assess_expansion_validity
        );
        assert!(!daemon_eligible(&asked));
    }
}
