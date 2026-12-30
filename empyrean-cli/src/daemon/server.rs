//! Unix socket daemon server.
//!
//! Holds a loaded [`empyrean::Context`] and serves requests from CLI clients.
//! Each connection handles exactly one request-response cycle.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::commands::engine_args::{self, DenseArgs, FlightArgs};
use crate::commands::propagate::{parse_format, parse_uncertainty_method, propagated_to_batch};
use crate::daemon::protocol::{self, Request, Response};
use crate::io::output::{self, OutputFormat};
use crate::io::{orbit_input, status, warnings};

/// Start the daemon server. Blocks forever (until Shutdown or signal).
///
/// The context is built once, here, under the [`DataOptions`] the daemon
/// was started with, so `--no-refresh` on `serve` makes the daemon's
/// one construction strict-offline. A *client* command's own
/// `--no-refresh` cannot retroactively apply to an already-running
/// daemon, which is why those commands skip the daemon fast path
/// entirely rather than being served a context built under a different
/// policy.
pub fn serve(
    data: &crate::commands::DataOptions,
    socket_path: &Path,
    _num_threads: Option<usize>,
) -> Result<()> {
    if socket_path.exists() {
        std::fs::remove_file(socket_path).ok();
    }
    if let Some(parent) = socket_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let listener = UnixListener::bind(socket_path)
        .with_context(|| format!("failed to bind {}", socket_path.display()))?;

    let pid_path = protocol::default_pid_path();
    std::fs::write(&pid_path, std::process::id().to_string())?;

    eprintln!(
        "Daemon starting on {} (PID {})",
        socket_path.display(),
        std::process::id(),
    );

    eprintln!("Loading context...");
    let t0 = std::time::Instant::now();
    let ctx = data.build_context().context("failed to load context")?;
    eprintln!("Ready ({:.1}s)", t0.elapsed().as_secs_f64());

    for stream in listener.incoming() {
        let stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Accept error: {e}");
                continue;
            }
        };

        let mut reader = BufReader::new(&stream);
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() {
            continue;
        }

        let request: Request = match serde_json::from_str(line.trim()) {
            Ok(r) => r,
            Err(e) => {
                let resp = Response::err("invalid request", e.to_string());
                write_response(&stream, &resp);
                continue;
            }
        };

        match request {
            Request::Ping => {
                write_response(&stream, &Response::ok("pong"));
            }
            Request::Shutdown => {
                write_response(&stream, &Response::ok("shutting down"));
                break;
            }
            Request::Propagate {
                object_ids,
                input_path,
                epoch,
                force_model,
                uncertainty_method,
                flight,
                dense,
                out_dir,
                format,
            } => {
                let resp = handle_propagate(
                    &ctx,
                    &object_ids,
                    &input_path,
                    epoch,
                    &force_model,
                    &uncertainty_method,
                    &flight,
                    &dense,
                    &out_dir,
                    parse_format(&format),
                );
                write_response(&stream, &resp);
            }
            Request::Ephemeris {
                object_ids,
                input_path,
                observers,
                epoch,
                force_model,
                uncertainty_method,
                flight,
                out_dir,
                format,
            } => {
                let resp = handle_ephemeris(
                    &ctx,
                    &object_ids,
                    &input_path,
                    &observers,
                    epoch,
                    &force_model,
                    &uncertainty_method,
                    &flight,
                    &out_dir,
                    parse_format(&format),
                );
                write_response(&stream, &resp);
            }
            Request::Determine {
                ades_path,
                force_model,
                max_iterations,
                out_dir,
                format,
            } => {
                let resp = handle_determine(
                    &ctx,
                    &ades_path,
                    &force_model,
                    max_iterations,
                    &out_dir,
                    parse_format(&format),
                );
                write_response(&stream, &resp);
            }
        }
    }

    std::fs::remove_file(socket_path).ok();
    std::fs::remove_file(&pid_path).ok();
    eprintln!("Daemon stopped.");
    Ok(())
}

fn write_response(mut stream: &std::os::unix::net::UnixStream, resp: &Response) {
    if let Ok(json) = serde_json::to_string(resp) {
        let _ = writeln!(stream, "{json}");
    }
}

fn parse_force_model(s: &str) -> Result<empyrean::ForceModelTier, String> {
    match s {
        "approximate" => Ok(empyrean::ForceModelTier::Approximate),
        "basic" => Ok(empyrean::ForceModelTier::Basic),
        "standard" => Ok(empyrean::ForceModelTier::Standard),
        _ => Err(format!(
            "unknown force model '{s}' (expected one of: approximate, basic, standard)"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_propagate(
    ctx: &empyrean::Context,
    object_ids: &Option<Vec<String>>,
    input_path: &Option<String>,
    epoch: f64,
    force_model: &str,
    uncertainty_method: &str,
    flight: &FlightArgs,
    dense: &DenseArgs,
    out_dir: &str,
    format: OutputFormat,
) -> Response {
    let input_pb = input_path.as_ref().map(PathBuf::from);
    let mut batch = match orbit_input::load_orbits(object_ids, &input_pb) {
        Ok(b) => b,
        Err(e) => return Response::err("failed to load orbits", e.to_string()),
    };
    orbit_input::attach_ids(&mut batch);

    let force_model_tier = match parse_force_model(force_model) {
        Ok(f) => f,
        Err(e) => return Response::err("invalid force_model", e),
    };
    let uncertainty = match parse_uncertainty_method(uncertainty_method) {
        Ok(u) => u,
        Err(e) => return Response::err("invalid uncertainty_method", e),
    };
    // The same builder the in-process command uses, so a served run and a
    // direct run carry the same settings and refuse the same options.
    let config = match engine_args::propagation_config(force_model_tier, uncertainty, flight, dense)
    {
        Ok(c) => c,
        Err(e) => return Response::err("invalid option", e.to_string()),
    };

    let result = match ctx.propagate(
        &batch.orbits,
        &[empyrean::Epoch::from_mjd_tdb(epoch)],
        &config,
    ) {
        Ok(r) => r,
        Err(e) => return Response::err("propagation failed", e.to_string()),
    };

    let dir = Path::new(out_dir);
    let propagated = propagated_to_batch(&batch, &result);
    if let Err(e) = output::write_orbits(dir, "states", &propagated, format) {
        return Response::err("failed to write states", e.to_string());
    }
    if let Err(e) = output::write_events(dir, "events", &result.events, format) {
        return Response::err("failed to write events", e.to_string());
    }
    if let Err(e) = warnings::write_warnings(dir, "warnings", &result.warnings) {
        return Response::err("failed to write warnings", e.to_string());
    }
    if dense.dense_output
        && let Err(e) = output::write_encounters(dir, "encounters", &result.encounters, format)
    {
        return Response::err("failed to write encounters", e.to_string());
    }
    if let Err(e) = crate::io::auto::write_auto(dir, "auto", &result, &batch.orbit_ids) {
        return Response::err("failed to write the Auto decision", e.to_string());
    }
    if let Err(e) =
        crate::io::row_refusals::write_row_refusals(dir, "row_refusals", &result, &batch.orbit_ids)
    {
        return Response::err("failed to write the row refusals", e.to_string());
    }
    // The per-orbit delivery accounting the in-process command writes and
    // prints: which orbits delivered, the failures in full, the batch's exit.
    let status_rows = status::status_rows(&result.outcomes, &batch.orbit_ids);
    if let Err(e) = status::write_status(dir, "status", &status_rows, format) {
        return Response::err("failed to write status", e.to_string());
    }
    let code = crate::commands::determine::batch_exit_code(
        status::delivered_count(&status_rows),
        status_rows.len(),
    );

    Response::batch(
        format!(
            "Propagated {} orbit(s), {} events, {} states, {} warning(s){}\n{}{}",
            batch.len(),
            result.events.len(),
            result.states.len(),
            result.warnings.len(),
            warning_lines(&result.warnings),
            status::status_report(&status_rows),
            warnings::warnings_report(&result.warnings),
        ),
        code,
    )
}

/// One indented line per warning for the daemon's reply, so the client
/// prints what an in-process run prints.
fn warning_lines(warnings: &[empyrean::PropagationWarning]) -> String {
    warnings
        .iter()
        .map(|w| format!("\n    [{}] {}", w.kind.name(), w.message))
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn handle_ephemeris(
    ctx: &empyrean::Context,
    object_ids: &Option<Vec<String>>,
    input_path: &Option<String>,
    observers: &[String],
    epoch: f64,
    force_model: &str,
    uncertainty_method: &str,
    flight: &FlightArgs,
    out_dir: &str,
    format: OutputFormat,
) -> Response {
    let input_pb = input_path.as_ref().map(PathBuf::from);
    let mut batch = match orbit_input::load_orbits(object_ids, &input_pb) {
        Ok(b) => b,
        Err(e) => return Response::err("failed to load orbits", e.to_string()),
    };
    orbit_input::attach_ids(&mut batch);

    let obs_refs: Vec<&str> = observers.iter().map(|s| s.as_str()).collect();
    let obs_states = match ctx.get_observers(
        &obs_refs,
        &[empyrean::Epoch::from_mjd_tdb(epoch)],
        // The construction basis: these observers go straight into
        // ephemeris generation, which requires it.
        empyrean::Frame::ICRF,
        empyrean::Origin::SSB,
    ) {
        Ok(o) => o,
        Err(e) => return Response::err("failed to get observers", e.to_string()),
    };

    let force_model_tier = match parse_force_model(force_model) {
        Ok(f) => f,
        Err(e) => return Response::err("invalid force_model", e),
    };
    let method = match parse_uncertainty_method(uncertainty_method) {
        Ok(u) => u,
        Err(e) => return Response::err("invalid uncertainty_method", e),
    };
    let cfg =
        match crate::commands::ephemeris::ephemeris_config(force_model_tier, method, flight, false)
        {
            Ok(c) => c,
            Err(e) => return Response::err("invalid option", e.to_string()),
        };
    let result = match ctx.generate_ephemeris(&batch.orbits, &obs_states, &cfg) {
        Ok(e) => e,
        Err(e) => return Response::err("ephemeris generation failed", e.to_string()),
    };
    let entries = result.entries;

    let n = entries.len();
    let dir = Path::new(out_dir);
    if let Err(e) = output::write_ephemeris(dir, "ephemeris", &entries, format) {
        return Response::err("failed to write ephemeris", e.to_string());
    }
    if let Err(e) = warnings::write_warnings(dir, "warnings", &result.warnings) {
        return Response::err("failed to write warnings", e.to_string());
    }

    let status_rows = status::status_rows(&result.outcomes, &batch.orbit_ids);
    if let Err(e) = status::write_status(dir, "status", &status_rows, format) {
        return Response::err("failed to write status", e.to_string());
    }
    let code = crate::commands::determine::batch_exit_code(
        status::delivered_count(&status_rows),
        status_rows.len(),
    );

    Response::batch(
        format!(
            "Generated ephemeris: {} row(s) for {} orbit(s), {} observer(s), {} warning(s){}\n{}{}",
            n,
            batch.len(),
            observers.len(),
            result.warnings.len(),
            warning_lines(&result.warnings),
            status::status_report(&status_rows),
            warnings::warnings_report(&result.warnings),
        ),
        code,
    )
}

fn handle_determine(
    ctx: &empyrean::Context,
    ades_path: &str,
    force_model: &str,
    max_iterations: u32,
    out_dir: &str,
    format: OutputFormat,
) -> Response {
    let observations = match ctx.read_ades(ades_path) {
        Ok(o) => o,
        Err(e) => {
            return Response::err(
                "failed to read ADES",
                crate::commands::ades_refusal_text(ades_path, &e),
            );
        }
    };

    let force_model_tier = match parse_force_model(force_model) {
        Ok(f) => f,
        Err(e) => return Response::err("invalid force_model", e),
    };
    let cfg = empyrean::ODConfig {
        force_model: force_model_tier,
        max_iterations,
        ..empyrean::ODConfig::default()
    };
    let result = match ctx.determine(&observations, None, &cfg) {
        Ok(r) => r,
        Err(e) => return Response::err("orbit determination failed", e.to_string()),
    };

    let dir = Path::new(out_dir);
    // The same writer the in-process path uses, so a daemon-served run
    // and a direct run produce the same artifact set.
    if let Err(e) = crate::commands::determine::write_batch_outputs(dir, &result, format) {
        return Response::err("failed to write determine outputs", e.to_string());
    }

    // A partially or wholly failed batch exits 3 or 4 with the per-object
    // reasons in the reply, as the in-process command does; the outputs are
    // written either way.
    let delivered = result.delivered_count();
    let total = result.len();
    let mut message = format!(
        "OD complete: {delivered} of {total} object(s) delivered; see fit_summary for per-object detail"
    );
    for f in result.failures() {
        message.push_str(&format!("\n    {}: {}", f.object_id, f.message));
    }
    Response::batch(message, crate::commands::determine::exit_code_for(&result))
}

// `propagated_to_batch` lives in `commands::propagate` and is shared by both
// the in-process command and this daemon path: one row-attribution helper
// (through `rows_for`), so the two channels cannot drift apart. The former
// daemon twin used a uniform `i / n_times` grid and mis-mapped rows once an
// orbit failed; it is gone.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ForceModel;

    #[test]
    fn parse_force_model_accepts_all_three() {
        assert!(matches!(
            parse_force_model("approximate"),
            Ok(empyrean::ForceModelTier::Approximate)
        ));
        assert!(matches!(
            parse_force_model("basic"),
            Ok(empyrean::ForceModelTier::Basic)
        ));
        assert!(matches!(
            parse_force_model("standard"),
            Ok(empyrean::ForceModelTier::Standard)
        ));
    }

    #[test]
    fn parse_force_model_rejects_unknown() {
        // Hidden-fallback regression: unknown values must error, not
        // silently coerce to Standard.
        let err = parse_force_model("full").unwrap_err();
        assert!(err.contains("full"), "error must echo bad input: {err}");
        let err = parse_force_model("").unwrap_err();
        assert!(
            err.contains("approximate"),
            "error must list valid set: {err}"
        );
    }

    #[test]
    fn force_model_arg_string_roundtrip() {
        // Every ForceModel arg's wire string must round-trip through
        // the daemon-side parser without silent coercion.
        for arg in [
            ForceModel::Approximate,
            ForceModel::Basic,
            ForceModel::Standard,
        ] {
            parse_force_model(arg.as_str())
                .unwrap_or_else(|e| panic!("round-trip failed for {}: {e}", arg.as_str()));
        }
    }
}
