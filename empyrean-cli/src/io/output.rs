//! Output writers for CLI commands.
//!
//! All writes go through the empyrean wrapper, which delegates to the
//! C ABI's I/O surface. The CLI never reaches into a private crate
//! directly.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use empyrean::{
    EphemerisEntry, Event, ObservationResidual, OrbitBatch, write_ephemeris_csv,
    write_ephemeris_json, write_ephemeris_parquet, write_events_csv, write_events_json,
    write_events_parquet, write_orbits_csv, write_orbits_json, write_orbits_parquet,
    write_residuals_csv, write_residuals_json, write_residuals_parquet,
};

/// The writes of one command, run to completion.
///
/// A command that writes several files writes every one it can, then exits
/// non-zero naming each failure, so one file that cannot be written never
/// takes the others with it (a states file that a format refuses must not
/// cost the run its events, status and warnings).
#[derive(Debug, Default)]
pub struct WriteSet {
    failures: Vec<String>,
}

impl WriteSet {
    /// Record the outcome of one write; a failure is kept, not raised.
    pub fn attempt(&mut self, outcome: Result<()>) {
        if let Err(e) = outcome {
            let line = format!("{e:#}");
            eprintln!("  write failed: {line}");
            self.failures.push(line);
        }
    }

    /// Succeed when every write did; otherwise fail naming each failure.
    pub fn finish(self) -> Result<()> {
        if self.failures.is_empty() {
            return Ok(());
        }
        let n = self.failures.len();
        anyhow::bail!(
            "{n} output file(s) failed to write:\n  - {}",
            self.failures.join("\n  - ")
        )
    }
}

/// Output file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum OutputFormat {
    Parquet,
    Json,
    Csv,
}

impl OutputFormat {
    fn extension(self) -> &'static str {
        match self {
            Self::Parquet => "parquet",
            Self::Json => "json",
            Self::Csv => "csv",
        }
    }
}

fn out_path(dir: &Path, stem: &str, fmt: OutputFormat) -> PathBuf {
    dir.join(format!("{stem}.{}", fmt.extension()))
}

/// Write an orbit batch as `<dir>/<stem>.<ext>` in the chosen format.
pub fn write_orbits(dir: &Path, stem: &str, batch: &OrbitBatch, fmt: OutputFormat) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = out_path(dir, stem, fmt);
    // The orbit writers go through the same packed-joint push boundary as
    // ingestion, so a malformed joint refuses by name here too.
    match fmt {
        OutputFormat::Parquet => write_orbits_parquet(&path, batch),
        OutputFormat::Json => write_orbits_json(&path, batch),
        OutputFormat::Csv => write_orbits_csv(&path, batch),
    }
    .map_err(|e| super::push_error::wrap(e, format!("failed to write {}", path.display())))?;
    eprintln!("  {} ({} rows)", path.display(), batch.len());
    Ok(())
}

/// Write a vector of events.
pub fn write_events(dir: &Path, stem: &str, events: &[Event], fmt: OutputFormat) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = out_path(dir, stem, fmt);
    match fmt {
        OutputFormat::Parquet => write_events_parquet(&path, events),
        OutputFormat::Json => write_events_json(&path, events),
        OutputFormat::Csv => write_events_csv(&path, events),
    }
    .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {} ({} rows)", path.display(), events.len());
    Ok(())
}

/// Write a vector of ephemeris entries.
pub fn write_ephemeris(
    dir: &Path,
    stem: &str,
    entries: &[EphemerisEntry],
    fmt: OutputFormat,
) -> Result<()> {
    std::fs::create_dir_all(dir).context("failed to create output directory")?;
    let path = out_path(dir, stem, fmt);
    match fmt {
        OutputFormat::Parquet => write_ephemeris_parquet(&path, entries),
        OutputFormat::Json => write_ephemeris_json(&path, entries),
        OutputFormat::Csv => write_ephemeris_csv(&path, entries),
    }
    .with_context(|| format!("failed to write {}", path.display()))?;
    eprintln!("  {} ({} rows)", path.display(), entries.len());
    Ok(())
}

/// Write the dense encounter points as `<dir>/<stem>.<ext>`, empty included:
/// the file is the record that the run was asked for them, and a reused
/// directory never keeps an earlier run's points.
pub fn write_encounters(
    dir: &Path,
    stem: &str,
    points: &[empyrean::EncounterPoint],
    fmt: OutputFormat,
) -> Result<()> {
    super::rows::encounters_table(points)?.write(dir, stem, fmt)
}

/// Write OD residuals.
pub fn write_residuals(
    path: &Path,
    residuals: &[ObservationResidual],
    fmt: OutputFormat,
) -> Result<()> {
    match fmt {
        OutputFormat::Parquet => write_residuals_parquet(path, residuals),
        OutputFormat::Json => write_residuals_json(path, residuals),
        OutputFormat::Csv => write_residuals_csv(path, residuals),
    }
    .with_context(|| format!("failed to write {}", path.display()))
}
