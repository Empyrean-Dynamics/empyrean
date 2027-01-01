//! `empyrean refine`: refine the orbits of a fit or orbit file with new
//! observations, using each orbit's own covariance as the prior.
//!
//! The command takes `determine`'s fit options and writes the files
//! `determine` writes. Each orbit is refined against the observations that
//! carry its object id: the library call that does the same is
//! [`empyrean::Context::refine`], one orbit and its observations at a time.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use empyrean::{DetermineEntry, DetermineFailure, DetermineFailureKind, DetermineResults};

use super::determine::{self, DetermineArgs};
use super::{DataOptions, load_context_with_spk};
use crate::io::orbit_input;

/// Refine orbits with new observations.
///
/// The first file holds the orbits (a fit's `fitted_orbits`, or any orbit
/// file) and each must carry a covariance: it is the prior. The second is
/// the ADES file of new observations, whose radar rows (delay, Doppler) are
/// fitted with the optical ones, as `determine` does. An orbit is refined
/// against the optical and radar rows of its own object id; an orbit with none is a failed row,
/// named, and the others are still refined. Writes the files `determine`
/// writes and exits the way it does: 0 every orbit refined, 3 some, 4 none.
/// Runs in this process.
#[derive(clap::Args)]
pub struct RefineArgs {
    /// Path to the fit or orbit file (.parquet, .json or .csv).
    pub orbits_file: PathBuf,

    /// The observations, and every fit option `determine` takes.
    #[command(flatten)]
    pub fit: DetermineArgs,
}

pub fn run(data: &DataOptions, args: RefineArgs) -> Result<()> {
    let fit = &args.fit;
    determine::validate_fit_args(fit)?;
    let ctx = load_context_with_spk(data, &fit.spk)?;
    let observations = determine::read_observations(&ctx, fit)?;

    let seeds =
        orbit_input::load_orbits(&None, &Some(args.orbits_file.clone())).with_context(|| {
            format!(
                "failed to read the orbits in {}",
                args.orbits_file.display()
            )
        })?;
    eprintln!(
        "Read {} orbit(s) from {}",
        seeds.len(),
        args.orbits_file.display()
    );
    determine::require_one_object(fit, &observations)?;
    if fit.thrust_arcs.is_some() && seeds.len() > 1 {
        anyhow::bail!(
            "--thrust-arcs belongs to one object, and {} holds {} orbits; give it the orbit of \
             the object whose burns it records",
            args.orbits_file.display(),
            seeds.len()
        );
    }
    let thrust = determine::load_thrust_record(fit)?;

    let config = determine::wide_fit_config(fit)?;
    eprintln!("Refining...");
    let t1 = Instant::now();
    let mut entries: Vec<DetermineEntry> = Vec::with_capacity(seeds.len());
    for (i, orbit) in seeds.orbits.iter().enumerate() {
        // The observations name an object; the orbit file names it in its
        // object id, or failing that its orbit id.
        let object_id = orbit
            .object_id
            .clone()
            .or_else(|| seeds.object_ids.get(i).cloned().flatten())
            .filter(|s| !s.is_empty())
            .or_else(|| seeds.orbit_ids.get(i).cloned())
            .unwrap_or_else(|| format!("orbit_{i}"));
        let failure = |message: String| DetermineFailure {
            object_id: object_id.clone(),
            message,
            kind: DetermineFailureKind::OD,
            od_error: None,
            iod_error: None,
            category: None,
            od_detail: None,
        };
        let object_obs = determine::observations_for_object(&observations, &object_id)?;
        let outcome = if object_obs.is_empty() {
            Err(failure(format!(
                "no observation in {} carries the object id {object_id:?}",
                fit.ades_file.display()
            )))
        } else {
            let primed = determine::prime_seed(orbit, &object_id, fit, thrust.as_ref())?;
            ctx.refine(&primed, &object_obs, &config)
                .map_err(|e| failure(format!("refine failed: {}", e.message)))
        };
        entries.push(DetermineEntry { object_id, outcome });
    }
    let results = DetermineResults::from_entries(entries, Vec::new());
    eprintln!(
        "Refine complete ({:.1}s): {} of {} object(s) delivered",
        t1.elapsed().as_secs_f64(),
        results.delivered_count(),
        results.len()
    );
    determine::finish(&results, fit)
}
