//! Options shared by the commands that fly orbits.
//!
//! One definition of how a command line becomes an engine setting, so
//! `propagate`, `ephemeris`, `impacts`, `b-planes` and the daemon cannot
//! drift apart, and so each of them says the same thing when it refuses an
//! option. Every default here comes from the library; the only value this
//! file states is the Monte Carlo sample count the command line has always
//! used (the library's `monte_carlo` constructor takes it as a parameter).
//!
//! The option structs derive `Serialize` and `Deserialize` because the
//! daemon's wire request carries them whole: the daemon rebuilds the same
//! engine setting from the same value, so a served run and a direct run
//! cannot differ.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use empyrean::{DenseOrigin, Origin, PropagationConfig, UncertaintyMethod};
use serde::{Deserialize, Serialize};

use crate::UncertaintyMethodArg;

/// The Monte Carlo sample count when `--samples` is not given.
pub const DEFAULT_SAMPLES: usize = 1000;

/// The samples and the seed of a Monte Carlo run.
#[derive(clap::Args, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SampleArgs {
    /// Monte Carlo sample count (default 1000). Only `monte-carlo` draws
    /// samples: with any other method the option is refused by name.
    #[arg(long, value_parser = at_least_one_sample)]
    #[serde(default)]
    pub samples: Option<usize>,

    /// Monte Carlo seed (default 42, so a run repeats). Only `monte-carlo`
    /// draws samples: with any other method the option is refused by name.
    #[arg(long)]
    #[serde(default)]
    pub seed: Option<u64>,
}

/// Settings of the uncertainty method and of the integrator that
/// `propagate` and `ephemeris` share.
#[derive(clap::Args, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FlightArgs {
    /// The samples and the seed of `monte-carlo`.
    #[command(flatten)]
    #[serde(flatten)]
    pub sample: SampleArgs,

    /// Integrator truncation-error tolerance (default: the distribution's
    /// 1e-7).
    #[arg(long)]
    #[serde(default)]
    pub epsilon: Option<f64>,

    /// Bodies to leave out of the perturber set, by name (`earth`, `mars`,
    /// `asteroid_433`, ...). Repeatable.
    #[arg(long = "exclude-perturber", value_name = "BODY")]
    #[serde(default)]
    pub exclude_perturber: Vec<String>,
}

fn at_least_one_sample(s: &str) -> Result<usize, String> {
    let v: usize = s
        .parse()
        .map_err(|_| format!("'{s}' is not a whole number"))?;
    if v == 0 {
        Err("must be at least 1: zero draws no sample".to_string())
    } else {
        Ok(v)
    }
}

impl SampleArgs {
    /// The engine's uncertainty method for one named method, with the
    /// sample count and seed this command line gave. `--samples` and
    /// `--seed` belong to Monte Carlo alone, so they are refused with any
    /// other method rather than dropped.
    pub fn method(&self, method: UncertaintyMethodArg) -> Result<UncertaintyMethod> {
        self.methods(&[method]).map(|mut v| v.remove(0))
    }

    /// The same for several methods named in one call (`impacts`,
    /// `b-planes`): the sample count and the seed go to the Monte Carlo
    /// entry, and the call is refused when it has none.
    pub fn methods(&self, methods: &[UncertaintyMethodArg]) -> Result<Vec<UncertaintyMethod>> {
        let has_mc = methods
            .iter()
            .any(|m| matches!(m, UncertaintyMethodArg::MonteCarlo));
        if !has_mc {
            let named = methods
                .iter()
                .map(|m| m.as_str())
                .collect::<Vec<_>>()
                .join(",");
            if self.samples.is_some() {
                bail!(
                    "--samples needs --uncertainty-method monte-carlo: the method {named} draws no \
                     samples"
                );
            }
            if self.seed.is_some() {
                bail!(
                    "--seed needs --uncertainty-method monte-carlo: the method {named} draws no \
                     samples"
                );
            }
        }
        Ok(methods
            .iter()
            .map(|m| match m {
                UncertaintyMethodArg::MonteCarlo => {
                    let mut method =
                        UncertaintyMethod::monte_carlo(self.samples.unwrap_or(DEFAULT_SAMPLES));
                    if let (Some(seed), UncertaintyMethod::MonteCarlo { seed: s, .. }) =
                        (self.seed, &mut method)
                    {
                        *s = Some(seed);
                    }
                    method
                }
                other => other.to_empyrean(),
            })
            .collect())
    }
}

impl FlightArgs {
    /// The engine's uncertainty method; see [`SampleArgs::method`].
    pub fn method(&self, method: UncertaintyMethodArg) -> Result<UncertaintyMethod> {
        self.sample.method(method)
    }

    /// Write the integrator tolerance and the excluded perturbers onto a
    /// propagation config.
    pub fn apply(&self, config: &mut PropagationConfig) -> Result<()> {
        if let Some(eps) = self.epsilon {
            if !(eps.is_finite() && eps > 0.0) {
                bail!(
                    "--epsilon must be a positive number (got {eps}): zero would mean the \
                     engine's default"
                );
            }
            config.advanced.epsilon = Some(eps);
        }
        for name in &self.exclude_perturber {
            config.excluded_perturbers.push(
                name.parse::<Origin>()
                    .map_err(|e| anyhow::anyhow!("--exclude-perturber {name:?}: {e}"))?,
            );
        }
        Ok(())
    }
}

/// The reference origin of the dense encounter trajectory.
#[derive(clap::ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DenseOriginArg {
    /// Relative to the encounter body (the library's default).
    Bodycentric,
    /// Relative to the Solar System barycentre.
    Barycentric,
}

impl DenseOriginArg {
    fn to_empyrean(self) -> DenseOrigin {
        match self {
            Self::Bodycentric => DenseOrigin::Bodycentric,
            Self::Barycentric => DenseOrigin::Barycentric,
        }
    }
}

/// Dense output through close approaches, which `propagate` writes as
/// `encounters.<format>`.
#[derive(clap::Args, Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DenseArgs {
    /// Sample every close approach densely and write the points to
    /// `encounters.<format>`, one row per point, with the state and its
    /// covariance. The file is written only with this option; an empty one
    /// means no close approach had any points.
    #[arg(long)]
    #[serde(default)]
    pub dense_output: bool,

    /// Spacing of the dense points, in days (default: the library's, 5
    /// minutes). Needs `--dense-output`.
    #[arg(long)]
    #[serde(default)]
    pub dense_output_cadence_days: Option<f64>,

    /// Origin of the dense points (default: the library's, bodycentric).
    /// Needs `--dense-output`.
    #[arg(long, value_enum)]
    #[serde(default)]
    pub dense_origin: Option<DenseOriginArg>,
}

impl DenseArgs {
    /// Write the dense-output settings onto a propagation config; an
    /// option that needs dense output is refused by name without it.
    pub fn apply(&self, config: &mut PropagationConfig) -> Result<()> {
        if !self.dense_output {
            if self.dense_output_cadence_days.is_some() {
                bail!("--dense-output-cadence-days needs --dense-output");
            }
            if self.dense_origin.is_some() {
                bail!("--dense-origin needs --dense-output");
            }
            return Ok(());
        }
        config.events.dense_output = true;
        if let Some(c) = self.dense_output_cadence_days {
            if !(c.is_finite() && c > 0.0) {
                bail!("--dense-output-cadence-days must be a positive number of days (got {c})");
            }
            config.events.dense_output_cadence_days = c;
        }
        if let Some(o) = self.dense_origin {
            config.events.dense_origin = o.to_empyrean();
        }
        Ok(())
    }
}

/// Extra SPK kernels to attach to the context, in the order given.
#[derive(clap::Args, Debug, Clone, Default, PartialEq)]
pub struct SpkArgs {
    /// An SPK kernel to load on top of the registered set (a spacecraft
    /// such as `jwst_rec.bsp`, or an asteroid perturber set). Repeatable.
    /// A running daemon's context is built once, so a run with `--spk`
    /// always runs in this process.
    #[arg(long = "spk", value_name = "FILE")]
    pub spk: Vec<PathBuf>,
}

/// The NAIF ids of the spacecraft the engine registers an observatory code
/// for (JWST 274, HST 250, Gaia 258, WISE C51).
const SPACECRAFT_NAIF_IDS: [i32; 4] = [-170, -48, -123, -163];

impl SpkArgs {
    pub fn is_set(&self) -> bool {
        !self.spk.is_empty()
    }

    /// Check every file. A path that is not a
    /// file, a file that is not an SPK and an SPK with no body the engine
    /// can place are refused by name before the engine is touched, with the
    /// words the Python call uses.
    pub fn check(&self) -> Result<()> {
        self.spk
            .iter()
            .try_for_each(|p| check_spk_file(p).map_err(|e| anyhow::anyhow!("--spk: {e}")))
    }

    /// Attach the files, in order. Call [`check`](Self::check) first.
    pub fn attach(&self, ctx: &mut empyrean::Context) -> Result<()> {
        for path in &self.spk {
            ctx.with_spk(path).map_err(|e| {
                anyhow::Error::new(e)
                    .context(format!("--spk {}: the engine refused it", path.display()))
            })?;
        }
        Ok(())
    }
}

const RECORD: usize = 1024;

/// The NAIF ids of the bodies an SPK file holds segments for.
fn segment_targets(path: &Path) -> Result<Vec<i32>> {
    use std::io::{Read, Seek, SeekFrom};
    let shown = path.display();
    let mut f = std::fs::File::open(path)?;
    let mut head = vec![0u8; RECORD];
    let got = f.read(&mut head)?;
    if got < RECORD || !head.starts_with(b"DAF/SPK") {
        bail!(
            "{shown:?} is not an SPK file: it does not begin with the DAF/SPK marker. --spk takes \
             binary SPK kernels (.bsp)."
        );
    }
    let little = head[88..96].starts_with(b"LTL-IEEE");
    let i32_at = |b: &[u8]| {
        let a: [u8; 4] = b.try_into().expect("four bytes");
        if little {
            i32::from_le_bytes(a)
        } else {
            i32::from_be_bytes(a)
        }
    };
    let f64_at = |b: &[u8]| {
        let a: [u8; 8] = b.try_into().expect("eight bytes");
        if little {
            f64::from_le_bytes(a)
        } else {
            f64::from_be_bytes(a)
        }
    };
    let nd = i32_at(&head[8..12]) as usize;
    let ni = i32_at(&head[12..16]) as usize;
    let mut record = i32_at(&head[76..80]) as i64;
    let size = nd + ni.div_ceil(2);
    let mut targets = Vec::new();
    while record > 0 {
        f.seek(SeekFrom::Start(((record - 1) as u64) * RECORD as u64))?;
        let mut block = vec![0u8; RECORD];
        if f.read(&mut block)? < RECORD {
            bail!("{shown:?} is a truncated SPK file");
        }
        let next = f64_at(&block[0..8]);
        let count = f64_at(&block[16..24]) as usize;
        for k in 0..count {
            let at = 24 + k * size * 8 + nd * 8;
            if at + 4 > RECORD {
                break;
            }
            targets.push(i32_at(&block[at..at + 4]));
        }
        record = next as i64;
    }
    Ok(targets)
}

fn check_spk_file(path: &Path) -> Result<()> {
    if !path.is_file() {
        bail!(
            "SPK file {:?} does not exist or is not a file",
            path.display().to_string()
        );
    }
    let targets = segment_targets(path)?;
    let known = |id: i32| {
        SPACECRAFT_NAIF_IDS.contains(&id) || Origin::from_naif_id(id).is_some() || id >= 2_000_000
    };
    if !targets.iter().any(|&t| known(t)) {
        let mut sorted = targets.clone();
        sorted.sort_unstable();
        sorted.dedup();
        bail!(
            "{:?} is an SPK file with segments for NAIF ids {sorted:?}, none of which empyrean \
             can place: it knows the planets, the Sun, the Moon, the barycentres, numbered \
             asteroids, and JWST (-170), Gaia (-123) and WISE (-163), the SPK segment types 2 and \
             13 it reads. Nothing was loaded.",
            path.display().to_string()
        );
    }
    Ok(())
}

/// The propagation config a command line asks for: the force model, the
/// uncertainty method with its settings, the integrator settings and the
/// detection switches. `propagate`, the daemon and `ephemeris` build theirs
/// here.
pub fn propagation_config(
    force_model: empyrean::ForceModelTier,
    method: UncertaintyMethodArg,
    flight: &FlightArgs,
    dense: &DenseArgs,
) -> Result<PropagationConfig> {
    let mut config = PropagationConfig {
        force_model,
        uncertainty_method: flight.method(method)?,
        ..PropagationConfig::default()
    };
    flight.apply(&mut config)?;
    dense.apply(&mut config)?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_and_seed_belong_to_monte_carlo_alone() {
        let flight = SampleArgs {
            samples: Some(50),
            ..SampleArgs::default()
        };
        for m in [
            UncertaintyMethodArg::FirstOrder,
            UncertaintyMethodArg::Auto,
            UncertaintyMethodArg::GaussianMixture,
        ] {
            let e = flight.method(m).unwrap_err().to_string();
            assert!(e.contains("--samples") && e.contains("monte-carlo"), "{e}");
        }
        let flight = SampleArgs {
            seed: Some(7),
            ..SampleArgs::default()
        };
        let e = flight
            .method(UncertaintyMethodArg::SigmaPoint)
            .unwrap_err()
            .to_string();
        assert!(e.contains("--seed"), "{e}");
        match flight.method(UncertaintyMethodArg::MonteCarlo).unwrap() {
            UncertaintyMethod::MonteCarlo { n_samples, seed } => {
                assert_eq!((n_samples, seed), (DEFAULT_SAMPLES, Some(7)));
            }
            other => panic!("{other:?}"),
        }
        // The library's own default seed holds without --seed.
        match SampleArgs::default()
            .method(UncertaintyMethodArg::MonteCarlo)
            .unwrap()
        {
            UncertaintyMethod::MonteCarlo { n_samples, seed } => {
                assert_eq!((n_samples, seed), (DEFAULT_SAMPLES, Some(42)));
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_list_of_methods_hands_the_samples_to_the_monte_carlo_entry() {
        let flight = SampleArgs {
            samples: Some(20),
            ..SampleArgs::default()
        };
        let m = flight
            .methods(&[
                UncertaintyMethodArg::FirstOrder,
                UncertaintyMethodArg::MonteCarlo,
            ])
            .unwrap();
        assert_eq!(m[0], UncertaintyMethod::FirstOrder);
        assert!(matches!(
            m[1],
            UncertaintyMethod::MonteCarlo { n_samples: 20, .. }
        ));
    }

    #[test]
    fn the_integrator_options_land_on_the_config_or_are_refused() {
        let mut cfg = PropagationConfig::default();
        let flight = FlightArgs {
            epsilon: Some(1e-9),
            exclude_perturber: vec!["earth".into(), "asteroid_433".into()],
            ..FlightArgs::default()
        };
        flight.apply(&mut cfg).unwrap();
        assert_eq!(cfg.advanced.epsilon, Some(1e-9));
        assert_eq!(cfg.excluded_perturbers.len(), 2);
        for bad in [0.0, -1.0, f64::NAN] {
            let f = FlightArgs {
                epsilon: Some(bad),
                ..FlightArgs::default()
            };
            assert!(
                f.apply(&mut PropagationConfig::default())
                    .unwrap_err()
                    .to_string()
                    .contains("--epsilon")
            );
        }
        let f = FlightArgs {
            exclude_perturber: vec!["nowhere".into()],
            ..FlightArgs::default()
        };
        assert!(
            f.apply(&mut PropagationConfig::default())
                .unwrap_err()
                .to_string()
                .contains("--exclude-perturber")
        );
    }

    #[test]
    fn dense_options_need_dense_output() {
        let mut cfg = PropagationConfig::default();
        let d = DenseArgs {
            dense_output_cadence_days: Some(0.01),
            ..DenseArgs::default()
        };
        assert!(
            d.apply(&mut cfg)
                .unwrap_err()
                .to_string()
                .contains("--dense-output")
        );
        let d = DenseArgs {
            dense_origin: Some(DenseOriginArg::Barycentric),
            ..DenseArgs::default()
        };
        assert!(
            d.apply(&mut cfg)
                .unwrap_err()
                .to_string()
                .contains("--dense-origin")
        );
        let d = DenseArgs {
            dense_output: true,
            dense_output_cadence_days: Some(0.01),
            dense_origin: Some(DenseOriginArg::Barycentric),
        };
        d.apply(&mut cfg).unwrap();
        assert!(cfg.events.dense_output);
        assert_eq!(cfg.events.dense_output_cadence_days, 0.01);
        assert_eq!(cfg.events.dense_origin, DenseOrigin::Barycentric);
    }

    #[test]
    fn a_file_that_is_not_an_spk_is_refused_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("none.bsp");
        let e = check_spk_file(&missing).unwrap_err().to_string();
        assert!(e.contains("does not exist"), "{e}");
        let text = dir.path().join("text.bsp");
        std::fs::write(&text, vec![b'x'; 4096]).unwrap();
        let e = check_spk_file(&text).unwrap_err().to_string();
        assert!(e.contains("not an SPK file"), "{e}");
    }
}
