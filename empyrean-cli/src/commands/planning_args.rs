//! The settings of a planning call that `visibility` and `plan` share, named
//! as `PlanningConfig` names them. A setting left out is the library's own
//! default: none is stated here.

use anyhow::{Result, bail};
use empyrean::PlanningConfig;

use super::engine_args::SampleArgs;
use super::fit_controls::WeightingArgs;
use crate::{ForceModel, UncertaintyMethodArg};

#[derive(clap::Args, Debug, Clone, Default)]
pub struct PlanningArgs {
    /// Force model tier of the planning propagation (default: the
    /// library's, `standard`).
    #[arg(long, value_enum)]
    pub force_model: Option<ForceModel>,

    /// Integrator truncation-error tolerance (default: the library's).
    #[arg(long)]
    pub epsilon: Option<f64>,

    /// Uncertainty method of the covariance fold (default: the library's,
    /// `first-order`). `gaussian-mixture` is refused by the planner.
    #[arg(long, value_enum)]
    pub uncertainty_method: Option<UncertaintyMethodArg>,

    /// The samples and the seed of `monte-carlo`.
    #[command(flatten)]
    pub sample: SampleArgs,

    /// Form the expansion index of the sky rows the call publishes, under
    /// every method. Costs one extra second-order propagation; no value
    /// changes.
    #[arg(long)]
    pub assess_expansion_validity: bool,

    /// How a planned optical observation is weighted: the fit's own weighting
    /// controls (default: the library's, the empyrean weighting). A
    /// candidate's `catalog` and `program` columns are what the station rules
    /// read.
    #[command(flatten)]
    pub weights: WeightingArgs,
}

impl PlanningArgs {
    /// The `PlanningConfig` this command line asks for: the library's
    /// defaults, then each option given.
    pub fn config(&self) -> Result<PlanningConfig> {
        let mut config = PlanningConfig::default();
        if let Some(model) = self.force_model {
            config.force_model = model.to_empyrean();
        }
        if let Some(eps) = self.epsilon {
            if !(eps.is_finite() && eps > 0.0) {
                bail!(
                    "--epsilon must be a positive number (got {eps}): zero would mean the \
                     engine's default"
                );
            }
            config.epsilon = eps;
        }
        match self.uncertainty_method {
            Some(method) => config.uncertainty_method = self.sample.method(method)?,
            None => {
                // The library's method stands; samples and seed belong to
                // `monte-carlo`, which was not asked for.
                if self.sample.samples.is_some() {
                    bail!(
                        "--samples needs --uncertainty-method monte-carlo: the default method \
                         draws no samples"
                    );
                }
                if self.sample.seed.is_some() {
                    bail!(
                        "--seed needs --uncertainty-method monte-carlo: the default method \
                         draws no samples"
                    );
                }
            }
        }
        config.assess_expansion_validity = self.assess_expansion_validity;
        config.weighting = self.weights.weighting_config()?;
        Ok(config)
    }
}
