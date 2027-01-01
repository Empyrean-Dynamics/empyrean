//! How a fit's orbit was delivered: solved at the date asked, or the engine's
//! flight of the fit's posterior to it.
//!
//! A fit asked for a date outside its data is not solved there. It is solved
//! at the epoch it resolves to when no date is asked
//! ([`DetermineResult::fit_epoch`](crate::DetermineResult::fit_epoch)), and
//! the engine flies that posterior, its full joint, to the date under the
//! method the caller asked for. [`DetermineResult::orbit`](crate::DetermineResult::orbit)
//! and everything read off its covariance are the delivered row;
//! [`DetermineResult::posterior`](crate::DetermineResult::posterior) is the
//! fit, the orbit a refit, a refine or a plan takes as its prior.

use empyrean_sys as sys;

use crate::coordinate::Origin;
use crate::error::Result;
use crate::{AutoRowBasis, CovarianceKind, Epoch, TimeScale};

/// The destruction probability of a posterior at one encounter on the way
/// to a transported delivery, the probability that the object has already
/// hit a body, or entered that body's modelled atmosphere, before the
/// date, as the engine published it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PossibleDestruction {
    /// The body encountered.
    pub body: Origin,
    /// The encounter's epoch (its periapsis), in the observations' scale.
    pub encounter_epoch: Epoch,
    /// The best estimate of the probability that the object was destroyed at
    /// this encounter on its leg, \\( 1 - \prod_j (1 - p_j) \\), in \\( [0,
    /// 1] \\). NaN where it was not measured, which is not zero.
    pub destruction_probability: f64,
    /// A bound on that probability, equal to `destruction_probability` unless the object
    /// is captured, or an encounter's target-plane covariance is stretched so far that
    /// its determinant is rounding error and the bound also covers the minor axis the
    /// rounding hides. It is what a decision reads; NaN wherever
    /// `destruction_probability` is.
    pub destruction_probability_upper: f64,
}

/// How [`DetermineResult::orbit`](crate::DetermineResult::orbit) was delivered.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Delivery {
    /// The date asked lies inside the data: the orbit is the fit solved there,
    /// and the posterior is the same orbit.
    Solved,
    /// The date asked lies outside the data: the orbit is the engine's flight
    /// of the posterior to it.
    Transported {
        /// The kind of the delivered row, as the engine resolved it.
        kind: CovarianceKind,
        /// Why an `Auto` row carries the rung it does; `None` under an
        /// explicit method.
        auto_basis: Option<AutoRowBasis>,
        /// The destruction probability of the posterior at each encounter
        /// between the fit epoch and the date: under an explicit method one
        /// entry per encounter whose cumulative destruction probability is too
        /// large for a Gaussian; under `Auto` the encounter that climbed the
        /// row to Monte Carlo. Empty when the engine published none.
        possible_destructions: Vec<PossibleDestruction>,
    },
}

impl Delivery {
    /// `true` when the orbit is a flight of the posterior to the date.
    pub fn is_transported(&self) -> bool {
        matches!(self, Delivery::Transported { .. })
    }

    /// The name of the delivery: `"solved"` or `"transported"`.
    pub fn name(&self) -> &'static str {
        match self {
            Delivery::Solved => "solved",
            Delivery::Transported { .. } => "transported",
        }
    }

    pub(crate) fn from_ffi(r: &sys::EmpyreanODResult, request: TimeScale) -> Result<Self> {
        match r.delivery {
            d if d == sys::EMPYREAN_DELIVERY_SOLVED as i32 => Ok(Delivery::Solved),
            d if d == sys::EMPYREAN_DELIVERY_TRANSPORTED as i32 => {
                let kind =
                    CovarianceKind::from_u8(u8::try_from(r.transport_kind).map_err(|_| {
                        crate::error::Error::invalid_input(format!(
                            "C ABI returned transport kind {} on a transported fit",
                            r.transport_kind
                        ))
                    })?)?;
                let auto_basis = AutoRowBasis::from_ffi(&r.transport_auto_basis, request)?;
                let possible_destructions = if r.possible_destructions.is_null()
                    || r.num_possible_destructions == 0
                {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            r.possible_destructions,
                            r.num_possible_destructions,
                        )
                    }
                    .iter()
                    .map(|d| {
                        Ok(PossibleDestruction {
                            body: crate::warnings::ffi_origin(d.body, "possible destruction body")?,
                            encounter_epoch: Epoch::from_mjd_tdb(d.encounter_epoch_mjd_tdb)
                                .to_scale(request)?,
                            destruction_probability: d.destruction_probability,
                            destruction_probability_upper: d.destruction_probability_upper,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?
                };
                Ok(Delivery::Transported {
                    kind,
                    auto_basis,
                    possible_destructions,
                })
            }
            other => Err(crate::error::Error::invalid_input(format!(
                "C ABI returned unknown delivery code: {other}"
            ))),
        }
    }
}
