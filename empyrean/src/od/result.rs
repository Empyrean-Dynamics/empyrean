//! OD result and result-shaped config types: per-observation residuals,
//! summary statistics, the acceptability verdict, fitted station
//! biases, and the [`DetermineResult`] / [`EvaluateResult`] returned
//! by the determine / evaluate / refine entry points.

use crate::coordinate::Origin;
use crate::joint::ParamDisposition;
use std::ffi::CStr;

use crate::observers::obs_code_from_bytes;
use crate::orbit::Orbit;
use crate::propagate::{CovarianceKind, ForceModelTier, PropagatedState};

/// Why an observation was kept or rejected. The `NotEvaluated` variant
/// is the safe-Rust analogue of the C ABI's "not evaluated" sentinel
/// (`-1`), used on the evaluate path where rejection is not run. A code
/// this build does not name is [`Unknown`](Self::Unknown) with its number,
/// never `NotEvaluated`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectionReason {
    /// Observation passed all rejection criteria.
    Accepted,
    /// Rejected by Layer 1 chi-squared threshold.
    ChiSquared,
    /// Rejected by Layer 1 sigma clipping.
    SigmaClip,
    /// Rejected by Layer 3 information-aware adaptive criterion.
    Adaptive,
    /// Observatory could not be resolved.
    UnsupportedObservatory,
    /// Rejected by Carpino-Milani-Chesley (2003) χ²-with-hysteresis scheme.
    CMC2003,
    /// Rejected by the blunder gate, the CMC2003 hysteresis mechanics at
    /// blunder scale (χ² 100 / 81, a 10σ test). A data error, not a
    /// statistical outlier: distinct from [`CMC2003`](Self::CMC2003), which
    /// is the same mechanics at 3σ outlier scale.
    Blunder,
    /// Skipped because the observation mode is `RAD` (radar). The
    /// optical-only fitter cannot fold radar range / Doppler measurements.
    RadarObservationsUnsupported,
    /// Skipped because the observation mode is `OCC` (stellar
    /// occultation). The optical-only fitter cannot fold occultation
    /// chord timings.
    OccultationObservationsUnsupported,
    /// Tagged by `dc_pipeline`'s multi-arc orchestration: the
    /// observation sits in an opposition group that could not be
    /// reconciled with the in-family fit (sub-arc dynamical
    /// incompatibility, e.g. across a chaotic-capture interval).
    /// Distinct from noise-driven outliers, surfacing the dynamical
    /// regime mismatch separately lets downstream tooling skip past
    /// these without confusing them with measurement error.
    OutsideArc,
    /// The observation's χ² against the published orbit is non-finite, so
    /// it cannot participate in any fit statistic. Reported explicitly so
    /// the row reads as excluded rather than silently counting as used.
    NonFiniteChi2,
    /// The propagation retained no Jacobian / STM at this observation's
    /// epoch, so the observation contributed no row to the normal
    /// equations; it was never part of the fit.
    MissingJacobian,
    /// The row states the MPC's deprecation mark (ADES `deprecated`, `X`):
    /// a fit never takes it. It comes back as a named, unselected row so the
    /// input is accounted for.
    DeprecatedObservation,
    /// The row's spacecraft has no kernel loaded, so no observer position
    /// can be built for it; it is excluded from the fit. Closed by loading
    /// the kernel.
    SpacecraftKernelMissing,
    /// The row's observer could not be built (C ABI code 13); it is
    /// excluded from the fit.
    ObserverConstructionFailed,
    /// The row reached no iteration of the fit, so no criterion was ever
    /// tested against it. Not a rejection.
    NeverAbsorbed,
    /// The row's station carries its position with each observation (the
    /// roving-observer codes `247` and `270`, the occultation code `275`)
    /// and the row states none; it is excluded from the fit. Closed by
    /// supplying the row's longitude, latitude and altitude.
    PerObservationSiteRequired,
    /// No rejection pass ran for this row (C ABI code `-1`, e.g. the
    /// evaluate path). Only that: a code this build does not know reads as
    /// [`Unknown`](Self::Unknown).
    NotEvaluated,
    /// A code the engine reported that this build does not name. The number
    /// is the C ABI code, kept so the row is never read as another reason.
    Unknown(i32),
}

impl RejectionReason {
    pub(super) fn from_int(v: i32) -> Self {
        match v {
            0 => RejectionReason::Accepted,
            1 => RejectionReason::ChiSquared,
            2 => RejectionReason::SigmaClip,
            4 => RejectionReason::Adaptive,
            5 => RejectionReason::UnsupportedObservatory,
            6 => RejectionReason::CMC2003,
            7 => RejectionReason::RadarObservationsUnsupported,
            8 => RejectionReason::OccultationObservationsUnsupported,
            9 => RejectionReason::OutsideArc,
            10 => RejectionReason::NonFiniteChi2,
            11 => RejectionReason::MissingJacobian,
            12 => RejectionReason::SpacecraftKernelMissing,
            13 => RejectionReason::ObserverConstructionFailed,
            14 => RejectionReason::NeverAbsorbed,
            15 => RejectionReason::PerObservationSiteRequired,
            16 => RejectionReason::Blunder,
            17 => RejectionReason::DeprecatedObservation,
            -1 => RejectionReason::NotEvaluated,
            other => RejectionReason::Unknown(other),
        }
    }

    /// The C ABI code of this reason: the inverse of `from_int`.
    pub(crate) fn to_int(self) -> i32 {
        match self {
            RejectionReason::Accepted => 0,
            RejectionReason::ChiSquared => 1,
            RejectionReason::SigmaClip => 2,
            RejectionReason::Adaptive => 4,
            RejectionReason::UnsupportedObservatory => 5,
            RejectionReason::CMC2003 => 6,
            RejectionReason::RadarObservationsUnsupported => 7,
            RejectionReason::OccultationObservationsUnsupported => 8,
            RejectionReason::OutsideArc => 9,
            RejectionReason::NonFiniteChi2 => 10,
            RejectionReason::MissingJacobian => 11,
            RejectionReason::SpacecraftKernelMissing => 12,
            RejectionReason::ObserverConstructionFailed => 13,
            RejectionReason::NeverAbsorbed => 14,
            RejectionReason::PerObservationSiteRequired => 15,
            RejectionReason::Blunder => 16,
            RejectionReason::DeprecatedObservation => 17,
            RejectionReason::NotEvaluated => -1,
            RejectionReason::Unknown(code) => code,
        }
    }
}

/// Which branch of the weighting pipeline supplied a delivered row's base
/// σ. Not recoverable from the σ itself: a floor destroys the value it
/// replaced, so the branch is recorded where it is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigmaSource {
    /// The record's own reported σ (ADES `rmsRA` / `rmsDec`), used
    /// verbatim. Also every delivered radar row.
    Reported,
    /// A station rule a preset constructor installed from a published
    /// floors table (VFCC2017).
    Preset,
    /// A caller-written [`WeightingLayer::ObservatoryRule`](super::weighting::WeightingLayer::ObservatoryRule)
    /// carrying no preset stamp.
    Layer,
    /// [`WeightingConfig::default_sigma_arcsec`](super::weighting::WeightingConfig::default_sigma_arcsec):
    /// no record or rule supplied a σ, or the floor fallback applied it.
    Default,
    /// The row carries no weighted σ at all (its σ columns are NaN): a
    /// skipped stub, an IOD output, or a span-grouped row never evaluated.
    NotWeighted,
    /// The engine reported a σ-provenance this build does not model (a
    /// variant added upstream after these bindings were generated).
    /// Distinct from [`NotWeighted`](Self::NotWeighted): a row weighted by
    /// an unknown branch was still weighted, never reported as unweighted.
    Unknown,
}

impl SigmaSource {
    /// The stable snake_case name of the branch, the same in every file and
    /// channel.
    pub fn name(&self) -> &'static str {
        match self {
            SigmaSource::Reported => "reported",
            SigmaSource::Preset => "preset",
            SigmaSource::Layer => "layer",
            SigmaSource::Default => "default",
            SigmaSource::NotWeighted => "not_weighted",
            SigmaSource::Unknown => "unrecognised",
        }
    }

    /// Inverse of [`name`](Self::name); an unknown name is
    /// [`Unknown`](Self::Unknown), never a valid-looking branch.
    pub fn from_name(name: &str) -> Self {
        match name {
            "reported" => SigmaSource::Reported,
            "preset" => SigmaSource::Preset,
            "layer" => SigmaSource::Layer,
            "default" => SigmaSource::Default,
            "not_weighted" => SigmaSource::NotWeighted,
            _ => SigmaSource::Unknown,
        }
    }

    pub(crate) fn from_int(v: u8) -> Self {
        match v as u32 {
            empyrean_sys::EMPYREAN_SIGMA_SOURCE_REPORTED => SigmaSource::Reported,
            empyrean_sys::EMPYREAN_SIGMA_SOURCE_PRESET => SigmaSource::Preset,
            empyrean_sys::EMPYREAN_SIGMA_SOURCE_LAYER => SigmaSource::Layer,
            empyrean_sys::EMPYREAN_SIGMA_SOURCE_DEFAULT => SigmaSource::Default,
            empyrean_sys::EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED => SigmaSource::NotWeighted,
            // Every unrecognised code (including EMPYREAN_SIGMA_SOURCE_UNKNOWN)
            // decodes to Unknown, never silently to NotWeighted.
            _ => SigmaSource::Unknown,
        }
    }
}

/// The reading a row's observation type rests on, when a VFCC2017 rule
/// weighted it and the row did not state one of the paper's types itself.
/// Delivered beside the row's weight, so a reader sees which type the weight
/// was taken for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeReading {
    /// The row states ADES `mode` `UNK` and is read as photographic, the
    /// paper's rule by epoch.
    UnknownAsPhotographic,
    /// A reading the engine names that this build does not model (a variant
    /// added upstream after these bindings were generated). Never reported
    /// as an absent reading.
    Unrecognised,
}

impl TypeReading {
    /// The stable snake_case name of the reading, the same at every channel.
    pub fn name(&self) -> &'static str {
        match self {
            TypeReading::UnknownAsPhotographic => "unk_as_photographic",
            TypeReading::Unrecognised => "unrecognised",
        }
    }

    /// Decode the wire tag; `None` when the row states its own type or no
    /// VFCC2017 rule weighted it.
    pub(crate) fn from_int(v: u8) -> Option<Self> {
        match v as u32 {
            empyrean_sys::EMPYREAN_TYPE_READING_NONE => None,
            empyrean_sys::EMPYREAN_TYPE_READING_UNK_AS_PHOTOGRAPHIC => {
                Some(TypeReading::UnknownAsPhotographic)
            }
            _ => Some(TypeReading::Unrecognised),
        }
    }

    pub(crate) fn to_int(reading: Option<Self>) -> u8 {
        (match reading {
            None => empyrean_sys::EMPYREAN_TYPE_READING_NONE,
            Some(TypeReading::UnknownAsPhotographic) => {
                empyrean_sys::EMPYREAN_TYPE_READING_UNK_AS_PHOTOGRAPHIC
            }
            Some(TypeReading::Unrecognised) => empyrean_sys::EMPYREAN_TYPE_READING_UNRECOGNIZED,
        }) as u8
    }
}

/// Why a fitted optical row was not corrected for its catalogue's bias.
/// Exactly one of a row's debias record and a reason is set on a fitted
/// optical row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NotDebiased {
    /// Debiasing was switched off in the configuration.
    DebiasingOff,
    /// The row states no star catalogue.
    NoCatalogue,
    /// The row states a catalogue the MPC's list does not name.
    CatalogueUnknown,
    /// The catalogue is one JPL's table does not debias.
    CatalogueNotDebiasedByJpl,
    /// The catalogue is a reference catalogue: the frame itself, with no bias.
    ReferenceCatalogue,
    /// The catalogue has no entry in the loaded table.
    CatalogueNotInTable,
    /// The table has no value for the row's sky cell.
    NoValueForSkyCell,
    /// A reason the engine names that this build does not model. Never
    /// reported as an absent reason.
    Unrecognised,
}

impl NotDebiased {
    /// The stable snake_case name of the reason, the engine's own wire name,
    /// the same at every channel.
    pub fn name(&self) -> &'static str {
        match self {
            NotDebiased::DebiasingOff => "debiasing_off",
            NotDebiased::NoCatalogue => "no_catalogue",
            NotDebiased::CatalogueUnknown => "catalogue_unknown",
            NotDebiased::CatalogueNotDebiasedByJpl => "catalogue_not_debiased_by_jpl",
            NotDebiased::ReferenceCatalogue => "reference_catalogue",
            NotDebiased::CatalogueNotInTable => "catalogue_not_in_table",
            NotDebiased::NoValueForSkyCell => "no_value_for_sky_cell",
            NotDebiased::Unrecognised => "unrecognised",
        }
    }

    /// The reason a name states (the inverse of [`name`](Self::name)); a name
    /// this build does not know is [`Unrecognised`](Self::Unrecognised), never
    /// a valid-looking reason.
    pub fn from_name(name: &str) -> Self {
        use NotDebiased::*;
        [
            DebiasingOff,
            NoCatalogue,
            CatalogueUnknown,
            CatalogueNotDebiasedByJpl,
            ReferenceCatalogue,
            CatalogueNotInTable,
            NoValueForSkyCell,
        ]
        .into_iter()
        .find(|r| r.name() == name)
        .unwrap_or(Unrecognised)
    }

    pub(crate) fn to_int(reason: Option<Self>) -> u8 {
        use empyrean_sys as s;
        (match reason {
            None => s::EMPYREAN_NOT_DEBIASED_NONE,
            Some(NotDebiased::DebiasingOff) => s::EMPYREAN_NOT_DEBIASED_DEBIASING_OFF,
            Some(NotDebiased::NoCatalogue) => s::EMPYREAN_NOT_DEBIASED_NO_CATALOGUE,
            Some(NotDebiased::CatalogueUnknown) => s::EMPYREAN_NOT_DEBIASED_CATALOGUE_UNKNOWN,
            Some(NotDebiased::CatalogueNotDebiasedByJpl) => {
                s::EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_DEBIASED_BY_JPL
            }
            Some(NotDebiased::ReferenceCatalogue) => s::EMPYREAN_NOT_DEBIASED_REFERENCE_CATALOGUE,
            Some(NotDebiased::CatalogueNotInTable) => {
                s::EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_IN_TABLE
            }
            Some(NotDebiased::NoValueForSkyCell) => s::EMPYREAN_NOT_DEBIASED_NO_VALUE_FOR_SKY_CELL,
            Some(NotDebiased::Unrecognised) => s::EMPYREAN_NOT_DEBIASED_UNRECOGNIZED,
        }) as u8
    }

    /// Decode the wire code; `None` when the row was debiased or never
    /// weighted.
    pub(crate) fn from_int(v: u8) -> Option<Self> {
        use empyrean_sys as s;
        match v as u32 {
            s::EMPYREAN_NOT_DEBIASED_NONE => None,
            s::EMPYREAN_NOT_DEBIASED_DEBIASING_OFF => Some(NotDebiased::DebiasingOff),
            s::EMPYREAN_NOT_DEBIASED_NO_CATALOGUE => Some(NotDebiased::NoCatalogue),
            s::EMPYREAN_NOT_DEBIASED_CATALOGUE_UNKNOWN => Some(NotDebiased::CatalogueUnknown),
            s::EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_DEBIASED_BY_JPL => {
                Some(NotDebiased::CatalogueNotDebiasedByJpl)
            }
            s::EMPYREAN_NOT_DEBIASED_REFERENCE_CATALOGUE => Some(NotDebiased::ReferenceCatalogue),
            s::EMPYREAN_NOT_DEBIASED_CATALOGUE_NOT_IN_TABLE => {
                Some(NotDebiased::CatalogueNotInTable)
            }
            s::EMPYREAN_NOT_DEBIASED_NO_VALUE_FOR_SKY_CELL => Some(NotDebiased::NoValueForSkyCell),
            _ => Some(NotDebiased::Unrecognised),
        }
    }
}

/// How many fitted optical rows were not debiased for one reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotDebiasedCount {
    /// Why the rows were not corrected.
    pub reason: NotDebiased,
    /// The optical rows not corrected for that reason.
    pub n_obs: usize,
}

/// Read a delivered array of not-debiased counts.
pub(crate) fn not_debiased_counts_from_ffi(
    ptr: *const empyrean_sys::EmpyreanNotDebiasedCount,
    n: usize,
) -> crate::error::Result<Vec<NotDebiasedCount>> {
    if ptr.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    unsafe { std::slice::from_raw_parts(ptr, n) }
        .iter()
        .map(|c| {
            NotDebiased::from_int(c.reason)
                .map(|reason| NotDebiasedCount {
                    reason,
                    n_obs: c.n_obs,
                })
                .ok_or_else(|| {
                    crate::error::Error::invalid_input(
                        "C ABI returned a not-debiased count with no reason",
                    )
                })
        })
        .collect()
}

/// Read a delivered array of typed fit warnings.
pub(crate) fn od_warnings_from_ffi(
    ptr: *const empyrean_sys::EmpyreanODWarning,
    n: usize,
) -> crate::error::Result<Vec<ODWarning>> {
    if ptr.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    unsafe { std::slice::from_raw_parts(ptr, n) }
        .iter()
        .map(ODWarning::from_ffi)
        .collect()
}

/// The error **law** a delivered row was fitted under.
///
/// A delivered-value type, distinct from the config-input
/// [`NoiseModel`](super::weighting::NoiseModel): the wrapper and
/// `libempyrean` are separately versioned and loaded at run time, so a
/// newer library can mint a law tag this build does not know. Such a tag
/// surfaces as [`Unknown`](Self::Unknown) carrying the raw wire value,
/// never silently as a valid law, mirroring
/// [`DetermineFailureKind::Unknown`] and [`SigmaSource::Unknown`]. The
/// config input enum stays constructible only with valid laws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeliveredNoiseModel {
    /// A law this build knows.
    Known(super::weighting::NoiseModel),
    /// A law tag the loaded library minted that this wrapper does not
    /// model, the raw wire value, kept verbatim. Its appearance means the
    /// library is newer than the wrapper.
    Unknown(u8),
}

impl DeliveredNoiseModel {
    /// The stable name of the law, the same in every file and channel.
    pub fn name(&self) -> &'static str {
        match self {
            DeliveredNoiseModel::Known(super::weighting::NoiseModel::Gaussian) => "gaussian",
            DeliveredNoiseModel::Known(super::weighting::NoiseModel::StudentT { .. }) => {
                "student_t"
            }
            DeliveredNoiseModel::Known(super::weighting::NoiseModel::NightScale { .. }) => {
                "night_scale"
            }
            DeliveredNoiseModel::Unknown(_) => "unrecognised",
        }
    }

    /// The law's degrees of freedom, `NaN` for the Gaussian law and for a law
    /// this build does not model.
    pub fn nu(&self) -> f64 {
        match self {
            DeliveredNoiseModel::Known(super::weighting::NoiseModel::StudentT { nu })
            | DeliveredNoiseModel::Known(super::weighting::NoiseModel::NightScale { nu }) => *nu,
            _ => f64::NAN,
        }
    }

    /// Rebuild a law from its [`name`](Self::name) and [`nu`](Self::nu); a
    /// name this build does not know is [`Unknown`](Self::Unknown) with tag
    /// `255`.
    pub fn from_name(name: &str, nu: f64) -> Self {
        use super::weighting::NoiseModel;
        match name {
            "gaussian" => DeliveredNoiseModel::Known(NoiseModel::Gaussian),
            "student_t" => DeliveredNoiseModel::Known(NoiseModel::StudentT { nu }),
            "night_scale" => DeliveredNoiseModel::Known(NoiseModel::NightScale { nu }),
            _ => DeliveredNoiseModel::Unknown(u8::MAX),
        }
    }

    /// Pack into the C-ABI tagged value, round-tripping an
    /// [`Unknown`](Self::Unknown) tag verbatim (with `nu = NaN`).
    pub(crate) fn to_ffi(self) -> empyrean_sys::EmpyreanNoiseModel {
        match self {
            DeliveredNoiseModel::Known(nm) => nm.to_ffi(),
            DeliveredNoiseModel::Unknown(tag) => {
                empyrean_sys::EmpyreanNoiseModel { tag, nu: f64::NAN }
            }
        }
    }
}

/// The outlier-rejection gate a fit was configured with, as delivered.
///
/// A delivered-value type, distinct from the config-input
/// [`RejectionKind`](super::rejection::RejectionKind), for the same
/// separately-versioned reason as [`DeliveredNoiseModel`]: an unknown gate
/// tag surfaces as [`Unknown`](Self::Unknown) with the raw value, never as
/// a valid gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeliveredRejectionKind {
    /// A gate this build knows.
    Known(super::rejection::RejectionKind),
    /// A gate tag the loaded library minted that this wrapper does not
    /// model, the raw wire value, kept verbatim.
    Unknown(u8),
}

/// Decode the per-row noise-model tag + ν the engine delivered. An
/// unrecognised tag is kept as [`DeliveredNoiseModel::Unknown`], never
/// decoded to a valid law (the library may be newer than the wrapper).
fn noise_model_from_ffi(tag: u8, nu: f64) -> DeliveredNoiseModel {
    use super::weighting::NoiseModel;
    match tag as u32 {
        empyrean_sys::EMPYREAN_NOISE_MODEL_GAUSSIAN => {
            DeliveredNoiseModel::Known(NoiseModel::Gaussian)
        }
        empyrean_sys::EMPYREAN_NOISE_MODEL_STUDENT_T => {
            DeliveredNoiseModel::Known(NoiseModel::StudentT { nu })
        }
        empyrean_sys::EMPYREAN_NOISE_MODEL_NIGHT_SCALE => {
            DeliveredNoiseModel::Known(NoiseModel::NightScale { nu })
        }
        _ => DeliveredNoiseModel::Unknown(tag),
    }
}

/// Decode the configured outlier-rejection gate tag the engine delivered.
/// An unrecognised tag is kept as [`DeliveredRejectionKind::Unknown`],
/// never decoded to a valid gate.
pub(super) fn rejection_kind_from_ffi(v: u8) -> DeliveredRejectionKind {
    use super::rejection::RejectionKind;
    match v as u32 {
        empyrean_sys::EMPYREAN_REJECTION_KIND_ADAPTIVE => {
            DeliveredRejectionKind::Known(RejectionKind::Adaptive)
        }
        empyrean_sys::EMPYREAN_REJECTION_KIND_CMC2003 => {
            DeliveredRejectionKind::Known(RejectionKind::CMC2003)
        }
        empyrean_sys::EMPYREAN_REJECTION_KIND_BLUNDER => {
            DeliveredRejectionKind::Known(RejectionKind::Blunder)
        }
        _ => DeliveredRejectionKind::Unknown(v),
    }
}

/// Per-observation result from orbit determination or evaluation.
///
/// The `obs_id` is what you cross-match to your input ADES rows. NaN
/// values mark stats that weren't computed for the call type (e.g.
/// evaluate doesn't run rejection or influence diagnostics).
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationResidual {
    /// ADES `obsID` (or auto-assigned). Use this to cross-match to
    /// your input observations.
    pub obs_id: String,
    /// ADES object identifier of the fit this row belongs to.
    ///
    /// `Some` for rows from [`Context::determine`](crate::Context::determine),
    /// which fits per object, so residuals from a whole batch can be
    /// concatenated into one table and stay attributable. `None` for
    /// [`Context::evaluate`](crate::Context::evaluate) /
    /// [`Context::refine`](crate::Context::refine), where the caller
    /// supplied the one orbit and there is no grouping key.
    pub object_id: Option<String>,
    /// MPC observatory code.
    pub obs_code: String,
    /// Star catalog used for astrometric reduction (ADES `astCat`).
    pub ast_cat: Option<String>,
    /// Observation epoch.
    pub epoch: crate::Epoch,
    /// RA·cos(Dec) residual (arcseconds).
    pub ra_residual_arcsec: f64,
    /// Dec residual (arcseconds).
    pub dec_residual_arcsec: f64,
    /// Mahalanobis χ² for this observation. NaN if the effective measurement
    /// covariance is unavailable.
    pub chi2: f64,
    /// Degrees of freedom (number of non-NaN residual dimensions).
    pub dof: u32,
    /// χ² survival probability.
    pub probability: f64,
    /// Was this observation used in the fit?
    pub selected: bool,
    /// Effective measurement covariance Σ = W⁻¹ for RA·cos(Dec) (arcsec²), the
    /// Σ for which the Mahalanobis χ² = rᵀ Σ⁻¹ r is exact. NaN if absent.
    pub residual_cov_ra: f64,
    /// Effective measurement covariance Σ = W⁻¹ for Dec (arcsec²), the Σ for
    /// which the Mahalanobis χ² = rᵀ Σ⁻¹ r is exact. NaN if absent.
    pub residual_cov_dec: f64,
    /// Correlation coefficient of the effective measurement covariance Σ = W⁻¹
    /// (dimensionless, [-1, 1]). NaN if absent.
    pub residual_cov_corr: f64,
    /// Why this observation was kept / rejected.
    pub rejection_reason: RejectionReason,
    /// The criterion value (χ², Cook's D, …) that was tested. NaN if not evaluated.
    pub rejection_criterion: f64,
    /// Static threshold the criterion was compared against. NaN if not evaluated.
    pub rejection_threshold: f64,
    /// Effective threshold for adaptive rejection (Layer 3). NaN otherwise.
    pub rejection_effective_threshold: f64,
    /// D-optimality information loss. NaN if no influence pass.
    pub rejection_information_loss: f64,
    /// Cook's distance. NaN if no influence pass.
    pub cooks_distance: f64,
    /// Scalar leverage \\(h_{ii}\\). NaN if no influence pass.
    pub leverage: f64,
    /// Fractional information contribution \\(f_i\\). NaN if no influence pass.
    pub fractional_information: f64,
    /// Along-track residual (arcsec). NaN when no sky-motion rates.
    pub along_track_arcsec: f64,
    /// Cross-track residual (arcsec). NaN when no sky-motion rates.
    pub cross_track_arcsec: f64,
    /// Along-track 1-sigma uncertainty (arcsec). NaN if unavailable.
    pub along_track_error_arcsec: f64,
    /// Cross-track 1-sigma uncertainty (arcsec). NaN if unavailable.
    pub cross_track_error_arcsec: f64,
    /// Position angle of sky motion (deg, East of North). NaN if unavailable.
    pub track_position_angle_deg: f64,
    /// D-optimality information loss on removal, from the influence
    /// pass: \\(\Delta_i = \log\det N - \log\det(N - I_i)\\). NaN if
    /// no influence pass was run; +∞ when removing this observation
    /// makes the normal matrix singular (the observation is
    /// indispensable).
    pub influence_information_loss: f64,
    /// Off-diagonal covariance of the (along-track, cross-track)
    /// residual pair (arcsec²). Together with the AT/CT 1σ fields this
    /// reconstructs the full symmetric 2×2. NaN when unavailable.
    pub along_cross_covariance_arcsec2: f64,
    /// Radar (delay/Doppler) residual block. `None` for optical
    /// observations; on radar rows the optical RA/Dec residual fields
    /// are NaN.
    pub radar: Option<RadarResidual>,
    /// The error **law** this row was fitted under, the global
    /// [`WeightingConfig::noise_model`](super::weighting::WeightingConfig::noise_model)
    /// or the per-station override a rule set for it.
    /// [`DeliveredNoiseModel::Known(NoiseModel::Gaussian)`](DeliveredNoiseModel)
    /// on a default fit and on every radar row;
    /// [`DeliveredNoiseModel::Unknown`] if the loaded library is newer than
    /// this wrapper.
    pub noise_model: DeliveredNoiseModel,
    /// The law's per-row **robust weight** \\(w = \nu/(\nu+\delta^2) \in
    /// (0,1]\\), its down-weighting of this row alone. Exactly `1.0` under
    /// the Gaussian law; smaller for a large residual under a heavy-tailed
    /// law. The quantity the summary [`n_eff`](ResidualSummary::n_eff) is
    /// defined over.
    pub robust_weight: f64,
    /// The RA·cos(Dec) **1σ the fit actually weighted this row with**
    /// (arcsec), every weighting layer folded in. NaN on skipped stubs and
    /// radar rows.
    pub sigma_ra_used_arcsec: f64,
    /// The Dec **1σ the fit actually weighted this row with** (arcsec); see
    /// [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec).
    pub sigma_dec_used_arcsec: f64,
    /// The RA·cos(Dec) **effective 1σ** \\(\sigma_\text{eff} =
    /// \sigma_\text{used}/\sqrt{w}\\) (arcsec): the fitted σ inflated by the
    /// law's down-weighting [`robust_weight`](Self::robust_weight). Equals
    /// [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec) under the
    /// Gaussian law, and is `≥` it in general.
    pub sigma_eff_ra_arcsec: f64,
    /// The Dec effective 1σ (arcsec); see
    /// [`sigma_eff_ra_arcsec`](Self::sigma_eff_ra_arcsec).
    pub sigma_eff_dec_arcsec: f64,
    /// Which branch of the weighting pipeline supplied this row's base σ.
    pub sigma_source: SigmaSource,
    /// The single factor by which this row's base σ was multiplied to reach
    /// [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec), the product of
    /// the observatory rule's factor and the nightly-batch factor. A rule's
    /// `scale` multiplies the row's weight, so its σ factor is
    /// `1 / sqrt(scale)` (a rule `scale` of 4 reads 0.5). `1.0` when no
    /// layer scaled the row. Excludes the floor.
    pub sigma_scale_applied: f64,
    /// The reading this row's observation type rests on, beside its weight:
    /// `None` when the row stated its own type or no VFCC2017 rule weighted
    /// it.
    pub type_reading: Option<TypeReading>,
    /// A radar row's minimal detectable bias: the bias the 1% gate catches with
    /// 80% power, \\(3.42\\,\\sigma/\\sqrt{1-h}\\), in seconds for a delay and hertz
    /// for a Doppler shift; infinite when the row is untestable. `None` on an
    /// optical row.
    pub radar_minimal_detectable_bias: Option<f64>,
    /// A removed radar row's set statistic (Baarda's \\(T_S\\) of the set the row
    /// left with). `None` in the fit, for a kept row and on an optical row.
    pub radar_set_statistic: Option<f64>,
    /// Why this fitted optical row was not debiased; `None` when it was
    /// debiased, and on a radar row.
    pub not_debiased: Option<NotDebiased>,
    /// The reported random error of the row's time (ADES `rmsTime`), seconds,
    /// as the weight read it. `None` when the row states none, and on a radar
    /// row.
    pub rms_time_s: Option<f64>,
    /// The resolution \\(\Delta\\) of the row's stamp, seconds: the stated
    /// ADES `precTime` in seconds, or else the stamp's own digits. The weight
    /// carries \\(\Delta^2/12\\). `None` on a radar row.
    pub stamp_resolution_s: Option<f64>,
    /// The RA·cosδ 1σ of the layered weight **before** the timing terms
    /// (floor, scale, nightly batch), arcseconds. Equal to
    /// [`sigma_ra_used_arcsec`](Self::sigma_ra_used_arcsec) on a row with no
    /// timing term. NaN on radar rows and skipped stubs, as the σ-used fields
    /// are.
    pub sigma_ra_pre_timing_arcsec: f64,
    /// The Dec 1σ before the timing terms, arcseconds; see
    /// [`sigma_ra_pre_timing_arcsec`](Self::sigma_ra_pre_timing_arcsec).
    pub sigma_dec_pre_timing_arcsec: f64,
    /// A radar row's sigma before the Earth-orientation terms: the record's
    /// reported sigma, seconds for a delay and hertz for a Doppler shift.
    /// `None` on an optical row.
    pub sigma_radar_pre_timing: Option<f64>,
}

/// Which radar observable a [`RadarResidual`] refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RadarResidualKind {
    /// Round-trip delay (seconds).
    Delay,
    /// Two-way Doppler shift (hertz).
    Doppler,
}

/// Radar residual block on an [`ObservationResidual`] row.
#[derive(Debug, Clone, PartialEq)]
pub struct RadarResidual {
    /// Which observable the residual refers to (sets the units).
    pub kind: RadarResidualKind,
    /// Observed − predicted: seconds for delay, hertz for Doppler.
    pub residual: f64,
    /// χ² of the radar residual.
    pub chi2: f64,
    /// Degrees of freedom (1 for radar).
    pub dof: u32,
    /// χ² survival probability.
    pub probability: f64,
    /// Combined observed+predicted variance (s² / Hz²), when available.
    pub variance: Option<f64>,
}

impl ObservationResidual {
    pub(super) fn from_ffi(r: &empyrean_sys::EmpyreanObservationResult) -> Self {
        let obs_id = if r.obs_id.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(r.obs_id) }
                .to_string_lossy()
                .into_owned()
        };
        let ast_cat = if r.ast_cat.is_null() {
            None
        } else {
            let s = unsafe { CStr::from_ptr(r.ast_cat) }
                .to_string_lossy()
                .into_owned();
            (!s.is_empty()).then_some(s)
        };
        let object_id = if r.object_id.is_null() {
            None
        } else {
            let s = unsafe { CStr::from_ptr(r.object_id) }
                .to_string_lossy()
                .into_owned();
            (!s.is_empty()).then_some(s)
        };
        Self {
            obs_id,
            object_id,
            obs_code: obs_code_from_bytes(&r.obs_code),
            ast_cat,
            epoch: crate::Epoch::from_mjd_tdb(r.epoch_mjd_tdb),
            ra_residual_arcsec: r.ra_residual_arcsec,
            dec_residual_arcsec: r.dec_residual_arcsec,
            chi2: r.chi2,
            dof: r.dof,
            probability: r.probability,
            selected: r.selected != 0,
            residual_cov_ra: r.residual_cov_ra,
            residual_cov_dec: r.residual_cov_dec,
            residual_cov_corr: r.residual_cov_corr,
            rejection_reason: RejectionReason::from_int(r.rejection_reason),
            rejection_criterion: r.rejection_criterion,
            rejection_threshold: r.rejection_threshold,
            rejection_effective_threshold: r.rejection_effective_threshold,
            rejection_information_loss: r.rejection_information_loss,
            cooks_distance: r.cooks_distance,
            leverage: r.leverage,
            fractional_information: r.fractional_information,
            along_track_arcsec: r.along_track_arcsec,
            cross_track_arcsec: r.cross_track_arcsec,
            along_track_error_arcsec: r.along_track_error_arcsec,
            cross_track_error_arcsec: r.cross_track_error_arcsec,
            track_position_angle_deg: r.track_position_angle_deg,
            influence_information_loss: r.influence_information_loss,
            along_cross_covariance_arcsec2: r.along_cross_covariance_arcsec2,
            radar: (r.has_radar != 0).then(|| RadarResidual {
                kind: if r.radar_kind == empyrean_sys::EMPYREAN_RADAR_KIND_DOPPLER as u8 {
                    RadarResidualKind::Doppler
                } else {
                    RadarResidualKind::Delay
                },
                residual: r.radar_residual,
                chi2: r.radar_chi2,
                dof: r.radar_dof,
                probability: r.radar_probability,
                variance: r.radar_variance.is_finite().then_some(r.radar_variance),
            }),
            noise_model: noise_model_from_ffi(r.noise_model, r.noise_model_nu),
            robust_weight: r.robust_weight,
            sigma_ra_used_arcsec: r.sigma_ra_used_arcsec,
            sigma_dec_used_arcsec: r.sigma_dec_used_arcsec,
            sigma_eff_ra_arcsec: r.sigma_eff_ra_arcsec,
            sigma_eff_dec_arcsec: r.sigma_eff_dec_arcsec,
            sigma_source: SigmaSource::from_int(r.sigma_source),
            sigma_scale_applied: r.sigma_scale_applied,
            type_reading: TypeReading::from_int(r.type_reading),
            radar_minimal_detectable_bias: (!r.radar_minimal_detectable_bias.is_nan())
                .then_some(r.radar_minimal_detectable_bias),
            radar_set_statistic: (!r.radar_set_statistic.is_nan()).then_some(r.radar_set_statistic),
            not_debiased: NotDebiased::from_int(r.not_debiased),
            rms_time_s: (!r.rms_time_s.is_nan()).then_some(r.rms_time_s),
            stamp_resolution_s: (!r.stamp_resolution_s.is_nan()).then_some(r.stamp_resolution_s),
            sigma_ra_pre_timing_arcsec: r.sigma_ra_pre_timing_arcsec,
            sigma_dec_pre_timing_arcsec: r.sigma_dec_pre_timing_arcsec,
            sigma_radar_pre_timing: (!r.sigma_radar_pre_timing.is_nan())
                .then_some(r.sigma_radar_pre_timing),
        }
    }
}

/// Summary statistics over a residual set. AT/CT RMS values are NaN
/// when no sky-motion rates were available.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidualSummary {
    /// Total observations.
    pub num_obs: usize,
    /// Observations selected (used in fit).
    pub num_selected: usize,
    /// Observations rejected.
    pub num_rejected: usize,
    /// **Effective** number of selected observations
    /// \\(n_\text{eff} = (\sum_i w_i)^2 / \sum_i w_i^2\\), with \\(w_i\\) the
    /// per-row [`robust_weight`](ObservationResidual::robust_weight). Equals
    /// [`num_selected`](Self::num_selected) under the Gaussian law; smaller
    /// under a heavy-tailed law. `0.0` when nothing was selected.
    pub n_eff: f64,
    /// Law-aware calibration reference: the median of the nominal 2-DOF
    /// Mahalanobis distance \\(d^2 = r^\top W r\\) the configured law
    /// predicts. \\(2\ln 2 \approx 1.386\\) under the Gaussian law.
    pub expected_median_d2: f64,
    /// Law-aware calibration reference: the fraction of rows the configured
    /// law predicts beyond the 3σ ellipse (\\(d^2 > 9\\)).
    /// \\(e^{-4.5} \approx 0.011\\) under the Gaussian law.
    pub expected_tail: f64,
    /// χ² of selected observations.
    pub chi2: f64,
    /// Effective degrees of freedom.
    pub dof: usize,
    /// Reduced χ² = chi2 / dof. NaN when dof ≤ 0.
    pub reduced_chi2: f64,
    /// RA·cos(Dec) RMS over selected obs (arcsec).
    pub rms_ra_arcsec: f64,
    /// Dec RMS over selected obs (arcsec).
    pub rms_dec_arcsec: f64,
    /// Combined RA·cos(Dec) + Dec residual RMS (arcsec) over the selected
    /// rows, `sqrt((rms_ra² + rms_dec²) / 2)`: smaller by `sqrt(2)` than the
    /// Python `ObservationResults.rms_combined_arcsec`, which has no
    /// division by two. The RMS acceptability gate reads the larger of
    /// `rms_ra_arcsec` and `rms_dec_arcsec`, not this field.
    pub rms_combined_arcsec: f64,
    /// RA RMS over the residuals each normalized by their own σ
    /// (dimensionless, not arcsec).
    pub weighted_rms_ra: f64,
    /// Dec RMS over the residuals each normalized by their own σ
    /// (dimensionless, not arcsec).
    pub weighted_rms_dec: f64,
    /// Combined RA·cos(Dec) + Dec σ-normalized residual RMS (dimensionless).
    pub weighted_rms_combined: f64,
    /// Mean RA·cos(Dec) residual (arcsec).
    pub mean_ra_arcsec: f64,
    /// Mean Dec residual (arcsec).
    pub mean_dec_arcsec: f64,
    /// Standard deviation of RA·cos(Dec) residuals (arcsec).
    pub std_ra_arcsec: f64,
    /// Standard deviation of Dec residuals (arcsec).
    pub std_dec_arcsec: f64,
    /// RMS along-track residual (arcsec). NaN if no AT/CT.
    pub rms_along_track_arcsec: f64,
    /// RMS cross-track residual (arcsec). NaN if no AT/CT.
    pub rms_cross_track_arcsec: f64,
    /// χ² over the selected optical rows. [`chi2`](Self::chi2) is the joint
    /// value when a radar row was selected, and this value otherwise.
    pub optical_chi2: f64,
    /// Degrees of freedom of the selected optical rows.
    pub optical_dof: usize,
    /// Effective degrees of freedom of the optical rows. NaN when not formed.
    pub optical_effective_dof: f64,
    /// Reduced χ² of the optical rows.
    pub optical_reduced_chi2: f64,
    /// Noise degrees of freedom of the optical rows. NaN when not formed.
    pub optical_noise_dof: f64,
    /// Noise reduced χ² of the optical rows. NaN when not formed.
    pub optical_noise_reduced_chi2: f64,
    /// χ² over the selected radar rows (0 when none was selected).
    pub radar_chi2: f64,
    /// Radar rows the fit kept.
    pub num_radar_selected: usize,
    /// Radar rows the rejection removed.
    pub num_radar_rejected: usize,
    /// The redundancy of the kept radar rows, \\(\\sum (1-h)\\). NaN when none.
    pub radar_effective_dof: f64,
}

impl ResidualSummary {
    pub(super) fn from_ffi(s: &empyrean_sys::EmpyreanResidualSummary) -> Self {
        Self {
            num_obs: s.num_obs,
            num_selected: s.num_selected,
            num_rejected: s.num_rejected,
            n_eff: s.n_eff,
            expected_median_d2: s.expected_median_d2,
            expected_tail: s.expected_tail,
            chi2: s.chi2,
            dof: s.dof,
            reduced_chi2: s.reduced_chi2,
            rms_ra_arcsec: s.rms_ra_arcsec,
            rms_dec_arcsec: s.rms_dec_arcsec,
            rms_combined_arcsec: s.rms_combined_arcsec,
            weighted_rms_ra: s.weighted_rms_ra,
            weighted_rms_dec: s.weighted_rms_dec,
            weighted_rms_combined: s.weighted_rms_combined,
            mean_ra_arcsec: s.mean_ra_arcsec,
            mean_dec_arcsec: s.mean_dec_arcsec,
            std_ra_arcsec: s.std_ra_arcsec,
            std_dec_arcsec: s.std_dec_arcsec,
            rms_along_track_arcsec: s.rms_along_track_arcsec,
            rms_cross_track_arcsec: s.rms_cross_track_arcsec,
            optical_chi2: s.optical_chi2,
            optical_dof: s.optical_dof,
            optical_effective_dof: s.optical_effective_dof,
            optical_reduced_chi2: s.optical_reduced_chi2,
            optical_noise_dof: s.optical_noise_dof,
            optical_noise_reduced_chi2: s.optical_noise_reduced_chi2,
            radar_chi2: s.radar_chi2,
            num_radar_selected: s.num_radar_selected,
            num_radar_rejected: s.num_radar_rejected,
            radar_effective_dof: s.radar_effective_dof,
        }
    }
}

/// Coordinate basis tag for OD output covariance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceRepresentation {
    /// `(x, y, z, vx, vy, vz)` covariance.
    Cartesian,
    /// Keplerian-element covariance.
    Keplerian,
    /// Cometary-element covariance.
    Cometary,
    /// Spherical-coordinate covariance.
    Spherical,
}

impl CovarianceRepresentation {
    pub(super) fn from_int(v: i32) -> Self {
        match v {
            0 => Self::Cartesian,
            1 => Self::Keplerian,
            2 => Self::Cometary,
            _ => Self::Spherical,
        }
    }
}

/// The largest number of thrust Δv correction segments one fit can
/// declare, and the length of [`SolveFor::thrust`].
pub const MAX_THRUST_SEGMENTS: usize = 3;

/// What a fit does with each parameter axis (mirrors the engine's
/// `SolveFor`).
///
/// Each axis carries a [`ParamDisposition`] rather than a flag, because
/// the three treatments of a parameter are different operations: solved
/// is estimated, considered inflates the posterior through its
/// measurement partials without being estimated, and fixed is
/// marginalized out. Using one where another is meant is silent: each
/// produces a well-formed covariance.
///
/// Used to request an explicit multi-axis fit via
/// [`SolveForParams::Explicit`], and reported back on
/// [`DetermineResult::dispositions`] as what the fit actually ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolveFor {
    /// Disposition of each Marsden coefficient, in the order A1, A2, A3.
    /// Solving or considering one requires the orbit to carry a non-grav
    /// covariance.
    pub marsden: [ParamDisposition; 3],
    /// Disposition of the non-grav time delay DT. Solving it requires
    /// the Marsden block solved plus a DT value and prior variance.
    pub dt: ParamDisposition,
    /// Disposition of the SRP AMRAT. Requires an SRP slot carrying an
    /// AMRAT prior variance.
    pub amrat: ParamDisposition,
    /// Disposition of each **declared** thrust Δv segment, positional
    /// with the orbit's `correction_covariances`.
    ///
    /// Positional rather than a count: a considered or fixed segment
    /// sits between solved ones as readily as after them, and a count
    /// cannot say which burn is which. Entries beyond the declared
    /// count must be [`ParamDisposition::Fixed`].
    pub thrust: [ParamDisposition; MAX_THRUST_SEGMENTS],
}

impl Default for SolveFor {
    /// Every axis [`Fixed`](ParamDisposition::Fixed), the state-only
    /// set, and what a `false` flag always meant.
    fn default() -> Self {
        Self {
            marsden: [ParamDisposition::Fixed; 3],
            dt: ParamDisposition::Fixed,
            amrat: ParamDisposition::Fixed,
            thrust: [ParamDisposition::Fixed; MAX_THRUST_SEGMENTS],
        }
    }
}

impl SolveFor {
    /// Solve the leading `segments` burns, leaving the rest fixed.
    ///
    /// Refuses an over-budget request rather than saturating: clamping
    /// would turn a four-segment request into a three-segment fit and
    /// marginalize the fourth burn without a word.
    pub fn with_leading_thrust(mut self, segments: usize) -> crate::error::Result<Self> {
        if segments > MAX_THRUST_SEGMENTS {
            return Err(crate::error::Error::invalid_input(format!(
                "requested {segments} thrust segments but the engine's \
                 maximum is {MAX_THRUST_SEGMENTS}, the 17-column wide budget \
                 is shared across the state, Marsden, DT, AMRAT and thrust \
                 axes"
            )));
        }
        for d in self.thrust.iter_mut().take(segments) {
            *d = ParamDisposition::Solved;
        }
        Ok(self)
    }

    /// How many thrust segments this fit solves.
    pub fn solved_thrust_segments(&self) -> usize {
        self.thrust.iter().filter(|d| d.is_solved()).count()
    }

    /// How many thrust segments this fit considers.
    pub fn considered_thrust_segments(&self) -> usize {
        self.thrust.iter().filter(|d| d.is_considered()).count()
    }

    /// Recover the solved axes from a tagged [`SolvedCovariance`].
    ///
    /// Only ever reports `Solved` or `Fixed`: a solved-covariance's slot
    /// tags record what occupied a column, and a considered axis
    /// occupies none. A result's true partition, including which axes
    /// were considered, is [`DetermineResult::dispositions`], which the engine
    /// reports directly.
    fn from_covariance(cov: &SolvedCovariance) -> Self {
        let d = |present: bool| {
            if present {
                ParamDisposition::Solved
            } else {
                ParamDisposition::Fixed
            }
        };
        let mut thrust = [ParamDisposition::Fixed; MAX_THRUST_SEGMENTS];
        for slot in thrust.iter_mut().take(cov.thrust_slots.len()) {
            *slot = ParamDisposition::Solved;
        }
        Self {
            marsden: cov.marsden_slots.map(|slot| d(slot.is_some())),
            dt: d(cov.dt_slot.is_some()),
            amrat: d(cov.amrat_slot.is_some()),
            thrust,
        }
    }

    pub(crate) fn to_ffi(self) -> empyrean_sys::EmpyreanSolveFor {
        let mut thrust_dispositions = [ParamDisposition::Fixed.to_ffi(); MAX_THRUST_SEGMENTS];
        for (i, d) in self.thrust.iter().enumerate() {
            thrust_dispositions[i] = d.to_ffi();
        }
        empyrean_sys::EmpyreanSolveFor {
            marsden: self.marsden.map(ParamDisposition::to_ffi),
            dt: self.dt.to_ffi(),
            amrat: self.amrat.to_ffi(),
            thrust_dispositions,
        }
    }

    pub(crate) fn from_ffi(f: &empyrean_sys::EmpyreanSolveFor) -> crate::error::Result<Self> {
        let mut thrust = [ParamDisposition::Fixed; MAX_THRUST_SEGMENTS];
        for (i, d) in f.thrust_dispositions.iter().enumerate() {
            thrust[i] = ParamDisposition::from_ffi(*d, &format!("thrust[{i}]"))?;
        }
        Ok(Self {
            marsden: [
                ParamDisposition::from_ffi(f.marsden[0], "marsden[0]")?,
                ParamDisposition::from_ffi(f.marsden[1], "marsden[1]")?,
                ParamDisposition::from_ffi(f.marsden[2], "marsden[2]")?,
            ],
            dt: ParamDisposition::from_ffi(f.dt, "dt")?,
            amrat: ParamDisposition::from_ffi(f.amrat, "amrat")?,
            thrust,
        })
    }
}

/// Solve-for parameter set used by differential correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveForParams {
    /// Solve only for the 6-element state vector.
    StateOnly,
    /// Solve for state + (A1, A2, A3) non-grav coefficients (9 params).
    StateAndNonGrav,
    /// Start with state-only and escalate to the 9-parameter set
    /// automatically (see [`AutoEscalationPolicy`](super::AutoEscalationPolicy)).
    Auto,
    /// Solve an explicit multi-axis set (any of Marsden / DT / AMRAT /
    /// thrust) that the coarse variants can't name. On the config it
    /// carries the requested axes; on a result it is reconstructed from
    /// the solved covariance's slot tags.
    Explicit(SolveFor),
}

impl SolveForParams {
    /// Reconstruct the solve-for set that produced a fit. The C ABI
    /// reports a coarse integer code; an `Explicit` fit's exact axes are
    /// recovered from the solved covariance's slot tags.
    pub(super) fn from_result(code: i32, cov: Option<&SolvedCovariance>) -> Self {
        match code {
            0 => Self::StateOnly,
            1 => Self::StateAndNonGrav,
            3 => Self::Explicit(cov.map(SolveFor::from_covariance).unwrap_or_default()),
            _ => Self::Auto,
        }
    }
    pub(super) fn to_int(self) -> i32 {
        match self {
            Self::StateOnly => 0,
            Self::StateAndNonGrav => 1,
            Self::Auto => 2,
            Self::Explicit(_) => 3,
        }
    }
    /// The per-axis flags this request implies, set on the C config's
    /// `solve_for_flags` (read only when `to_int() == 3`).
    pub(super) fn flags(self) -> SolveFor {
        match self {
            Self::StateOnly | Self::Auto => SolveFor::default(),
            Self::StateAndNonGrav => SolveFor {
                marsden: [ParamDisposition::Solved; 3],
                ..SolveFor::default()
            },
            Self::Explicit(sf) => sf,
        }
    }
}

/// Output epoch for the fitted orbit.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum OutputEpoch {
    /// Midpoint of the observation arc (default). Resolved against
    /// the active observation set (not the full input arc) so multi-
    /// year arcs whose mid-arc target lies in a chaotic interval keep
    /// the integrator anchor inside the IOD opposition window.
    #[default]
    MidArc,
    /// Epoch of the last observation. Resolved against the active
    /// observation set.
    LastObservation,
    /// Anchor at the IOD-derived epoch; the state stays where the
    /// initial-orbit determination produced it. Matches OrbFit's
    /// `epoch.eq0` and find_orb's "anchor at most recent good fit"
    /// pattern.
    IODEpoch,
    /// Explicit output epoch. A scale-carrying input (same shape as a
    /// thrust-arc time): converted to TDB once at the FFI boundary.
    Epoch(crate::Epoch),
}

/// Origin-policy selector for the OD pipeline.
///
/// Mirrors `scott::od::OriginPolicy`; controls whether the
/// determine / evaluate / refine pipeline tries a heliocentric →
/// body-centric Earth cascade ([`OriginPolicy::Auto`], default) or
/// pins to a specific central body
/// ([`OriginPolicy::Explicit`]). Auto handles TCOs / minimoons /
/// geocentric impactors / chaotic-capture interiors without per-
/// object regime classification by the caller; Explicit is required
/// for cataloged satellites where heliocentric Gauss is unphysical
/// and recommended for pipelines that already know the regime.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum OriginPolicy {
    /// Selects the central body (heliocentric vs Earth-centric)
    /// automatically. Default.
    #[default]
    Auto,
    /// Pin IOD + DC to a specific central body. Skips the cascade.
    Explicit(crate::coordinate::Origin),
}

impl From<crate::coordinate::Origin> for OriginPolicy {
    fn from(origin: crate::coordinate::Origin) -> Self {
        Self::Explicit(origin)
    }
}

/// Acceptability sub-checks reported on a [`DetermineResult`].
///
/// The `*_value` fields carry the measured statistic; the
/// `*_threshold` fields the bound it was compared against; the `*_ok`
/// flags the verdict on each individual gate.
///
/// # Aggregate verdicts
///
/// Two aggregate flags summarise the report:
///
/// - [`fit_acceptable`](Self::fit_acceptable) is the **AND** of the
///   fit-quality gates:
///   `converged_ok` ∧ `covariance_ok` ∧ `reduced_chi2_ok` ∧ `rms_ok` ∧
///   `residual_isotropy_ok`. It answers: did the differential
///   correction land on a numerically valid fit whose residuals look
///   like noise rather than signal?
/// - [`extrapolation_acceptable`](Self::extrapolation_acceptable) is
///   `fit_acceptable` **AND** the trustworthy-forward-propagation
///   gates: `arc_coverage_ok` ∧ `fractional_sigma_a_ok`. It answers:
///   on top of being a valid fit, is the arc long enough and the
///   semi-major-axis uncertainty tight enough that propagating the
///   orbit forward is meaningful?
///
/// Use `fit_acceptable` to gate publication-quality residuals; use
/// `extrapolation_acceptable` to gate forward propagation, ephemeris
/// generation, or impact-risk assessment. Tighten the underlying
/// thresholds in
/// [`AcceptabilityThresholds`](super::AcceptabilityThresholds) for
/// impact-monitoring orbits,
/// loosen for short-arc discovery fits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcceptabilityReport {
    /// Aggregate verdict on fit quality.
    pub fit_acceptable: bool,
    /// Aggregate verdict on whether the orbit may be safely extrapolated forward.
    pub extrapolation_acceptable: bool,
    /// Did the differential correction converge?
    pub converged_ok: bool,
    /// Did the reduced χ² pass its threshold?
    pub reduced_chi2_ok: bool,
    /// Measured reduced χ².
    pub reduced_chi2_value: f64,
    /// Threshold the reduced χ² was compared against.
    pub reduced_chi2_threshold: f64,
    /// Did the residual RMS pass its threshold?
    pub rms_ok: bool,
    /// Measured RMS (arcsec).
    pub rms_value_arcsec: f64,
    /// Threshold the RMS was compared against (arcsec).
    pub rms_threshold_arcsec: f64,
    /// Did the AT/CT ratio pass the residual-isotropy gate?
    pub residual_isotropy_ok: bool,
    /// Measured AT/CT ratio.
    pub at_ct_ratio_value: f64,
    /// Threshold the AT/CT ratio was compared against.
    pub at_ct_ratio_threshold: f64,
    /// Is the fitted covariance positive-definite?
    pub covariance_ok: bool,
    /// Is the observation arc long enough?
    pub arc_coverage_ok: bool,
    /// Measured arc length (days).
    pub arc_days_value: f64,
    /// Minimum arc length threshold (days).
    pub arc_days_threshold: f64,
    /// Did σₐ / max(|a|, 1 au) pass its threshold?
    pub fractional_sigma_a_ok: bool,
    /// Measured σₐ / max(|a|, 1 au) of the barycentric osculating orbit at
    /// the fit's output epoch (it changes with the output epoch).
    pub fractional_sigma_a_value: f64,
    /// Threshold for σₐ / |a|.
    pub fractional_sigma_a_threshold: f64,
    /// Did the fit retain enough of its input? `false` means the
    /// residual bars above describe a heavily pruned subset.
    ///
    /// Reproduce the fraction from
    /// [`selection_fraction_value`](Self::selection_fraction_value), not
    /// from [`ResidualSummary`]; the summary counts merged radar /
    /// occultation stub rows that were never candidates for outlier
    /// pruning, so its ratio is a different (smaller) number.
    pub selection_fraction_ok: bool,
    /// Fraction of the SUBMITTED optical observations retained. The
    /// denominator is the optical rows the caller submitted (after the mode
    /// partition), so a row dropped at observer construction, an
    /// unresolvable site, an unsupported mode, counts as not selected,
    /// just like an outlier the fit pruned.
    pub selection_fraction_value: f64,
    /// Minimum retained fraction the gate required.
    pub selection_fraction_threshold: f64,
    /// Do the SELECTED observations still span enough of the arc to
    /// extrapolate across it? This is the coverage axis
    /// [`extrapolation_acceptable`](Self::extrapolation_acceptable)
    /// gates on, a strict tightening of the full-span
    /// [`arc_coverage_ok`](Self::arc_coverage_ok).
    pub selected_arc_coverage_ok: bool,
    /// Arc span (days) over the selected observations only. NaN when
    /// nothing was selected.
    pub selected_arc_days_value: f64,
    /// Selected-span / full-span ratio.
    pub selected_arc_fraction_value: f64,
    /// Minimum span ratio the gate required.
    pub selected_arc_fraction_threshold: f64,
    /// Were the most-recent observations kept? The asymmetric backstop
    /// the span ratio cannot provide: it catches a short recent tail
    /// rejected off a long arc, where the ratio still passes but the
    /// discarded rows are the ones nearest a forward extrapolation
    /// target.
    pub trailing_gap_ok: bool,
    /// Days between the last selected and the last full-arc
    /// observation. `0.0` when the last kept observation is the last
    /// observation; NaN when nothing was selected.
    pub trailing_gap_days_value: f64,
    /// Largest trailing gap the gate allowed (days).
    pub trailing_gap_threshold: f64,
    /// Radar astrometry joint-fit acceptability. `None` when no radar
    /// contributed to the fit, which is never the same as `Some(false)`.
    pub radar_fit_ok: Option<bool>,
    /// The residual gates alone passed (convergence, covariance, reduced
    /// chi2, RMS, isotropy). A fit with good residuals is not acceptable
    /// when it kept too little of its arc: [`fit_acceptable`](Self::fit_acceptable)
    /// is this AND [`kept_coverage_ok`](Self::kept_coverage_ok).
    pub residuals_acceptable: bool,
    /// The rows the fit kept cover enough of the submitted arc.
    pub kept_coverage_ok: bool,
    /// The coverage the fit kept (0 to 1); NaN when not computable.
    pub kept_coverage_value: f64,
    /// The least coverage the gate required; NaN when not computable.
    pub kept_coverage_threshold: f64,
}

impl AcceptabilityReport {
    /// Why the fit is not acceptable, in words; `None` when it is. A fit with
    /// good residuals that kept too little of its arc says so.
    pub fn why_not_acceptable(&self) -> Option<String> {
        if self.fit_acceptable {
            return None;
        }
        if self.residuals_acceptable && !self.kept_coverage_ok {
            return Some(format!(
                "the residuals are acceptable, but the fit kept {:.3} of its arc and the gate requires {:.3}",
                self.kept_coverage_value, self.kept_coverage_threshold
            ));
        }
        if !self.residuals_acceptable && self.kept_coverage_ok {
            return Some("the residual gates did not pass".to_string());
        }
        Some(format!(
            "the residual gates did not pass and the fit kept {:.3} of its arc (the gate requires {:.3})",
            self.kept_coverage_value, self.kept_coverage_threshold
        ))
    }

    pub(super) fn from_ffi(r: &empyrean_sys::EmpyreanAcceptabilityReport) -> Self {
        Self {
            fit_acceptable: r.fit_acceptable != 0,
            extrapolation_acceptable: r.extrapolation_acceptable != 0,
            converged_ok: r.converged_ok != 0,
            reduced_chi2_ok: r.reduced_chi2_ok != 0,
            reduced_chi2_value: r.reduced_chi2_value,
            reduced_chi2_threshold: r.reduced_chi2_threshold,
            rms_ok: r.rms_ok != 0,
            rms_value_arcsec: r.rms_value_arcsec,
            rms_threshold_arcsec: r.rms_threshold_arcsec,
            residual_isotropy_ok: r.residual_isotropy_ok != 0,
            at_ct_ratio_value: r.at_ct_ratio_value,
            at_ct_ratio_threshold: r.at_ct_ratio_threshold,
            covariance_ok: r.covariance_ok != 0,
            arc_coverage_ok: r.arc_coverage_ok != 0,
            arc_days_value: r.arc_days_value,
            arc_days_threshold: r.arc_days_threshold,
            fractional_sigma_a_ok: r.fractional_sigma_a_ok != 0,
            fractional_sigma_a_value: r.fractional_sigma_a_value,
            fractional_sigma_a_threshold: r.fractional_sigma_a_threshold,
            selection_fraction_ok: r.selection_fraction_ok != 0,
            selection_fraction_value: r.selection_fraction_value,
            selection_fraction_threshold: r.selection_fraction_threshold,
            selected_arc_coverage_ok: r.selected_arc_coverage_ok != 0,
            selected_arc_days_value: r.selected_arc_days_value,
            selected_arc_fraction_value: r.selected_arc_fraction_value,
            selected_arc_fraction_threshold: r.selected_arc_fraction_threshold,
            trailing_gap_ok: r.trailing_gap_ok != 0,
            trailing_gap_days_value: r.trailing_gap_days_value,
            trailing_gap_threshold: r.trailing_gap_threshold,
            radar_fit_ok: match r.radar_fit_ok {
                1 => Some(true),
                0 => Some(false),
                _ => None,
            },
            residuals_acceptable: r.residuals_acceptable != 0,
            kept_coverage_ok: r.kept_coverage_ok != 0,
            kept_coverage_value: r.kept_coverage_value,
            kept_coverage_threshold: r.kept_coverage_threshold,
        }
    }
}

/// One per-station fitted nuisance bias.
///
/// Populated rows correspond to stations that met the
/// `min_obs_per_station` threshold during the Schur-eliminated bias
/// fit. Significance is the maximum of `|bᵢ|/σᵢ` across the populated
/// components; a value ≥ 3 indicates the data is pushing against the
/// prior on at least one component.
#[derive(Debug, Clone, PartialEq)]
pub struct StationBias {
    /// MPC observatory code.
    pub obs_code: String,
    /// Number of observations from this station used in the fit.
    pub n_obs: usize,
    /// Fitted RA bias (arcsec).
    pub bias_ra_arcsec: f64,
    /// 1-σ uncertainty on the RA bias (arcsec).
    pub sigma_ra_arcsec: f64,
    /// Fitted Dec bias (arcsec).
    pub bias_dec_arcsec: f64,
    /// 1-σ uncertainty on the Dec bias (arcsec).
    pub sigma_dec_arcsec: f64,
    /// Fitted timing bias (seconds), when the timing nuisance is active.
    pub bias_timing_sec: Option<f64>,
    /// 1-σ uncertainty on the timing bias (seconds).
    pub sigma_timing_sec: Option<f64>,
    /// Maximum of `|bᵢ|/σᵢ` across the populated components; values
    /// ≥ 3 indicate the data is constraining the bias against the prior.
    pub significance: f64,
}

impl StationBias {
    pub(super) fn from_ffi(b: &empyrean_sys::EmpyreanStationBias) -> Self {
        let obs_code = if b.obs_code.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(b.obs_code) }
                .to_string_lossy()
                .into_owned()
        };
        let (bias_t, sigma_t) = if b.has_timing != 0 {
            (Some(b.bias_timing_sec), Some(b.sigma_timing_sec))
        } else {
            (None, None)
        };
        Self {
            obs_code,
            n_obs: b.n_obs,
            bias_ra_arcsec: b.bias_ra_arcsec,
            sigma_ra_arcsec: b.sigma_ra_arcsec,
            bias_dec_arcsec: b.bias_dec_arcsec,
            sigma_dec_arcsec: b.sigma_dec_arcsec,
            bias_timing_sec: bias_t,
            sigma_timing_sec: sigma_t,
            significance: b.significance,
        }
    }
}

/// Full tagged solved-parameter covariance from a wide OD fit.
///
/// The `matrix` is the real solved covariance, sized `width × width`
/// (row-major); parameters are located by the slot fields, never by
/// width (width 9 is Marsden-only OR one thrust segment). Canonical
/// order is `[state 6 | Marsden 3 | DT 1 | AMRAT 1 | thrust 3×k]`. The Δv
/// axes are integration-frame components (see
/// [`DetermineResult::dv_frame`]).
#[derive(Debug, Clone, PartialEq)]
pub struct SolvedCovariance {
    /// The solved covariance, sized `width × width` (row-major).
    pub matrix: Vec<Vec<f64>>,
    /// Solved width (6..=17 under the current engine).
    pub width: usize,
    /// Column of each Marsden coefficient (A1, A2, A3), `None` for a
    /// coefficient that was not solved. The three are independent.
    pub marsden_slots: [Option<usize>; 3],
    /// Column of the DT scalar, when DT was solved.
    pub dt_slot: Option<usize>,
    /// Column of the AMRAT scalar, when AMRAT was solved.
    pub amrat_slot: Option<usize>,
    /// Column triples of each fitted thrust Δv segment (one `[i,i+1,i+2]`
    /// per solved segment).
    pub thrust_slots: Vec<[usize; 3]>,
}

impl SolvedCovariance {
    pub(super) fn from_ffi(c: &empyrean_sys::EmpyreanSolvedCovariance) -> Self {
        let width = c.width as usize;
        let matrix = (0..width)
            .map(|i| (0..width).map(|j| c.matrix[i][j]).collect())
            .collect();
        let slot = |v: u32| (v != empyrean_sys::EMPYREAN_SLOT_NONE).then_some(v as usize);
        let thrust_slots = (0..c.thrust_count as usize)
            .map(|i| {
                let r = c.thrust_slots[i];
                [r[0] as usize, r[1] as usize, r[2] as usize]
            })
            .collect();
        Self {
            matrix,
            width,
            marsden_slots: c.marsden_slots.map(slot),
            dt_slot: slot(c.dt_slot),
            amrat_slot: slot(c.amrat_slot),
            thrust_slots,
        }
    }
}

/// Photometric model for the post-OD phase-function fit.
///
/// In [`Auto`](Self::Auto) the fit climbs a model ladder,
/// H-only → HG12 → HG1G2, admitting the richest model the arc's
/// phase-angle coverage and magnitude count support, and reports the
/// one it actually fit on [`PhotometryResult::model_used`] (never
/// `Auto`). An explicit value pins a specific model. HG12 / HG1G2
/// follow Muinonen et al. (2010); H-only holds the slope fixed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PhotometryModel {
    /// Auto-select up the ladder (H-only → HG12 → HG1G2) by data richness.
    #[default]
    Auto,
    /// Fit only the absolute magnitude H (fixed slope).
    HOnly,
    /// Two-parameter H, G.
    HG,
    /// Two-parameter H, G12 (Muinonen et al. 2010).
    HG12,
    /// Three-parameter H, G1, G2 (Muinonen et al. 2010).
    HG1G2,
}

impl PhotometryModel {
    pub(super) fn to_int(self) -> i32 {
        (match self {
            Self::Auto => empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_AUTO,
            Self::HOnly => empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HONLY,
            Self::HG => empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HG,
            Self::HG12 => empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HG12,
            Self::HG1G2 => empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HG1G2,
        }) as i32
    }
    fn from_int(v: i32) -> Self {
        match v as u32 {
            empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HONLY => Self::HOnly,
            empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HG => Self::HG,
            empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HG12 => Self::HG12,
            empyrean_sys::EMPYREAN_PHOTOMETRY_MODEL_HG1G2 => Self::HG1G2,
            _ => Self::Auto,
        }
    }
}

/// Per-band photometric fit statistics.
#[derive(Debug, Clone, PartialEq)]
pub struct BandStat {
    /// Photometric band tag.
    pub band: String,
    /// Number of observations in this band.
    pub n: usize,
    /// Band→V offset applied (mag).
    pub offset_applied: f64,
    /// Mean residual in V (mag).
    pub mean_residual: f64,
    /// RMS residual in V (mag).
    pub rms: f64,
}

impl BandStat {
    fn from_ffi(b: &empyrean_sys::EmpyreanBandStat) -> Self {
        let band = if b.band.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(b.band) }
                .to_string_lossy()
                .into_owned()
        };
        Self {
            band,
            n: b.n,
            offset_applied: b.offset_applied,
            mean_residual: b.mean_residual,
            rms: b.rms,
        }
    }
}

/// One model-ladder gate decision from the photometric fit.
#[derive(Debug, Clone, PartialEq)]
pub struct GateRecord {
    /// Model the gate evaluated.
    pub model: PhotometryModel,
    /// Whether the model was admitted.
    pub passed: bool,
    /// Human-readable gate reason.
    pub reason: String,
}

impl GateRecord {
    fn from_ffi(g: &empyrean_sys::EmpyreanGateRecord) -> Self {
        let reason = if g.reason.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(g.reason) }
                .to_string_lossy()
                .into_owned()
        };
        Self {
            model: PhotometryModel::from_int(g.model),
            passed: g.passed != 0,
            reason,
        }
    }
}

/// Post-OD photometric solution, an H/G fit over the arc's magnitudes,
/// run after the orbit is solved (photometry has no astrometric
/// partials, so it never touches the state). H carries honest σ via
/// [`covariance`](Self::covariance).
#[derive(Debug, Clone, PartialEq)]
pub struct PhotometryResult {
    /// Fitted absolute magnitude H (mag).
    pub h: f64,
    /// First slope parameter (G / G12 / G1 by model).
    pub slope1: f64,
    /// Second slope parameter (G2 for HG1G2; unused otherwise).
    pub slope2: f64,
    /// Parameter covariance (H, slope1, slope2), when available.
    pub covariance: Option<[[f64; 3]; 3]>,
    /// Model actually fitted (never [`PhotometryModel::Auto`]).
    pub model_used: PhotometryModel,
    /// Reduced χ² of the photometric fit over its used magnitudes.
    pub reduced_chi2: f64,
    /// Whether a simplex constraint was active on the fitted slopes.
    pub constraint_active: bool,
    /// Magnitudes used in the fit.
    pub n_mags_used: usize,
    /// Magnitudes rejected by the photometric outlier pass.
    pub n_mags_rejected_photometric: usize,
    /// Observations carrying no magnitude.
    pub n_obs_without_mags: usize,
    /// Magnitudes drawn from astrometrically-selected observations.
    pub n_mags_from_astrometric_selected: usize,
    /// Magnitudes drawn from astrometrically-rejected observations.
    pub n_mags_from_astrometric_rejected: usize,
    /// Minimum phase angle of the fitted magnitudes (deg).
    pub alpha_min_deg: f64,
    /// Maximum phase angle of the fitted magnitudes (deg).
    pub alpha_max_deg: f64,
    /// Phase-angle span of the fitted magnitudes (deg).
    pub alpha_span_deg: f64,
    /// Per-band statistics.
    pub per_band: Vec<BandStat>,
    /// Model-ladder gate records.
    pub gates: Vec<GateRecord>,
    /// Magnitudes excluded from the fit because their photometric band
    /// has no adopted V-band conversion (unknown/unspecified band
    /// codes, comet total/nuclear magnitudes). The observations'
    /// astrometry is unaffected.
    pub n_mags_dropped_unconvertible: usize,
    /// Distinct band codes that were dropped, sorted.
    pub dropped_bands: Vec<String>,
}

impl PhotometryResult {
    pub(super) fn from_ffi(p: &empyrean_sys::EmpyreanODPhotometryResult) -> Self {
        let covariance = (p.has_covariance != 0).then_some(p.covariance);
        let per_band = if p.per_band.is_null() || p.num_per_band == 0 {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(p.per_band, p.num_per_band)
                    .iter()
                    .map(BandStat::from_ffi)
                    .collect()
            }
        };
        let gates = if p.gates.is_null() || p.num_gates == 0 {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(p.gates, p.num_gates)
                    .iter()
                    .map(GateRecord::from_ffi)
                    .collect()
            }
        };
        Self {
            h: p.h,
            slope1: p.slope1,
            slope2: p.slope2,
            covariance,
            model_used: PhotometryModel::from_int(p.model_used),
            reduced_chi2: p.reduced_chi2,
            constraint_active: p.constraint_active != 0,
            n_mags_used: p.n_mags_used,
            n_mags_rejected_photometric: p.n_mags_rejected_photometric,
            n_obs_without_mags: p.n_obs_without_mags,
            n_mags_from_astrometric_selected: p.n_mags_from_astrometric_selected,
            n_mags_from_astrometric_rejected: p.n_mags_from_astrometric_rejected,
            alpha_min_deg: p.alpha_min_deg,
            alpha_max_deg: p.alpha_max_deg,
            alpha_span_deg: p.alpha_span_deg,
            per_band,
            gates,
            n_mags_dropped_unconvertible: p.n_mags_dropped_unconvertible,
            dropped_bands: if p.dropped_bands.is_null() || p.num_dropped_bands == 0 {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(p.dropped_bands, p.num_dropped_bands)
                        .iter()
                        .map(|&b| {
                            if b.is_null() {
                                String::new()
                            } else {
                                CStr::from_ptr(b).to_string_lossy().into_owned()
                            }
                        })
                        .collect()
                }
            },
        }
    }
}

/// The intervening event named by a
/// [`CovarianceTrust::EncounterIntervenes`] verdict.
#[derive(Debug, Clone, PartialEq)]
pub enum TrustGateEvent {
    /// A close approach to a massive body lies inside the covariance
    /// validity window.
    CloseApproach {
        /// Name of the body approached (e.g. `"Earth"`).
        body: String,
        /// Epoch of the close-approach signal.
        epoch: crate::Epoch,
        /// Approach distance at the signal (au).
        distance_au: f64,
    },
    /// The nonlinearity ratio exceeded its threshold; the second
    /// moment is no longer well-described by the linear map.
    HighNonlinearity {
        /// Epoch of the threshold crossing.
        epoch: crate::Epoch,
        /// The nonlinearity ratio at the crossing.
        nonlinearity: f64,
        /// The threshold it exceeded.
        threshold: f64,
    },
}

/// Event-aware trust verdict on the delivered covariance, evaluated
/// over its validity window on the converged orbit. Absence
/// (`DetermineResult::covariance_trust == None`) means the call path
/// ran no gate; absence of a verdict is not trust.
#[derive(Debug, Clone, PartialEq)]
pub enum CovarianceTrust {
    /// No intervening close approach and a 6-state solve; the linear
    /// covariance may be used as delivered.
    Trusted,
    /// A close approach (or high-nonlinearity crossing) lies inside the
    /// window; do not extrapolate the linear covariance across it;
    /// escalate to nonlinear uncertainty propagation (second-order when
    /// `second_order_recoverable`, otherwise sampling).
    EncounterIntervenes {
        /// The earliest intervening event in the window.
        event: TrustGateEvent,
        /// The fit's solved-for width.
        solved_width: u32,
        /// Whether a second-order state-only correction can recover the
        /// encounter (solved width 6).
        second_order_recoverable: bool,
    },
    /// The fit solved more than the 6-state, so the delivered 6×6 is a
    /// marginal of a wider fit, a conservative flag.
    WeaklyDeterminedHighN {
        /// The fit's solved-for width (> 6).
        solved_width: u32,
    },
}

impl TrustGateEvent {
    /// Re-express the event epoch in `scale`. The trust event is an
    /// engine-found instant inside the OD result, so it is handed back in
    /// the OD result's scale (the observations' scale).
    fn into_scale(self, scale: crate::TimeScale) -> crate::error::Result<Self> {
        Ok(match self {
            Self::CloseApproach {
                body,
                epoch,
                distance_au,
            } => Self::CloseApproach {
                body,
                epoch: epoch.to_scale(scale)?,
                distance_au,
            },
            Self::HighNonlinearity {
                epoch,
                nonlinearity,
                threshold,
            } => Self::HighNonlinearity {
                epoch: epoch.to_scale(scale)?,
                nonlinearity,
                threshold,
            },
        })
    }
}

impl CovarianceTrust {
    /// Re-express the trust event's epoch in `scale` (the OD result's
    /// scale). Only [`EncounterIntervenes`](Self::EncounterIntervenes)
    /// carries an event epoch.
    pub(super) fn into_scale(self, scale: crate::TimeScale) -> crate::error::Result<Self> {
        Ok(match self {
            Self::EncounterIntervenes {
                event,
                solved_width,
                second_order_recoverable,
            } => Self::EncounterIntervenes {
                event: event.into_scale(scale)?,
                solved_width,
                second_order_recoverable,
            },
            other => other,
        })
    }
}

impl CovarianceTrust {
    /// Decode the C-ABI trust field group. `None` ⇔ `NOT_EVALUATED`.
    pub(super) fn from_ffi(r: &empyrean_sys::EmpyreanODResult) -> Option<Self> {
        match r.covariance_trust {
            empyrean_sys::EMPYREAN_COVARIANCE_TRUST_TRUSTED => Some(CovarianceTrust::Trusted),
            empyrean_sys::EMPYREAN_COVARIANCE_TRUST_ENCOUNTER_INTERVENES => {
                let event =
                    if r.trust_event_kind == empyrean_sys::EMPYREAN_TRUST_EVENT_HIGH_NONLINEARITY {
                        TrustGateEvent::HighNonlinearity {
                            epoch: crate::Epoch::from_mjd_tdb(r.trust_event_epoch_mjd_tdb),
                            nonlinearity: r.trust_event_nonlinearity,
                            threshold: r.trust_event_threshold,
                        }
                    } else {
                        TrustGateEvent::CloseApproach {
                            body: if r.trust_event_body.is_null() {
                                String::new()
                            } else {
                                unsafe { CStr::from_ptr(r.trust_event_body) }
                                    .to_string_lossy()
                                    .into_owned()
                            },
                            epoch: crate::Epoch::from_mjd_tdb(r.trust_event_epoch_mjd_tdb),
                            distance_au: r.trust_event_distance_au,
                        }
                    };
                Some(CovarianceTrust::EncounterIntervenes {
                    event,
                    solved_width: r.trust_solved_width,
                    second_order_recoverable: r.trust_second_order_recoverable != 0,
                })
            }
            empyrean_sys::EMPYREAN_COVARIANCE_TRUST_WEAKLY_DETERMINED_HIGH_N => {
                Some(CovarianceTrust::WeaklyDeterminedHighN {
                    solved_width: r.trust_solved_width,
                })
            }
            _ => None,
        }
    }
}

/// Which criterion ended the solve that produced a fit's published
/// state.
///
/// Read this rather than inferring convergence from
/// [`DetermineResult::update_norm`], which is the μ-damped accepted step
/// and is not comparable to `ODConfig::convergence_tol` in either
/// direction.
///
/// # Fieldless, deliberately
///
/// The engine's own enum carries a payload on two arms: the damping
/// value that exceeded the cap, and the trial count of the exhausted
/// iteration. Neither crosses the C ABI as part of the stop code: μ at
/// termination is published for every path as
/// [`DetermineResult::mu_final`], which is where a
/// [`DampingExhausted`](Self::DampingExhausted) fit's μ is read, and the
/// trial count has no ABI field. Carrying half a payload here would
/// invite matching on a value that is only sometimes present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverStop {
    /// The scaled gradient at the accepted point fell below `gtol`
    /// (MINPACK cosine form). Tested before the step test, so it says
    /// nothing about how large the remaining Gauss-Newton step was.
    GradientTolerance,
    /// The **undamped** Gauss-Newton step's quadratic form fell below
    /// [`ODConfig::convergence_tol`](crate::ODConfig::convergence_tol).
    /// The only stop on the ordinary LM path under which
    /// [`DetermineResult::gn_step_qnorm`] is bounded by that tolerance.
    StepTolerance,
    /// Actual and predicted reduction of the last accepted step both
    /// fell below `ftol`·Φ under a consistent model.
    CostTolerance,
    /// The outer iteration budget ran out while the solve was still
    /// moving. **Not** a convergence.
    MaxIterations,
    /// Damping exceeded the driver's cap while rejecting trials: no
    /// improving step exists from that point at any μ. Not a
    /// convergence, but see [`StalledDelivered`](Self::StalledDelivered),
    /// the verdict when such a point is nonetheless statistically
    /// stationary. The μ that exceeded the cap is
    /// [`DetermineResult::mu_final`].
    DampingExhausted,
    /// The inner trial budget ran out inside one outer iteration without
    /// an acceptance. Not a convergence; same caveat as
    /// [`DampingExhausted`](Self::DampingExhausted).
    InnerTrialsExhausted,
    /// No solver criterion latched, and the iterate was delivered anyway
    /// by the stable-stall acceptance.
    /// [`DetermineResult::stall_delivery`] carries the numbers that
    /// earned it, including the solver's own verdict underneath.
    StalledDelivered,
    /// The closing polish ended above the convergence tolerance because
    /// the steps stopped contracting (two in a row did not lower the step
    /// decrement fourfold, one did not lower it, an exact evaluation
    /// failed, or the step budget ran out). That is all it states: it does
    /// not say why the steps did not contract. A convergence, delivered
    /// with no chi-squared gate, but not one of the solver's own
    /// criteria: the criterion that latched was the statistical one and
    /// not the one asked for. The last step that was kept is the
    /// delivered point.
    NoiseFloor,
    /// The solver reported a termination this engine build cannot name:
    /// the optimizer grew a variant ahead of the mapping.
    ///
    /// Never folded into one of the arms above, and never reported as
    /// absent: a stop that fired but cannot be named is not the same as
    /// no stop at all.
    Unrecognized,
}

impl SolverStop {
    /// Decode the C-ABI `EMPYREAN_SOLVER_STOP_*` code. `None` ⇔
    /// `NOT_REPORTED`: the result did not come from a solver run.
    ///
    /// A code this build does not know maps to
    /// [`Unrecognized`](Self::Unrecognized) rather than to `None`, for
    /// the same reason the engine has that variant: an unnamed stop is
    /// not a missing one.
    pub(super) fn from_int(code: i32) -> Option<Self> {
        match code {
            empyrean_sys::EMPYREAN_SOLVER_STOP_NOT_REPORTED => None,
            empyrean_sys::EMPYREAN_SOLVER_STOP_GRADIENT_TOLERANCE => {
                Some(SolverStop::GradientTolerance)
            }
            empyrean_sys::EMPYREAN_SOLVER_STOP_STEP_TOLERANCE => Some(SolverStop::StepTolerance),
            empyrean_sys::EMPYREAN_SOLVER_STOP_COST_TOLERANCE => Some(SolverStop::CostTolerance),
            empyrean_sys::EMPYREAN_SOLVER_STOP_MAX_ITERATIONS => Some(SolverStop::MaxIterations),
            empyrean_sys::EMPYREAN_SOLVER_STOP_DAMPING_EXHAUSTED => {
                Some(SolverStop::DampingExhausted)
            }
            empyrean_sys::EMPYREAN_SOLVER_STOP_INNER_TRIALS_EXHAUSTED => {
                Some(SolverStop::InnerTrialsExhausted)
            }
            empyrean_sys::EMPYREAN_SOLVER_STOP_STALLED_DELIVERED => {
                Some(SolverStop::StalledDelivered)
            }
            empyrean_sys::EMPYREAN_SOLVER_STOP_NOISE_FLOOR => Some(SolverStop::NoiseFloor),
            _ => Some(SolverStop::Unrecognized),
        }
    }

    /// Stable lowercase tag, matching the engine's own serialization.
    pub fn as_str(&self) -> &'static str {
        match self {
            SolverStop::GradientTolerance => "gradient_tolerance",
            SolverStop::StepTolerance => "step_tolerance",
            SolverStop::CostTolerance => "cost_tolerance",
            SolverStop::MaxIterations => "max_iterations",
            SolverStop::DampingExhausted => "damping_exhausted",
            SolverStop::InnerTrialsExhausted => "inner_trials_exhausted",
            SolverStop::StalledDelivered => "stalled_delivered",
            SolverStop::NoiseFloor => "noise_floor",
            SolverStop::Unrecognized => "unrecognized",
        }
    }

    /// Whether this stop is one of the solver's own convergence criteria:
    /// the solve ended because it arrived, not because it ran out of
    /// budget or damping.
    ///
    /// [`StalledDelivered`](Self::StalledDelivered) is deliberately
    /// `false`: the acceptance delivers such a fit, but no criterion
    /// latched, and a consumer asking this question is asking about the
    /// solver.
    pub fn is_solver_criterion(&self) -> bool {
        matches!(
            self,
            SolverStop::GradientTolerance | SolverStop::StepTolerance | SolverStop::CostTolerance
        )
    }
}

/// The numbers behind a fit delivered by the stable-stall acceptance,
/// one whose final solve latched no convergence criterion but was
/// stationary to a small fraction of its own formal σ with χ² clearing
/// the fit-quality bars.
///
/// Present as [`DetermineResult::stall_delivery`] exactly when
/// [`DetermineResult::termination`] is
/// [`SolverStop::StalledDelivered`]. `None` is the ordinary case; a
/// consumer that wants the strict convergence contract checks for it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StallDelivery {
    /// What the SOLVER reported before the acceptance overrode the
    /// verdict, always [`SolverStop::DampingExhausted`] or
    /// [`SolverStop::InnerTrialsExhausted`], the only two stops the
    /// acceptance considers. Kept beside
    /// [`DetermineResult::termination`] so the delivery's verdict and
    /// the solver's own are both readable and neither is inferred from
    /// the other.
    pub underlying_stop: SolverStop,
    /// \\(q\\) of the undamped Gauss-Newton step at the delivered
    /// iterate, the quantity `convergence_tol` bounds and did not bound
    /// here. \\(\sqrt{q}\\) is the remaining step in the fit's own
    /// formal σ.
    pub gn_qnorm: f64,
    /// The **resolved** convergence tolerance the stall was judged
    /// against, delivered because `ODConfig::convergence_tol` carries a
    /// "use the engine default" sentinel and the enforced value is
    /// therefore not recoverable from the config that was passed in.
    pub convergence_tol: f64,
    /// Reduced χ² of the OPTICAL family alone at the delivered iterate.
    ///
    /// The full objective's reduced χ² and the bar both were held to are
    /// already on [`DetermineResult::acceptability`], and the delivery's
    /// μ and iteration count are already
    /// [`DetermineResult::mu_final`] and
    /// [`DetermineResult::final_solve_iterations`]; a stall-delivered
    /// fit's final solve IS the stalled solve.
    pub optical_reduced_chi2: f64,
}

impl StallDelivery {
    /// The remaining undamped Gauss-Newton step in units of the fit's
    /// own formal 1σ, \\(\sqrt{q}\\), the number to quote when saying
    /// how far from stationary the delivered iterate is.
    pub fn step_sigmas(&self) -> f64 {
        self.gn_qnorm.sqrt()
    }

    /// Decode the C-ABI `stall_*` field group. `None` when the fit was
    /// not stall-delivered.
    pub(super) fn from_ffi(r: &empyrean_sys::EmpyreanODResult) -> Option<Self> {
        (r.stall_delivered == 1).then(|| StallDelivery {
            underlying_stop: SolverStop::from_int(r.stall_underlying_stop)
                .unwrap_or(SolverStop::Unrecognized),
            gn_qnorm: r.stall_gn_qnorm,
            convergence_tol: r.stall_convergence_tol,
            optical_reduced_chi2: r.stall_optical_reduced_chi2,
        })
    }
}

/// Result of a differential-correction orbit determination.
#[derive(Debug, Clone, PartialEq)]
pub struct DetermineResult {
    /// Fitted orbit, a fully re-feedable [`Orbit`] carrying the fitted
    /// state, its covariance, and the **absolute** non-gravitational model
    /// (A1/A2/A3 + g(r) + thermal-lag `dt`). Pass it straight back into
    /// [`Context::evaluate`](crate::Context::evaluate),
    /// [`Context::refine`](crate::Context::refine),
    /// [`Context::propagate`](crate::Context::propagate), or
    /// [`Context::compute_impact_probabilities`](crate::Context::compute_impact_probabilities)
    /// with no reconstruction. For the bare state snapshot
    /// (position/velocity), use [`state`](Self::state).
    pub orbit: Orbit,
    /// The fit itself, at [`fit_epoch`](Self::fit_epoch): the orbit a refit, a
    /// [`refine`](crate::Context::refine) or a plan takes as its prior. When
    /// [`delivery`](Self::delivery) is [`Delivery::Solved`](crate::od::Delivery::Solved) it is
    /// [`orbit`](Self::orbit), bit for bit. When the date asked lay outside
    /// the data it is the posterior [`orbit`](Self::orbit) was flown from; a
    /// transported orbit can be a sampled row (a survivors' moment with its
    /// mean offset), which a fit, a refine and a plan refuse as a prior.
    pub posterior: Orbit,
    /// The Cartesian state of [`posterior`](Self::posterior) (position au,
    /// velocity au/day), in its own frame and origin, beside
    /// [`cartesian`](Self::cartesian) for the delivered orbit.
    pub posterior_cartesian: [f64; 6],
    /// The posterior's 6x6 covariance in the delivered representation, as
    /// [`covariance`](Self::covariance) is the delivered row's.
    pub posterior_covariance: [[f64; 6]; 6],
    /// The epoch the fit was solved at (the epoch of [`posterior`](Self::posterior)),
    /// in the observations' scale. Everything the solve produced
    /// (residuals, summary, acceptability, station biases, nuisance
    /// covariance, offsets, photometry, the selection) is stated here.
    pub fit_epoch: crate::Epoch,
    /// Whether [`orbit`](Self::orbit) was solved at the date asked or is the
    /// engine's flight of the posterior to it, by which method, why `Auto`
    /// chose it and the destruction probability at each encounter on the
    /// way.
    pub delivery: super::Delivery,
    /// The mean of the delivered distribution minus the nominal state of
    /// [`orbit`](Self::orbit) (position au, velocity au/day), when the
    /// delivered row carries a first moment beside its covariance (a sampled
    /// or second-order row of a transported delivery under `Auto`); the
    /// covariance is then central about the nominal plus this offset. `None`
    /// on a solved delivery and on a first-order transport.
    pub covariance_mean_offset: Option<[f64; 6]>,
    /// Per-observation residuals + rejection / influence diagnostics.
    pub residuals: Vec<ObservationResidual>,
    /// Summary statistics.
    pub summary: ResidualSummary,
    /// Iterations used in the final DC pass.
    pub iterations: u32,
    /// **NOT the quantity
    /// [`ODConfig::convergence_tol`](crate::ODConfig::convergence_tol)
    /// bounds.** The μ-DAMPED last ACCEPTED step's \\(q\\)-norm
    /// (Δx^T N Δx), the size of the step the solver actually took,
    /// after Levenberg-Marquardt damping.
    ///
    /// The tolerance is tested on the *undamped* Gauss-Newton step,
    /// published as [`gn_step_qnorm`](Self::gn_step_qnorm). The two are
    /// incomparable in BOTH directions: a converged fit routinely
    /// reports an `update_norm` orders of magnitude ABOVE
    /// `convergence_tol` (damping is light near the optimum, so the step
    /// taken is large), while a solve thrashing to
    /// [`SolverStop::DampingExhausted`] reports one orders of magnitude
    /// BELOW it (μ has crushed every step to nothing). Read
    /// [`termination`](Self::termination) and
    /// [`gn_step_qnorm`](Self::gn_step_qnorm) for convergence, or
    /// [`acceptability`](Self::acceptability) for the fit-quality
    /// verdict.
    ///
    /// A fit with nuisance parameters (per-station biases) runs the same
    /// solver on the Schur-reduced normal equations, and this is the same
    /// quantity for that solve.
    ///
    /// Exactly `0.0` with [`accepted_steps`](Self::accepted_steps)` == 0`
    /// means the solver latched a criterion at its STARTING point and
    /// never accepted a step; the incoming iterate was already
    /// stationary. It does not mean "a step of size zero was taken".
    pub update_norm: f64,
    /// Did the DC reach its stopping criterion?
    pub converged: bool,
    /// The fitted Cartesian state `(x, y, z, vx, vy, vz)` in the delivered
    /// frame (au, au/day), whatever representation [`orbit`](Self::orbit) is
    /// delivered in.
    pub cartesian: [f64; 6],
    /// Fitted 6×6 state covariance, in [`covariance_representation`](Self::covariance_representation).
    pub covariance: [[f64; 6]; 6],
    /// Coordinate basis of [`covariance`](Self::covariance) /
    /// [`covariance_9x9`](Self::covariance_9x9).
    pub covariance_representation: CovarianceRepresentation,
    /// Full 9×9 covariance over (state, A1, A2, A3) when solving for non-grav.
    pub covariance_9x9: Option<[[f64; 9]; 9]>,
    /// Cumulative non-grav parameter corrections (ΔA1, ΔA2, ΔA3) when present.
    pub non_grav_delta: Option<[f64; 3]>,
    /// Number of rejection-refit passes performed.
    pub rejection_passes: u32,
    /// The outlier-rejection gate this fit was configured with, named
    /// whether or not it ran (read it beside
    /// [`rejection_enabled`](Self::rejection_enabled)).
    /// [`DeliveredRejectionKind::Unknown`] if the loaded library is newer
    /// than this wrapper.
    pub rejection_kind: DeliveredRejectionKind,
    /// Whether outlier rejection actually ran this fit, the engine's
    /// resolution of the [`RejectionConfig::enabled`](super::rejection::RejectionConfig::enabled)
    /// tri-state. When `false`, [`rejection_kind`](Self::rejection_kind)
    /// names a gate that never ran.
    pub rejection_enabled: bool,
    /// The weighting the fit used: the published table, the σ policy and the
    /// nightly layer, as the engine recorded them.
    pub weighting_used: super::weighting::WeightingUsed,
    /// How many fitted optical rows were not debiased, by reason. Empty when
    /// every fitted optical row was debiased.
    pub not_debiased: Vec<NotDebiasedCount>,
    /// Number of oppositions fit.
    pub num_oppositions_fit: u32,
    /// Force model tier actually used.
    pub force_model_used: ForceModelTier,
    /// Solve-for parameter set that produced this fit.
    pub solve_for_used: SolveForParams,
    /// Structured fit-quality verdict.
    pub acceptability: AcceptabilityReport,
    /// Per-station fitted RA/Dec biases when `fit_station_biases` was
    /// active. Empty otherwise.
    pub station_biases: Vec<StationBias>,
    /// Full tagged solved-parameter covariance when the fit solved any
    /// wide axis (Marsden / DT / AMRAT / thrust). `None` for a state-only
    /// fit. The go-forward covariance for all solved widths; the legacy
    /// [`covariance_9x9`](Self::covariance_9x9) is kept for one window.
    pub solved_covariance: Option<SolvedCovariance>,
    /// Cumulative non-grav time-delay correction ΔDT (days), when DT was solved.
    pub dt_delta: Option<f64>,
    /// Cumulative SRP AMRAT correction (m²/kg), when AMRAT was solved.
    pub amrat_delta: Option<f64>,
    /// Per-segment fitted thrust Δv (m/s), expressed in
    /// [`dv_frame`](Self::dv_frame), indexed by **declared** segment.
    ///
    /// `None` at a segment this fit did not solve; that burn has no
    /// correction, and a zero there would read as a fitted Δv of exactly
    /// zero. Shares one index space with
    /// [`thrust_correction_covariances`](Self::thrust_correction_covariances)
    /// and [`dispositions`](Self::dispositions)`.thrust`.
    pub thrust_delta_m_per_s: Vec<Option<[f64; 3]>>,
    /// Per-segment fitted Δv correction covariances (au/day)², indexed
    /// by **declared** segment.
    ///
    /// `None` at a segment this fit did not solve: a considered or fixed
    /// burn has no posterior, and echoing its prior here would republish
    /// a prior under a posterior's name. Read
    /// [`dispositions`](Self::dispositions)`.thrust[i]` before the
    /// block.
    pub thrust_correction_covariances: Vec<Option<[[f64; 3]; 3]>>,
    /// Integration frame the thrust Δv components are expressed in.
    /// `None` when no thrust was solved.
    pub dv_frame: Option<crate::coordinate::Frame>,
    /// The Δv corrections (au/day) on the thrust record of the returned
    /// [`orbit`](Self::orbit), one per declared segment, stated in
    /// [`dv_frame`](Self::dv_frame). A solved segment holds the solved
    /// correction, any other the correction as given. Empty when the fit
    /// carried no thrust record. The same burns ride `orbit.thrust`.
    pub orbit_dv_corrections: Vec<[f64; 3]>,
    /// Post-OD photometric solution when photometry was requested and ran.
    pub photometry: Option<PhotometryResult>,
    /// Event-aware trust verdict on the delivered covariance. `None`
    /// when the call path ran no trust gate; absence of a verdict is
    /// not trust.
    pub covariance_trust: Option<CovarianceTrust>,
    /// What the fit did with each parameter axis the orbit declared.
    ///
    /// Without it a covariance is ambiguous. An axis the fit
    /// **considered** already has its uncertainty inside the delivered
    /// 6×6, so re-attaching a prior to it double-counts; an axis held
    /// **fixed** contributed nothing, so attaching a prior is
    /// conservative and correct. Same covariance, opposite conclusions.
    ///
    /// Reports the request as resolved against the orbit, so under
    /// [`SolveForParams::Auto`] it names the width the fit actually ran
    /// at rather than the width requested.
    pub dispositions: SolveFor,
    /// Non-fatal conditions the fit reports about itself, chiefly
    /// supplied covariance it deliberately did not use.
    ///
    /// Empty on a fit that used everything it was given, which is the
    /// common case. These are delivered payload rather than log lines: a
    /// dropped prior cross term changes how the σ for that slot should
    /// be read.
    pub warnings: Vec<String>,
    /// Which criterion ended the solve that produced the published
    /// state. `None` only on a result that did not come from a solver
    /// run; every fit this crate delivers names its stop.
    pub termination: Option<SolverStop>,
    /// Quadratic form of the **undamped** Gauss-Newton step, the only
    /// number here comparable to
    /// [`ODConfig::convergence_tol`](crate::ODConfig::convergence_tol),
    /// and the one the solver's step test is decided on.
    ///
    /// \\(q = \mathbf{h}_{\text{GN}}^\top A\,\mathbf{h}_{\text{GN}}\\)
    /// with \\(A = \Sigma^{-1}\\), so \\(\sqrt{q}\\) is the remaining
    /// step measured in the fit's own formal σ.
    ///
    /// `q <= convergence_tol` is guaranteed only under
    /// [`SolverStop::StepTolerance`]. Under [`SolverStop::NoiseFloor`] `q`
    /// is at or under the statistical tolerance of \\(10^{-5}\\); under the
    /// gradient, cost and stall verdicts the fit is delivered as converged
    /// with `q` legitimately above the tolerance.
    ///
    /// It is the remaining step at the delivered iterate, measured by
    /// re-assembling the system there and solving it undamped; on a fit
    /// with nuisance parameters that system is the Schur-reduced one.
    ///
    /// `None` when the undamped system was singular at the returned
    /// point, or on a result that did not come from a solver run.
    pub gn_step_qnorm: Option<f64>,
    /// Levenberg-Marquardt damping at termination. Large μ beside a
    /// small [`update_norm`](Self::update_norm) is the signature of a
    /// stalled solve rather than a converged one.
    ///
    /// Every solver run reports it, whatever the fit solves for; `None` only
    /// on a result that did not come from a solver run.
    pub mu_final: Option<f64>,
    /// Steps the solve actually ACCEPTED, trials that passed the
    /// gain-ratio test and moved the iterate.
    ///
    /// `0` says the solver latched a criterion at its starting point and
    /// never moved: the incoming orbit was already stationary for this
    /// observation set. That is what disambiguates
    /// [`update_norm`](Self::update_norm)'s `0.0` sentinel.
    ///
    /// Counted per SOLVE, so it describes the same solve as
    /// [`final_solve_iterations`](Self::final_solve_iterations), never a
    /// total across the rejection-refit passes.
    pub accepted_steps: u32,
    /// Iterations spent by the solve that produced the published state,
    /// the one [`update_norm`](Self::update_norm),
    /// [`termination`](Self::termination),
    /// [`gn_step_qnorm`](Self::gn_step_qnorm) and
    /// [`accepted_steps`](Self::accepted_steps) all describe.
    ///
    /// Additive disambiguator for [`iterations`](Self::iterations),
    /// whose composition varies by entry point; this one never does.
    /// `None` on a result that did not come from a solver run.
    pub final_solve_iterations: Option<usize>,
    /// `Some` when this fit was delivered by the stable-stall acceptance
    /// rather than by a convergence criterion; see [`StallDelivery`]
    /// for the numbers that earned it.
    ///
    /// `None` is the ordinary case. A consumer that wants the strict
    /// convergence contract checks `stall_delivery.is_none()`.
    pub stall_delivery: Option<StallDelivery>,
    /// The kind of covariance this fit actually delivered. Always
    /// [`CovarianceKind::Linear`](crate::CovarianceKind::Linear): the
    /// differential-correction fit is first-order by construction, and a
    /// [`UncertaintyMethod::auto`](crate::UncertaintyMethod::auto) request
    /// on the config resolves to it, a resolution also named on
    /// [`warnings`](Self::warnings). Every richer method is refused by name
    /// before a fit is produced, so this never reads anything but the
    /// linear kind on a delivered result. The OD analogue of
    /// [`PlanResult::resolved_method`](crate::PlanResult::resolved_method):
    /// one vocabulary, the covariance-kind vocabulary, for what kind of
    /// covariance a result carries, while the requested method stays
    /// visible on the config's `uncertainty_method` knob.
    pub resolved_method: crate::CovarianceKind,
    /// The same conditions as [`warnings`](Self::warnings), typed: same
    /// order, same length, each with its kind, its numbers and the message.
    pub od_warnings: Vec<ODWarning>,
    /// The other solutions the initial orbit's window held, flown through
    /// the whole arc: `Some` on a batch [`determine`](crate::Context::determine)
    /// (empty when the window held one solution), `None` on a path that does
    /// not look for them (`refine`, a session fit), never an empty list that
    /// could mean either.
    pub alternate_solutions: Option<Vec<AlternateSolution>>,
    /// The test that decided whether an automatic fit was delivered with its
    /// non-gravitational coefficients solved. `None` when no wider fit was
    /// judged (the solve stayed gravity only without trying one, the request
    /// fixed its width, or a starting orbit's coefficients made the wider
    /// fit the request).
    pub non_grav_significance: Option<super::fit_record::NonGravSignificance>,
    /// The model of a captured object under `Auto`: the capture check, every
    /// candidate beyond gravity and what came of it, the radial test and the
    /// model delivered. `None` when the fit ran no selection.
    pub non_grav_selection: Option<super::captured::NonGravSelection>,
    /// The radiation-pressure coefficient times area over mass the delivered
    /// \\( A_1 \\) implies, with its sigma. `None` when the fit has none.
    pub cr_area_to_mass: Option<super::captured::CrAreaToMass>,
    /// Trials on which the geodesic-acceleration correction was declined and
    /// the most recent reason. A count of zero is a real zero: it never
    /// declined.
    pub geodesic_declines: super::fit_record::GeodesicDeclines,
    /// Which removal schedule the rejection ran.
    pub rejection_schedule: super::fit_record::RejectionScheduleRun,
    /// What the delivered fit did with the prior the caller supplied.
    pub prior_outcome: super::fit_record::PriorOutcome,
    /// The posterior covariance of every nuisance parameter of the fit and
    /// its cross with the solved parameters. `None` iff the fit has no
    /// nuisance parameter.
    pub nuisance_covariance: Option<super::fit_record::NuisanceCovariance>,
    /// The fitted TT minus UT1 offset of each correlation window the arc
    /// touches, in window order. Empty iff no row read the TT minus UT1
    /// model.
    pub tt_minus_ut1_offsets: Vec<super::fit_record::TTMinusUT1Offset>,
    /// Where the delivered non-gravitational law came from. `None` when the
    /// delivered fit carries no \\( A_1, A_2, A_3 \\).
    ///
    /// This field and the five that follow are returned by `determine`,
    /// `refine` and every `Session` fit, single or batch, and are written to
    /// the `fit_summary` file. `evaluate` returns residuals only: it fits
    /// nothing, so it has no value for any of them.
    pub non_grav_model_source: Option<super::fit_path::NonGravModelSource>,
    /// The two-law comparison an Auto fit ran: per-family scores, the summed
    /// scaled difference, the threshold and the verdict. `None` when none
    /// ran.
    pub non_grav_model_comparison: Option<super::fit_path::NonGravModelComparison>,
    /// Undamped Gauss-Newton restarts the delivered fit took across its
    /// solves to step out of damping-exhausted stops. A real zero: the rescue
    /// never fired.
    pub gn_rescues: usize,
    /// The merges the outward ladder made before its first fit, in order.
    /// Empty when the first set stood alone and on every path that is not
    /// the outward ladder.
    pub ladder_merges: Vec<super::fit_path::LadderMerge>,
    /// What the arc-truncation policy read, tried and delivered. `None` when
    /// the policy never looked (`refine`, a session fit, a fit that fixed its
    /// width), which is not "the fit abandoned nothing".
    pub truncation_escalation: Option<super::fit_path::ArcTruncationEscalation>,
    /// The other law's converged fit, a whole result, retained when the
    /// two-law comparison ran and both laws converged. `None` when no
    /// comparison ran, when it was refused, and when the second fit failed.
    pub alternate_law_fit: Option<Box<DetermineResult>>,
}

impl DetermineResult {
    /// The outlier rejection the fit ran, by name: `adaptive`, `cmc2003` or
    /// `blunder` when a gate ran, `off` when none did, `unrecognized(n)` for
    /// a gate this build has no name for.
    pub fn rejection_name(&self) -> String {
        if !self.rejection_enabled {
            return "off".to_string();
        }
        match self.rejection_kind {
            DeliveredRejectionKind::Known(super::rejection::RejectionKind::Adaptive) => {
                "adaptive".to_string()
            }
            DeliveredRejectionKind::Known(super::rejection::RejectionKind::CMC2003) => {
                "cmc2003".to_string()
            }
            DeliveredRejectionKind::Known(super::rejection::RejectionKind::Blunder) => {
                "blunder".to_string()
            }
            DeliveredRejectionKind::Unknown(tag) => format!("unrecognized({tag})"),
        }
    }
}

impl DetermineResult {
    /// The fitted orbit as a bare Cartesian state snapshot
    /// (epoch + position + velocity + covariance).
    ///
    /// Convenience for callers that want the flat numbers rather than the
    /// re-feedable [`orbit`](Self::orbit). The STM/STT are absent: orbit
    /// determination does not emit a state-transition matrix, and the
    /// resolved covariance kind is [`CovarianceKind::Linear`] (the fitted
    /// formal covariance). The covariance is reported in
    /// [`covariance_representation`](Self::covariance_representation).
    pub fn state(&self) -> PropagatedState {
        self.state_of(&self.orbit, self.cartesian, self.covariance)
    }

    /// The posterior as a bare Cartesian state snapshot, as
    /// [`state`](Self::state) is the delivered orbit's.
    pub fn posterior_state(&self) -> PropagatedState {
        self.state_of(
            &self.posterior,
            self.posterior_cartesian,
            self.posterior_covariance,
        )
    }

    fn state_of(&self, orbit: &Orbit, e: [f64; 6], covariance: [[f64; 6]; 6]) -> PropagatedState {
        let st = &orbit.state;
        PropagatedState {
            epoch: st.epoch,
            position: [e[0], e[1], e[2]],
            velocity: [e[3], e[4], e[5]],
            origin: st.origin,
            frame: st.frame,
            covariance: Some(covariance),
            // The fit's own packed joint, from the same orbit this snapshot
            // flattens, so the flat view and the re-feedable orbit describe
            // one joint rather than two.
            joint: orbit.covariance.clone(),
            stm: None,
            stt: None,
            resolved_kind: CovarianceKind::Linear,
            // An OD fit's covariance is linear, never a mixture.
            mixture_tally: None,
            // A fit runs no `Auto` ladder.
            auto_basis: None,
            // A fit's covariance is never refused row by row.
            covariance_refusal: None,
        }
    }
}

/// Result of evaluating a candidate orbit against observations (no fit).
#[derive(Debug, Clone, PartialEq)]
pub struct EvaluateResult {
    /// Per-observation residuals.
    pub residuals: Vec<ObservationResidual>,
    /// Summary statistics.
    pub summary: ResidualSummary,
    /// What the evaluation warns about: the entry conversion of the orbit and
    /// the check of its thrust record.
    pub warnings: Vec<ODWarning>,
    /// How many fitted optical rows were not debiased, by reason.
    pub not_debiased: Vec<NotDebiasedCount>,
}

/// The specific differential-correction error behind a
/// [`DetermineFailureKind::OD`] failure.
///
/// One variant per engine `ODError`, names identical to the engine's, so a
/// caller can branch on the exact cause instead of matching the message
/// string. Codes only: variant payloads the engine carries (a count, a
/// threshold, an observatory code) are not reproduced here; read
/// [`DetermineFailure::message`] for them. A code newer than this build
/// decodes to [`Unknown`](Self::Unknown) keeping the raw value, never a
/// valid-looking variant (the wrapper and `libempyrean` are separately
/// versioned).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ODError {
    /// Initial orbit is not in Cartesian representation.
    NotCartesian,
    /// Initial orbit carries no covariance, required for Jet propagation.
    NoCovarianceOnOrbit,
    /// The requested uncertainty method has no honest implementation on
    /// this entry point; refused, not silently downgraded.
    UnsupportedUncertaintyMethod,
    /// The orbit collection did not contain exactly one orbit.
    NotSingleOrbit,
    /// Ephemeris generation failed during the fit.
    EphemerisGeneration,
    /// No observations carried valid Jacobians / STMs to fit against.
    NoValidObservations,
    /// A batch orbit's map key matched no observation group.
    NoObservationsForOrbit,
    /// The solve did not reach a deliverable iterate.
    NotConverged,
    /// Every rung of a retry ladder failed.
    RetryLadderExhausted,
    /// Consecutive non-finite trial costs with no underlying domain error.
    NonFiniteTrialCosts,
    /// A full evaluation at the initial point was non-finite or negative.
    NonFiniteEvaluation,
    /// Nearest-perihelion output epoch requested for a non-heliocentric fit.
    PerihelionEpochRequiresHeliocentric,
    /// Nearest-perihelion resolution produced a non-finite time (near-parabolic).
    PerihelionEpochNonFinite,
    /// The solver reported a contract violation (a bug in the problem mapping).
    SolverContractViolation,
    /// A user-settable solver knob holds an invalid value.
    InvalidSolverConfig,
    /// A solver knob was set that names a code path this engine no longer has.
    RetiredSolverKnob,
    /// The Bayesian prior could not be built from the orbit's covariance.
    PriorConstruction,
    /// A thrust Δv solve was requested but the orbit declares no burn arcs.
    ThrustParamsMissing,
    /// A thrust request reaches past the orbit's declared correction covariances.
    ThrustPriorMismatch,
    /// An axis is considered but the fit runs without an orbit prior.
    ConsiderPriorUnavailable,
    /// A solved thrust segment's burn window lies off the propagation path.
    ManeuverNotBracketed,
    /// A DT (thermal-lag) solve was requested but the orbit carries no DT value.
    NonGravDTMissing,
    /// A DT solve was requested but its variance is absent.
    DTPriorMissing,
    /// A solved covariance carried a width the representation transform does
    /// not support (a version skew).
    UnsupportedSolvedWidth,
    /// An AMRAT solve was requested but the orbit carries no SRP force.
    SRPParamsMissing,
    /// An AMRAT solve was requested but its variance is absent.
    AMRATPriorMissing,
    /// A converged AMRAT solve delivered a non-physical area-to-mass ratio.
    AMRATNotPhysical,
    /// Multi-opposition arc truncation was needed but disabled.
    ArcTruncationDisabled,
    /// An observation's reported σ is non-finite or non-positive.
    InvalidObservationUncertainty,
    /// Observation conversion failed (time parsing, malformed record).
    ObservationConversion,
    /// Observer construction failed (unknown obs code, epoch out of range).
    ObserverConstruction,
    /// The loaded Earth-orientation (BPC) coverage does not span the observations.
    EarthOrientationCoverageIncomplete,
    /// IOD returned a physically pathological orbit.
    PathologicalIOD,
    /// Propagation asked for a body position outside the loaded SPK coverage.
    PropagationOutOfCoverage,
    /// The requested output representation is unsupported for a fitted orbit.
    UnsupportedOutputRepresentation,
    /// Transforming the fit into the requested representation failed (degenerate).
    DegenerateRepresentation,
    /// The explicitly requested post-OD photometric fit failed.
    PhotometricFit,
    /// A non-Gaussian noise model was configured with outlier rejection left
    /// at the engine default, refused rather than a trimmed-t fit by accident.
    NoiseModelRejectionUnset,
    /// A fit was configured with the night-scale law, refused by name in v1.
    NightScaleNotYetValidated,
    /// A non-Gaussian noise model was combined with a fit feature its v1 IRLS
    /// engine does not yet wire.
    NoiseModelCompositionUnsupported,
    /// The Student-t observed information is not positive definite, so it has
    /// no honest covariance.
    ObservedInformationNotPositiveDefinite,
    /// The IRLS outer loop reached its cap without the weights and step settling.
    NoiseModelIrlsNotConverged,
    /// An observation named an observatory code in no loaded registry and
    /// matching no station table, refused by name, never silently skipped
    /// or placed at a fallback site. The offending code and its observation
    /// index are in [`DetermineFailure::message`].
    UnknownObservatoryCode,
    /// A weighting configuration was refused at construction: a σ or scale
    /// is non-finite, zero or negative. The offending layer, field and
    /// value are in [`DetermineFailure::message`].
    InvalidWeightingConfig,
    /// An observation's assembled 2×2 weight matrix was non-finite, a
    /// weighting defect refused before the solve's factorization.
    NonFiniteWeightMatrix,
    /// An observation's assembled 2×2 weight matrix was finite but not
    /// positive-definite, so it has no Cholesky factor.
    WeightMatrixNotPositiveDefinite,
    /// A solved parameter axis the observations carry no information on:
    /// a converged fit that would otherwise return the prior as a
    /// posterior, or a non-finite solved estimate. Refused by name. The
    /// axis (`Marsden A2`, `DT`, `AMRAT`, …) and both σ are in
    /// [`DetermineFailure::message`].
    SolvedAxisUnconstrained,
    /// A caller orbit is stated in a frame the entry conversion cannot rotate to ICRF, so it is refused before any fit work.
    SeedFrameNotRotatableToICRF,
    /// A caller orbit is stated about an origin that cannot be resolved against the solar-system barycentre at its epoch, so it is refused before any fit work.
    SeedOriginNotResolvableToSSB,
    /// A caller orbit stated in elements cannot be converted to Cartesian, so it is refused before any fit work.
    SeedRepresentationNotConvertible,
    /// A caller orbit's covariance cannot be re-expressed in Cartesian ICRF about the barycentre, so it is refused before any fit work.
    SeedJointNotTransportable,
    /// The loaded data hold no gravitational parameter for a body an element conversion needs one for.
    MissingGravitationalParameter,
    /// An origin a fitted state must be stated about cannot be resolved against the barycentre at that state's epoch.
    OriginNotResolvable,
    /// The engine refused the geodesic-acceleration curvature flight for a configuration-class reason.
    CurvatureFlightRefused,
    /// The matrix the solve inverts is not determined by the data and the prior (it is rank deficient); no state correction can be solved. Replaces the retired singular-normal-matrix code 6.
    RankDeficientNormalMatrix,
    /// The fit has no positive residual degrees of freedom, so it has no honest reduced chi-square to scale its influence diagnostics against.
    NonPositiveDegreesOfFreedom,
    /// A rejection removal would leave too few rows to carry the fit, so it is refused rather than made.
    RejectionFloorReached,
    /// A rejection run's selection was still changing after the engine's pass cap.
    RejectionDidNotSettle,
    /// The requested non-gravitational model is not a usable law.
    InvalidNonGravModel,
    /// An explicit non-gravitational model was given with a solve-for set that solves no non-gravitational coefficient.
    NonGravModelWithoutNonGravFit,
    /// An explicit non-gravitational model differs from the law the starting orbit declares while the solve holds a declared coefficient fixed.
    NonGravModelWithUnsolvedCoefficient,
    /// A starting orbit declares a covariance on a non-gravitational block that the solve neither solves nor considers.
    DeclaredCovarianceNeedsConsider,
    /// A thrust segment is solved or considered but the orbit carries no prior for it.
    ThrustSegmentPriorMissing,
    /// A Marsden coefficient is solved or considered but the orbit's uncertainty carries no prior for it.
    MarsdenPriorMissing,
    /// The rows inside the seed window that the seed did not use could not be fitted together with the rows it used.
    SeedWindowRowsNotAbsorbed,
    /// The fit could not be carried to the requested output epoch: the transfer or the confirmation solve there failed.
    OutputEpochConfirmation,
    /// The output-epoch confirmation converged to a posterior that disagrees with the fit it confirms.
    ConfirmationPosteriorDisagrees,
    /// The fit converged but the evaluation of the supplied rows against the delivered orbit failed.
    PostFitEvaluation,
    /// An optical row states an observer position in a system whose origin the engine cannot resolve.
    ObserverPositionWithoutCentre,
    /// The default configuration asked for the catalog debiasing and its table is not on disk or does not parse.
    DebiasingTableMissing,
    /// The trajectory of the evaluated state passes through a body before an observation the fit needs.
    TrajectoryImpactsBody,
    /// The orbit's declared covariance carries a solved-parameter axis that has no force record to attach to.
    ParameterAxisWithoutForceRecord,
    /// A thrust arc names a central body the force model cannot resolve as its steering centre.
    ThrustCentralBodyUnresolved,
    /// A thrust segment carries a correction covariance at an index the canonical axis table holds no columns for.
    ThrustSegmentOutsideAxisTable,
    /// The engine transferred the fit's state to the output epoch but withheld its covariance, for a named reason.
    TransferredCovarianceWithheld,
    /// The influence pass refused a self-consistency law the published diagnostics must satisfy, so the fit is not delivered.
    Influence,
    /// The nuisance (Schur) layer refused: a prior it cannot use, or a component of the nuisance information it cannot invert.
    Nuisance,
    /// A fitted row lacks the sky-motion rates its station-timing nuisance block needs.
    TimingRatesMissing,
    /// The outer fixed point over the timing terms of the observation weight did not settle.
    TimingInflationNotConverged,
    /// A ground row lies outside the Earth-orientation sigma table, so its UT1 and pole sigma cannot be read.
    EOPSigmaNotCovered,
    /// A ground row needs the Earth-orientation sigma table and no such table is loaded.
    EOPSigmaTableMissing,
    /// The engine refused a light-time solve for an observation.
    ObservationLightTime,
    /// A row of the wrong observable kind was handed to an entry that reads one kind only.
    ObservableKindMismatch,
    /// Radar rows were handed to the differential correction with no optical row.
    RadarOnly,
    /// An optical row states no observation type, or one the VFCC2017 weighting does not weight; the typed fields are on the failure's [`OdErrorDetail`].
    ObservationTypeRefused,
    /// A flight the fit reads a map or covariance from has none at the epoch it was flown to: the epoch lies past the flown orbit's own surface impact, before its own egress, or past a split one of whose captured components struck the body; or the engine's refusal is one this build does not name. The typed fields are on the failure's [`OdErrorDetail`].
    FlightRowRefused,
    /// A single orbit's propagation failed inside a batch fit; the named orbit's own propagation cause, distinct from the call-level [`EphemerisGeneration`](Self::EphemerisGeneration).
    OrbitPropagationFailed,
    /// A single orbit's optical-ephemeris generation failed inside a batch fit; the named orbit's own cause, distinct from the call-level [`EphemerisGeneration`](Self::EphemerisGeneration).
    OrbitEphemerisFailed,
    /// The posterior uncertainty joint the fit publishes was refused or failed to pack (an orphan time-delay column, a Marsden cross without its block, or an over-wide layout). A defect in the joint the engine publishes, distinct from [`PriorConstruction`](Self::PriorConstruction), an input covariance.
    PosteriorJointConstruction,
    /// A parallel worker-budget request was refused (an over-machine budget, a pool-build failure or a poisoned registry). Never clamped: an over-wide `num_threads` is a refusal, not a silently reduced one.
    ThreadBudget,
    /// The fitted trajectory was served by a substituted SPK for an overlapped perturber, which carries no state sensitivity, so the solve has no differentiable observable. Exclude the perturber and integrate it instead.
    SPKSubstitutedBody,
    /// A fit asked for a date outside its data was solved, but the engine's flight of the posterior to the date failed; the fit stood. The typed cause is on the failure's [`OdErrorDetail`].
    OutputEpochTransport,
    /// An orbit handed to a fit or a refine as its prior carries an uncertainty that is not a first-order row (Monte Carlo, sigma-point, second-order or mixture). Refit from the previous fit's posterior. The typed fields are on the failure's [`OdErrorDetail`].
    SampledCovarianceAsPrior,
    /// A rejection pass would refit a row selection an earlier pass of the same schedule already fitted, in the same radar-test state; the schedule would cycle. The rows are named in the message by observation id.
    RejectionCycled,
    /// A fit asked to read its priors from the seed's parameters (`seed_prior` = parameters) was given no seed orbit.
    SeedPriorWithoutSeed,
    /// A fit asked to read its priors from the seed's parameters declares no variance on any solved or considered non-state axis of its seed, so there is nothing to read.
    SeedPriorDeclaresNoParameter,
    /// `seed_prior` = parameters was given to a refine or a differential correction, which already read their prior from the orbit they are handed.
    SeedPriorOnRefine,
    /// A code this build does not model, the raw wire value, kept verbatim.
    /// Its appearance means the loaded library is newer than the wrapper.
    Unknown(i32),
}

impl ODError {
    pub(super) fn from_code(code: i32) -> Self {
        match code as u32 {
            empyrean_sys::EMPYREAN_OD_ERROR_NOT_CARTESIAN => ODError::NotCartesian,
            empyrean_sys::EMPYREAN_OD_ERROR_NO_COVARIANCE_ON_ORBIT => ODError::NoCovarianceOnOrbit,
            empyrean_sys::EMPYREAN_OD_ERROR_UNSUPPORTED_UNCERTAINTY_METHOD => {
                ODError::UnsupportedUncertaintyMethod
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NOT_SINGLE_ORBIT => ODError::NotSingleOrbit,
            empyrean_sys::EMPYREAN_OD_ERROR_EPHEMERIS_GENERATION => ODError::EphemerisGeneration,
            empyrean_sys::EMPYREAN_OD_ERROR_NO_VALID_OBSERVATIONS => ODError::NoValidObservations,
            empyrean_sys::EMPYREAN_OD_ERROR_NO_OBSERVATIONS_FOR_ORBIT => {
                ODError::NoObservationsForOrbit
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NOT_CONVERGED => ODError::NotConverged,
            empyrean_sys::EMPYREAN_OD_ERROR_RETRY_LADDER_EXHAUSTED => ODError::RetryLadderExhausted,
            empyrean_sys::EMPYREAN_OD_ERROR_NON_FINITE_TRIAL_COSTS => ODError::NonFiniteTrialCosts,
            empyrean_sys::EMPYREAN_OD_ERROR_NON_FINITE_EVALUATION => ODError::NonFiniteEvaluation,
            empyrean_sys::EMPYREAN_OD_ERROR_PERIHELION_EPOCH_REQUIRES_HELIOCENTRIC => {
                ODError::PerihelionEpochRequiresHeliocentric
            }
            empyrean_sys::EMPYREAN_OD_ERROR_PERIHELION_EPOCH_NON_FINITE => {
                ODError::PerihelionEpochNonFinite
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SOLVER_CONTRACT_VIOLATION => {
                ODError::SolverContractViolation
            }
            empyrean_sys::EMPYREAN_OD_ERROR_INVALID_SOLVER_CONFIG => ODError::InvalidSolverConfig,
            empyrean_sys::EMPYREAN_OD_ERROR_RETIRED_SOLVER_KNOB => ODError::RetiredSolverKnob,
            empyrean_sys::EMPYREAN_OD_ERROR_PRIOR_CONSTRUCTION => ODError::PriorConstruction,
            empyrean_sys::EMPYREAN_OD_ERROR_THRUST_PARAMS_MISSING => ODError::ThrustParamsMissing,
            empyrean_sys::EMPYREAN_OD_ERROR_THRUST_PRIOR_MISMATCH => ODError::ThrustPriorMismatch,
            empyrean_sys::EMPYREAN_OD_ERROR_CONSIDER_PRIOR_UNAVAILABLE => {
                ODError::ConsiderPriorUnavailable
            }
            empyrean_sys::EMPYREAN_OD_ERROR_MANEUVER_NOT_BRACKETED => ODError::ManeuverNotBracketed,
            empyrean_sys::EMPYREAN_OD_ERROR_NON_GRAV_DT_MISSING => ODError::NonGravDTMissing,
            empyrean_sys::EMPYREAN_OD_ERROR_DT_PRIOR_MISSING => ODError::DTPriorMissing,
            empyrean_sys::EMPYREAN_OD_ERROR_UNSUPPORTED_SOLVED_WIDTH => {
                ODError::UnsupportedSolvedWidth
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SRP_PARAMS_MISSING => ODError::SRPParamsMissing,
            empyrean_sys::EMPYREAN_OD_ERROR_AMRAT_PRIOR_MISSING => ODError::AMRATPriorMissing,
            empyrean_sys::EMPYREAN_OD_ERROR_AMRAT_NOT_PHYSICAL => ODError::AMRATNotPhysical,
            empyrean_sys::EMPYREAN_OD_ERROR_ARC_TRUNCATION_DISABLED => {
                ODError::ArcTruncationDisabled
            }
            empyrean_sys::EMPYREAN_OD_ERROR_INVALID_OBSERVATION_UNCERTAINTY => {
                ODError::InvalidObservationUncertainty
            }
            empyrean_sys::EMPYREAN_OD_ERROR_OBSERVATION_CONVERSION => {
                ODError::ObservationConversion
            }
            empyrean_sys::EMPYREAN_OD_ERROR_OBSERVER_CONSTRUCTION => ODError::ObserverConstruction,
            empyrean_sys::EMPYREAN_OD_ERROR_EARTH_ORIENTATION_COVERAGE_INCOMPLETE => {
                ODError::EarthOrientationCoverageIncomplete
            }
            empyrean_sys::EMPYREAN_OD_ERROR_PATHOLOGICAL_IOD => ODError::PathologicalIOD,
            empyrean_sys::EMPYREAN_OD_ERROR_PROPAGATION_OUT_OF_COVERAGE => {
                ODError::PropagationOutOfCoverage
            }
            empyrean_sys::EMPYREAN_OD_ERROR_UNSUPPORTED_OUTPUT_REPRESENTATION => {
                ODError::UnsupportedOutputRepresentation
            }
            empyrean_sys::EMPYREAN_OD_ERROR_DEGENERATE_REPRESENTATION => {
                ODError::DegenerateRepresentation
            }
            empyrean_sys::EMPYREAN_OD_ERROR_PHOTOMETRIC_FIT => ODError::PhotometricFit,
            empyrean_sys::EMPYREAN_OD_ERROR_NOISE_MODEL_REJECTION_UNSET => {
                ODError::NoiseModelRejectionUnset
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NIGHT_SCALE_NOT_YET_VALIDATED => {
                ODError::NightScaleNotYetValidated
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NOISE_MODEL_COMPOSITION_UNSUPPORTED => {
                ODError::NoiseModelCompositionUnsupported
            }
            empyrean_sys::EMPYREAN_OD_ERROR_OBSERVED_INFORMATION_NOT_POSITIVE_DEFINITE => {
                ODError::ObservedInformationNotPositiveDefinite
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NOISE_MODEL_IRLS_NOT_CONVERGED => {
                ODError::NoiseModelIrlsNotConverged
            }
            empyrean_sys::EMPYREAN_OD_ERROR_UNKNOWN_OBSERVATORY_CODE => {
                ODError::UnknownObservatoryCode
            }
            empyrean_sys::EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG => {
                ODError::InvalidWeightingConfig
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX => {
                ODError::NonFiniteWeightMatrix
            }
            empyrean_sys::EMPYREAN_OD_ERROR_WEIGHT_MATRIX_NOT_POSITIVE_DEFINITE => {
                ODError::WeightMatrixNotPositiveDefinite
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED => {
                ODError::SolvedAxisUnconstrained
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_FRAME_NOT_ROTATABLE_TO_ICRF => {
                ODError::SeedFrameNotRotatableToICRF
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_ORIGIN_NOT_RESOLVABLE_TO_SSB => {
                ODError::SeedOriginNotResolvableToSSB
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_REPRESENTATION_NOT_CONVERTIBLE => {
                ODError::SeedRepresentationNotConvertible
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_JOINT_NOT_TRANSPORTABLE => {
                ODError::SeedJointNotTransportable
            }
            empyrean_sys::EMPYREAN_OD_ERROR_MISSING_GRAVITATIONAL_PARAMETER => {
                ODError::MissingGravitationalParameter
            }
            empyrean_sys::EMPYREAN_OD_ERROR_ORIGIN_NOT_RESOLVABLE => ODError::OriginNotResolvable,
            empyrean_sys::EMPYREAN_OD_ERROR_CURVATURE_FLIGHT_REFUSED => {
                ODError::CurvatureFlightRefused
            }
            empyrean_sys::EMPYREAN_OD_ERROR_RANK_DEFICIENT_NORMAL_MATRIX => {
                ODError::RankDeficientNormalMatrix
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NON_POSITIVE_DEGREES_OF_FREEDOM => {
                ODError::NonPositiveDegreesOfFreedom
            }
            empyrean_sys::EMPYREAN_OD_ERROR_REJECTION_FLOOR_REACHED => {
                ODError::RejectionFloorReached
            }
            empyrean_sys::EMPYREAN_OD_ERROR_REJECTION_DID_NOT_SETTLE => {
                ODError::RejectionDidNotSettle
            }
            empyrean_sys::EMPYREAN_OD_ERROR_INVALID_NON_GRAV_MODEL => ODError::InvalidNonGravModel,
            empyrean_sys::EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITHOUT_NON_GRAV_FIT => {
                ODError::NonGravModelWithoutNonGravFit
            }
            empyrean_sys::EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITH_UNSOLVED_COEFFICIENT => {
                ODError::NonGravModelWithUnsolvedCoefficient
            }
            empyrean_sys::EMPYREAN_OD_ERROR_DECLARED_COVARIANCE_NEEDS_CONSIDER => {
                ODError::DeclaredCovarianceNeedsConsider
            }
            empyrean_sys::EMPYREAN_OD_ERROR_THRUST_SEGMENT_PRIOR_MISSING => {
                ODError::ThrustSegmentPriorMissing
            }
            empyrean_sys::EMPYREAN_OD_ERROR_MARSDEN_PRIOR_MISSING => ODError::MarsdenPriorMissing,
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_WINDOW_ROWS_NOT_ABSORBED => {
                ODError::SeedWindowRowsNotAbsorbed
            }
            empyrean_sys::EMPYREAN_OD_ERROR_OUTPUT_EPOCH_CONFIRMATION => {
                ODError::OutputEpochConfirmation
            }
            empyrean_sys::EMPYREAN_OD_ERROR_CONFIRMATION_POSTERIOR_DISAGREES => {
                ODError::ConfirmationPosteriorDisagrees
            }
            empyrean_sys::EMPYREAN_OD_ERROR_POST_FIT_EVALUATION => ODError::PostFitEvaluation,
            empyrean_sys::EMPYREAN_OD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE => {
                ODError::ObserverPositionWithoutCentre
            }
            empyrean_sys::EMPYREAN_OD_ERROR_DEBIASING_TABLE_MISSING => {
                ODError::DebiasingTableMissing
            }
            empyrean_sys::EMPYREAN_OD_ERROR_TRAJECTORY_IMPACTS_BODY => {
                ODError::TrajectoryImpactsBody
            }
            empyrean_sys::EMPYREAN_OD_ERROR_PARAMETER_AXIS_WITHOUT_FORCE_RECORD => {
                ODError::ParameterAxisWithoutForceRecord
            }
            empyrean_sys::EMPYREAN_OD_ERROR_THRUST_CENTRAL_BODY_UNRESOLVED => {
                ODError::ThrustCentralBodyUnresolved
            }
            empyrean_sys::EMPYREAN_OD_ERROR_THRUST_SEGMENT_OUTSIDE_AXIS_TABLE => {
                ODError::ThrustSegmentOutsideAxisTable
            }
            empyrean_sys::EMPYREAN_OD_ERROR_TRANSFERRED_COVARIANCE_WITHHELD => {
                ODError::TransferredCovarianceWithheld
            }
            empyrean_sys::EMPYREAN_OD_ERROR_INFLUENCE => ODError::Influence,
            empyrean_sys::EMPYREAN_OD_ERROR_NUISANCE => ODError::Nuisance,
            empyrean_sys::EMPYREAN_OD_ERROR_TIMING_RATES_MISSING => ODError::TimingRatesMissing,
            empyrean_sys::EMPYREAN_OD_ERROR_TIMING_INFLATION_NOT_CONVERGED => {
                ODError::TimingInflationNotConverged
            }
            empyrean_sys::EMPYREAN_OD_ERROR_EOP_SIGMA_NOT_COVERED => ODError::EOPSigmaNotCovered,
            empyrean_sys::EMPYREAN_OD_ERROR_EOP_SIGMA_TABLE_MISSING => {
                ODError::EOPSigmaTableMissing
            }
            empyrean_sys::EMPYREAN_OD_ERROR_OBSERVATION_LIGHT_TIME => ODError::ObservationLightTime,
            empyrean_sys::EMPYREAN_OD_ERROR_OBSERVABLE_KIND_MISMATCH => {
                ODError::ObservableKindMismatch
            }
            empyrean_sys::EMPYREAN_OD_ERROR_RADAR_ONLY => ODError::RadarOnly,
            empyrean_sys::EMPYREAN_OD_ERROR_OBSERVATION_TYPE_REFUSED => {
                ODError::ObservationTypeRefused
            }
            empyrean_sys::EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED => ODError::FlightRowRefused,
            empyrean_sys::EMPYREAN_OD_ERROR_ORBIT_PROPAGATION_FAILED => {
                ODError::OrbitPropagationFailed
            }
            empyrean_sys::EMPYREAN_OD_ERROR_ORBIT_EPHEMERIS_FAILED => ODError::OrbitEphemerisFailed,
            empyrean_sys::EMPYREAN_OD_ERROR_POSTERIOR_JOINT_CONSTRUCTION => {
                ODError::PosteriorJointConstruction
            }
            empyrean_sys::EMPYREAN_OD_ERROR_THREAD_BUDGET => ODError::ThreadBudget,
            empyrean_sys::EMPYREAN_OD_ERROR_SPK_SUBSTITUTED_BODY => ODError::SPKSubstitutedBody,
            empyrean_sys::EMPYREAN_OD_ERROR_OUTPUT_EPOCH_TRANSPORT => ODError::OutputEpochTransport,
            empyrean_sys::EMPYREAN_OD_ERROR_SAMPLED_COVARIANCE_AS_PRIOR => {
                ODError::SampledCovarianceAsPrior
            }
            empyrean_sys::EMPYREAN_OD_ERROR_REJECTION_CYCLED => ODError::RejectionCycled,
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_PRIOR_WITHOUT_SEED => {
                ODError::SeedPriorWithoutSeed
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_PRIOR_DECLARES_NO_PARAMETER => {
                ODError::SeedPriorDeclaresNoParameter
            }
            empyrean_sys::EMPYREAN_OD_ERROR_SEED_PRIOR_ON_REFINE => ODError::SeedPriorOnRefine,
            // Every unrecognised code (including NONE) → Unknown(raw),
            // never a valid-looking variant.
            _ => ODError::Unknown(code),
        }
    }
}

/// Why one object's fit failed inside a batch
/// [`Context::determine`](crate::Context::determine).
///
/// Mirrors the engine's `DetermineError` discriminants, so a caller can
/// branch on the cause instead of matching on message text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetermineFailureKind {
    /// Observation conversion failed (UTC → TDB, malformed record, …).
    ObservationConversion,
    /// Observer position could not be constructed, unknown observatory
    /// code, epoch outside the loaded kernels, unsupported spacecraft.
    ObserverConstruction,
    /// A roving-observer record used an unsupported coordinate system.
    UnsupportedCoordinateSystem,
    /// The loaded Earth-orientation (BPC) coverage does not span the
    /// observations. An engine-configuration failure, not a property of
    /// the data.
    EarthOrientationCoverage,
    /// Initial orbit determination produced no usable seed.
    IOD,
    /// The N-body differential correction failed.
    OD,
    /// Two observations of this object carried the same observation ID.
    DuplicateObsIds,
    /// Radar observations were supplied with no optical astrometry, which
    /// leaves the two plane-of-sky angular degrees of freedom
    /// unconstrained.
    RadarOnly,
    /// An explicit non-gravitational solve could not recover A1/A2/A3.
    /// Reported rather than silently degrading to a state-only fit.
    NonGravNotRecovered,
    /// An observation named an observatory code in no loaded registry and
    /// matching no station table. Split from
    /// [`ObserverConstruction`](Self::ObserverConstruction), the one
    /// observer failure a caller fixes by registering the code. A hard
    /// refusal, never a deselect; the code and its observation index are in
    /// [`DetermineFailure::message`].
    UnknownObservatoryCode,
    /// The fit's thread-budget request could not be honoured (an invalid or
    /// unavailable worker-thread count). A resource-configuration error, not
    /// a dynamical or data failure; the message names the count and the
    /// width of the worker pool.
    ThreadBudget,
    /// An input row carries no object identifier (`permID`, `provID` and
    /// `trkSub` all absent). The engine refuses this for the whole batch, so
    /// it reaches a caller as a call-level failure naming the rows; the
    /// variant exists so a per-object occurrence is named, never reported as
    /// a code this build does not know.
    MissingObjectIdentifier,
    /// The influence pass refused a self-consistency law the published
    /// per-observation diagnostics must satisfy, so the fit is not
    /// delivered. The message names the law.
    Influence,
    /// A failure code this build of the wrapper does not know. Carries
    /// the raw code so a newer engine's cause is never flattened away.
    Unknown(i32),
}

impl DetermineFailureKind {
    pub(super) fn from_code(code: i32) -> Self {
        match code {
            empyrean_sys::EMPYREAN_OD_FAILURE_OBSERVATION_CONVERSION => Self::ObservationConversion,
            empyrean_sys::EMPYREAN_OD_FAILURE_OBSERVER_CONSTRUCTION => Self::ObserverConstruction,
            empyrean_sys::EMPYREAN_OD_FAILURE_UNSUPPORTED_COORDINATE_SYSTEM => {
                Self::UnsupportedCoordinateSystem
            }
            empyrean_sys::EMPYREAN_OD_FAILURE_EARTH_ORIENTATION_COVERAGE => {
                Self::EarthOrientationCoverage
            }
            empyrean_sys::EMPYREAN_OD_FAILURE_IOD => Self::IOD,
            empyrean_sys::EMPYREAN_OD_FAILURE_OD => Self::OD,
            empyrean_sys::EMPYREAN_OD_FAILURE_DUPLICATE_OBS_IDS => Self::DuplicateObsIds,
            empyrean_sys::EMPYREAN_OD_FAILURE_RADAR_ONLY => Self::RadarOnly,
            empyrean_sys::EMPYREAN_OD_FAILURE_NON_GRAV_NOT_RECOVERED => Self::NonGravNotRecovered,
            empyrean_sys::EMPYREAN_OD_FAILURE_UNKNOWN_OBSERVATORY_CODE => {
                Self::UnknownObservatoryCode
            }
            empyrean_sys::EMPYREAN_OD_FAILURE_THREAD_BUDGET => Self::ThreadBudget,
            empyrean_sys::EMPYREAN_OD_FAILURE_MISSING_OBJECT_IDENTIFIER => {
                Self::MissingObjectIdentifier
            }
            empyrean_sys::EMPYREAN_OD_FAILURE_INFLUENCE => Self::Influence,
            other => Self::Unknown(other),
        }
    }
}

/// One object's failure inside a batch determine.
#[derive(Debug, Clone, PartialEq)]
pub struct DetermineFailure {
    /// ADES object identifier whose fit failed.
    pub object_id: String,
    /// The engine's message.
    pub message: String,
    /// Classified cause.
    pub kind: DetermineFailureKind,
    /// The specific differential-correction error, when
    /// [`kind`](Self::kind) is [`DetermineFailureKind::OD`] and the engine
    /// produced a typed [`ODError`]. `None` for every other kind, and for
    /// an OD-bucket failure raised distribution-side (its detail is in
    /// [`message`](Self::message)). A code newer than this build decodes to
    /// [`ODError::Unknown`], never a valid-looking variant.
    pub od_error: Option<ODError>,
    /// The typed initial-orbit cause, when [`kind`](Self::kind) is
    /// [`DetermineFailureKind::IOD`]. `None` for every other kind. A cause
    /// newer than this build is [`IodError::Unrecognised`] with its message,
    /// never a valid-looking variant.
    pub iod_error: Option<IodError>,
    /// The failure's category, as core reports it for every determination
    /// failure. `None` for a failure raised distribution-side (result
    /// marshaling), which carries no engine cause. A failure newer than this
    /// build is [`FailureCategory::Unrecognised`] with its message, never
    /// one of the known categories.
    pub category: Option<FailureCategory>,
    /// The typed fields of the failure, for the failures that carry fields
    /// of their own (a row the VFCC2017 weighting refuses by name). `None`
    /// when the failure has none.
    pub od_detail: Option<OdErrorDetail>,
}

impl std::fmt::Display for DetermineFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.object_id, self.message)
    }
}

impl std::error::Error for DetermineFailure {}

/// The category of a determination failure, the axis core reports for every
/// failure: the stable axes of an engine error, or a failure this build has no
/// category for, carrying its message.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FailureCategory {
    /// The caller's own input was refused (error code `-1`).
    InvalidArgument,
    /// Data the request needs is not loaded or does not cover it (`-2`).
    MissingData,
    /// A state could not be converted between representations (`-3`).
    Transform,
    /// The fit failed, or produced a result the engine refuses to deliver
    /// (`-4`).
    Convergence,
    /// A read or write of bytes failed (`-5`).
    Io,
    /// A failure this build has no category for (error code `-6`): never one
    /// of the axes above, which would tell a caller to retry or to change an
    /// argument on a guess.
    Unrecognised {
        /// The failure's own message.
        message: String,
    },
}

impl FailureCategory {
    /// The C channel's error code of the category.
    pub fn error_code(&self) -> i32 {
        match self {
            FailureCategory::InvalidArgument => -1,
            FailureCategory::MissingData => -2,
            FailureCategory::Transform => -3,
            FailureCategory::Convergence => -4,
            FailureCategory::Io => -5,
            FailureCategory::Unrecognised { .. } => -6,
        }
    }

    /// The stable snake_case name of the category, the same at every channel.
    pub fn name(&self) -> &'static str {
        match self {
            FailureCategory::InvalidArgument => "invalid_argument",
            FailureCategory::MissingData => "missing_data",
            FailureCategory::Transform => "transform",
            FailureCategory::Convergence => "convergence",
            FailureCategory::Io => "io",
            FailureCategory::Unrecognised { .. } => "unrecognised",
        }
    }

    /// The failure's own message when the category is unrecognised.
    pub fn message(&self) -> Option<&str> {
        match self {
            FailureCategory::Unrecognised { message } => Some(message),
            _ => None,
        }
    }

    /// The category the C record carries; `None` when the record names no
    /// engine category (a delivered slot, or a distribution-side failure).
    pub(crate) fn from_ffi(r: &empyrean_sys::EmpyreanOdErrorDetail) -> Option<Self> {
        match r.category {
            0 => None,
            -1 => Some(FailureCategory::InvalidArgument),
            -2 => Some(FailureCategory::MissingData),
            -3 => Some(FailureCategory::Transform),
            -4 => Some(FailureCategory::Convergence),
            -5 => Some(FailureCategory::Io),
            // -6 and any code this build does not know: named, with the
            // engine's message, never a known axis.
            other => Some(FailureCategory::Unrecognised {
                message: if r.message.is_null() {
                    format!("failure category {other}")
                } else {
                    unsafe { CStr::from_ptr(r.message) }
                        .to_string_lossy()
                        .into_owned()
                },
            }),
        }
    }
}

/// The typed fields of a failed determination beyond its message, one
/// variant per failure the engine names with fields of its own.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum OdErrorDetail {
    /// An optical row states no observation type (no ADES `mode`, or a blank
    /// one) under the VFCC2017 weighting.
    NoObservationType {
        /// Index of the row in the caller's rows.
        row: usize,
        /// The row's observation id, when it has one.
        obs_id: Option<String>,
        /// The row's MPC station code.
        obs_code: String,
        /// The `mode` the row states, `None` when it states none.
        mode: Option<String>,
    },
    /// An optical row states a type the paper does not weight.
    TypeNotInPaper {
        /// Index of the row in the caller's rows.
        row: usize,
        /// The row's observation id, when it has one.
        obs_id: Option<String>,
        /// The row's MPC station code.
        obs_code: String,
        /// The `mode` the row states.
        mode: String,
    },
    /// A flight asked for a row past the flown orbit's own surface impact.
    RowPastNominalImpact {
        /// The fit's orbit.
        orbit_id: String,
        /// Which flight, e.g. `output epoch propagation`.
        stage: String,
        /// The epoch the flight was asked for (MJD TDB).
        epoch_mjd_tdb: f64,
        /// The flown orbit's surface impact (MJD TDB).
        impact_epoch_mjd_tdb: f64,
        /// The body struck.
        body_origin: String,
    },
    /// A flight asked for a row before the flown orbit's own backward-leg
    /// surface egress.
    RowBeforeNominalEgress {
        /// The fit's orbit.
        orbit_id: String,
        /// Which flight, e.g. `output epoch propagation`.
        stage: String,
        /// The epoch the flight was asked for (MJD TDB).
        epoch_mjd_tdb: f64,
        /// The flown orbit's surface egress (MJD TDB).
        egress_epoch_mjd_tdb: f64,
        /// The body left.
        body_origin: String,
    },
    /// A flight asked for a row of a Gaussian mixture past a split one of whose
    /// captured components struck the body.
    RowPastStruckComponent {
        /// The fit's orbit.
        orbit_id: String,
        /// Which flight, e.g. `output epoch propagation`.
        stage: String,
        /// The epoch the flight was asked for (MJD TDB).
        epoch_mjd_tdb: f64,
        /// The epoch of the split whose component struck (MJD TDB).
        split_epoch_mjd_tdb: f64,
        /// The body struck.
        body_origin: String,
        /// The struck component's position in the split.
        component: usize,
        /// The struck component's own periapsis altitude above the solid
        /// surface, km (negative: below it).
        periapsis_altitude_km: f64,
    },
    /// The engine refused the flight row for a reason this build does not
    /// name, with its own text.
    FlightRowUnrecognised {
        /// The fit's orbit.
        orbit_id: String,
        /// Which flight, e.g. `output epoch propagation`.
        stage: String,
        /// The epoch the flight was asked for (MJD TDB).
        epoch_mjd_tdb: f64,
        /// The engine's message.
        message: String,
    },
    /// A fit asked for a date outside its data was solved, but the engine's
    /// flight of the posterior to that date failed. The fit stood; nothing was
    /// delivered at the date.
    OutputEpochTransport {
        /// The date asked (MJD TDB).
        target_epoch_mjd_tdb: f64,
        /// The cause's text.
        message: String,
        /// The cause's own typed fields, when the engine names them (a row
        /// past the nominal's impact, say).
        source: Option<Box<OdErrorDetail>>,
    },
    /// An orbit handed to a fit or a refine as its prior carries an uncertainty
    /// that is not a first-order row (Monte Carlo, sigma-point, second-order or
    /// mixture). Refit from the previous fit's posterior.
    SampledCovarianceAsPrior {
        /// The orbit's id.
        orbit_id: String,
        /// The kind of its uncertainty.
        kind: crate::CovarianceKind,
        /// The epoch its row is stated at (MJD TDB).
        epoch_mjd_tdb: f64,
    },
    /// A failure detail this build has no variant for, with its message.
    Unrecognised {
        /// The engine's message.
        message: String,
    },
}

impl OdErrorDetail {
    /// The stable snake_case name of the failure, the same at every channel.
    pub fn variant_name(&self) -> &'static str {
        match self {
            OdErrorDetail::NoObservationType { .. } => "no_observation_type",
            OdErrorDetail::TypeNotInPaper { .. } => "type_not_in_paper",
            OdErrorDetail::RowPastNominalImpact { .. } => "row_past_nominal_impact",
            OdErrorDetail::RowBeforeNominalEgress { .. } => "row_before_nominal_egress",
            OdErrorDetail::RowPastStruckComponent { .. } => "row_past_struck_component",
            OdErrorDetail::FlightRowUnrecognised { .. } => "flight_row_unrecognised",
            OdErrorDetail::OutputEpochTransport { .. } => "output_epoch_transport",
            OdErrorDetail::SampledCovarianceAsPrior { .. } => "sampled_covariance_as_prior",
            OdErrorDetail::Unrecognised { .. } => "unrecognised",
        }
    }

    /// The failure's fields by name and value, for a channel that names fields
    /// (the CLI line, the Python mapping).
    pub fn fields(&self) -> Vec<(&'static str, IodValue)> {
        use IodValue::{Absent, Count, Real, Text};
        let opt = |v: &Option<String>| match v {
            Some(t) => Text(t.clone()),
            None => Absent,
        };
        match self {
            OdErrorDetail::NoObservationType {
                row,
                obs_id,
                obs_code,
                mode,
            } => vec![
                ("row", Count(*row as u64)),
                ("obs_id", opt(obs_id)),
                ("obs_code", Text(obs_code.clone())),
                ("mode", opt(mode)),
            ],
            OdErrorDetail::TypeNotInPaper {
                row,
                obs_id,
                obs_code,
                mode,
            } => vec![
                ("row", Count(*row as u64)),
                ("obs_id", opt(obs_id)),
                ("obs_code", Text(obs_code.clone())),
                ("mode", Text(mode.clone())),
            ],
            OdErrorDetail::RowPastNominalImpact {
                orbit_id,
                stage,
                epoch_mjd_tdb,
                impact_epoch_mjd_tdb,
                body_origin,
            } => vec![
                ("orbit_id", Text(orbit_id.clone())),
                ("stage", Text(stage.clone())),
                ("epoch_mjd_tdb", Real(*epoch_mjd_tdb)),
                ("impact_epoch_mjd_tdb", Real(*impact_epoch_mjd_tdb)),
                ("body_origin", Text(body_origin.clone())),
            ],
            OdErrorDetail::RowBeforeNominalEgress {
                orbit_id,
                stage,
                epoch_mjd_tdb,
                egress_epoch_mjd_tdb,
                body_origin,
            } => vec![
                ("orbit_id", Text(orbit_id.clone())),
                ("stage", Text(stage.clone())),
                ("epoch_mjd_tdb", Real(*epoch_mjd_tdb)),
                ("egress_epoch_mjd_tdb", Real(*egress_epoch_mjd_tdb)),
                ("body_origin", Text(body_origin.clone())),
            ],
            OdErrorDetail::RowPastStruckComponent {
                orbit_id,
                stage,
                epoch_mjd_tdb,
                split_epoch_mjd_tdb,
                body_origin,
                component,
                periapsis_altitude_km,
            } => vec![
                ("orbit_id", Text(orbit_id.clone())),
                ("stage", Text(stage.clone())),
                ("epoch_mjd_tdb", Real(*epoch_mjd_tdb)),
                ("split_epoch_mjd_tdb", Real(*split_epoch_mjd_tdb)),
                ("body_origin", Text(body_origin.clone())),
                ("component", Count(*component as u64)),
                ("periapsis_altitude_km", Real(*periapsis_altitude_km)),
            ],
            OdErrorDetail::FlightRowUnrecognised {
                orbit_id,
                stage,
                epoch_mjd_tdb,
                message,
            } => vec![
                ("orbit_id", Text(orbit_id.clone())),
                ("stage", Text(stage.clone())),
                ("epoch_mjd_tdb", Real(*epoch_mjd_tdb)),
                ("message", Text(message.clone())),
            ],
            OdErrorDetail::OutputEpochTransport {
                target_epoch_mjd_tdb,
                message,
                source,
            } => vec![
                ("target_epoch_mjd_tdb", Real(*target_epoch_mjd_tdb)),
                ("message", Text(message.clone())),
                (
                    "source",
                    match source {
                        Some(d) => Text(d.describe()),
                        None => Absent,
                    },
                ),
            ],
            OdErrorDetail::SampledCovarianceAsPrior {
                orbit_id,
                kind,
                epoch_mjd_tdb,
            } => vec![
                ("orbit_id", Text(orbit_id.clone())),
                ("kind", Text(kind.name().to_string())),
                ("epoch_mjd_tdb", Real(*epoch_mjd_tdb)),
            ],
            OdErrorDetail::Unrecognised { message } => vec![("message", Text(message.clone()))],
        }
    }

    /// One line naming the failure and its fields, as the CLI prints it.
    pub fn describe(&self) -> String {
        let fields: Vec<String> = self
            .fields()
            .into_iter()
            .map(|(k, v)| {
                let v = match v {
                    IodValue::Count(n) => n.to_string(),
                    IodValue::Real(x) => format!("{x}"),
                    IodValue::Text(t) => t,
                    IodValue::Absent => "none".to_string(),
                };
                format!("{k}={v}")
            })
            .collect();
        format!("{} ({})", self.variant_name(), fields.join(", "))
    }

    /// The typed fields the C record carries; `None` when the record names no
    /// failure with fields of its own.
    pub(crate) fn from_ffi(r: &empyrean_sys::EmpyreanOdErrorDetail) -> Option<Self> {
        Self::from_ffi_code(r, r.code)
    }

    fn from_ffi_code(r: &empyrean_sys::EmpyreanOdErrorDetail, code: i32) -> Option<Self> {
        use empyrean_sys as sys;
        let text = |p: *mut std::ffi::c_char| -> Option<String> {
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        };
        match code {
            x if x == sys::EMPYREAN_OD_DETAIL_OUTPUT_EPOCH_TRANSPORT as i32 => {
                Some(OdErrorDetail::OutputEpochTransport {
                    target_epoch_mjd_tdb: r.target_epoch_mjd_tdb,
                    message: text(r.message).unwrap_or_default(),
                    source: Self::from_ffi_code(r, r.source_code).map(Box::new),
                })
            }
            x if x == sys::EMPYREAN_OD_DETAIL_SAMPLED_COVARIANCE_AS_PRIOR as i32 => {
                let kind = u8::try_from(r.kind)
                    .ok()
                    .and_then(|k| crate::CovarianceKind::from_u8(k).ok());
                match kind {
                    Some(kind) => Some(OdErrorDetail::SampledCovarianceAsPrior {
                        orbit_id: text(r.orbit_id).unwrap_or_default(),
                        kind,
                        epoch_mjd_tdb: r.epoch_mjd_tdb,
                    }),
                    None => Some(OdErrorDetail::Unrecognised {
                        message: format!(
                            "a prior that is not a first-order row (covariance kind code {})",
                            r.kind
                        ),
                    }),
                }
            }
            x if x == sys::EMPYREAN_OD_DETAIL_NONE as i32 => None,
            x if x == sys::EMPYREAN_OD_DETAIL_NO_OBSERVATION_TYPE as i32 => {
                Some(OdErrorDetail::NoObservationType {
                    row: r.row as usize,
                    obs_id: text(r.obs_id),
                    obs_code: text(r.obs_code).unwrap_or_default(),
                    mode: text(r.mode),
                })
            }
            x if x == sys::EMPYREAN_OD_DETAIL_TYPE_NOT_IN_PAPER as i32 => {
                Some(OdErrorDetail::TypeNotInPaper {
                    row: r.row as usize,
                    obs_id: text(r.obs_id),
                    obs_code: text(r.obs_code).unwrap_or_default(),
                    mode: text(r.mode).unwrap_or_default(),
                })
            }
            x if x == sys::EMPYREAN_OD_DETAIL_ROW_PAST_NOMINAL_IMPACT as i32 => {
                Some(OdErrorDetail::RowPastNominalImpact {
                    orbit_id: text(r.orbit_id).unwrap_or_default(),
                    stage: text(r.stage).unwrap_or_default(),
                    epoch_mjd_tdb: r.epoch_mjd_tdb,
                    impact_epoch_mjd_tdb: r.event_epoch_mjd_tdb,
                    body_origin: text(r.body_origin).unwrap_or_default(),
                })
            }
            x if x == sys::EMPYREAN_OD_DETAIL_ROW_BEFORE_NOMINAL_EGRESS as i32 => {
                Some(OdErrorDetail::RowBeforeNominalEgress {
                    orbit_id: text(r.orbit_id).unwrap_or_default(),
                    stage: text(r.stage).unwrap_or_default(),
                    epoch_mjd_tdb: r.epoch_mjd_tdb,
                    egress_epoch_mjd_tdb: r.event_epoch_mjd_tdb,
                    body_origin: text(r.body_origin).unwrap_or_default(),
                })
            }
            x if x == sys::EMPYREAN_OD_DETAIL_ROW_PAST_STRUCK_COMPONENT as i32 => {
                Some(OdErrorDetail::RowPastStruckComponent {
                    orbit_id: text(r.orbit_id).unwrap_or_default(),
                    stage: text(r.stage).unwrap_or_default(),
                    epoch_mjd_tdb: r.epoch_mjd_tdb,
                    split_epoch_mjd_tdb: r.event_epoch_mjd_tdb,
                    body_origin: text(r.body_origin).unwrap_or_default(),
                    component: r.component as usize,
                    periapsis_altitude_km: r.periapsis_altitude_km,
                })
            }
            x if x == sys::EMPYREAN_OD_DETAIL_FLIGHT_ROW_UNRECOGNIZED as i32 => {
                Some(OdErrorDetail::FlightRowUnrecognised {
                    orbit_id: text(r.orbit_id).unwrap_or_default(),
                    stage: text(r.stage).unwrap_or_default(),
                    epoch_mjd_tdb: r.epoch_mjd_tdb,
                    message: text(r.message).unwrap_or_default(),
                })
            }
            other => Some(OdErrorDetail::Unrecognised {
                message: text(r.message)
                    .unwrap_or_else(|| format!("failure detail code {other} is not modeled")),
            }),
        }
    }
}

/// The observation family an initial-orbit refusal names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IodObservationFamily {
    /// Optical astrometry.
    Optical,
    /// Radar range and range rate.
    Radar,
    /// A family a newer engine names that this release does not.
    Unrecognised,
}

/// The solver an initial-orbit refusal names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IodSolver {
    /// The two-body refinement of an initial-orbit seed.
    TwoBodyRefinement,
    /// A solver a newer engine names that this release does not.
    Unrecognised,
}

/// Why initial orbit determination failed, one variant per engine cause with
/// the numbers it carries.
///
/// What no channel carries, and why: the vectors inside
/// [`HergetNotConverged`](Self::HergetNotConverged),
/// [`NoCandidateFitsWindow`](Self::NoCandidateFitsWindow) and
/// [`NoCandidateGenerated`](Self::NoCandidateGenerated) arrive as counts, and
/// the refused seed of the two seed-gate causes is not carried; the
/// initial-orbit result and candidate types that hold them cross no channel.
/// A cause newer than this release is [`Unrecognised`](Self::Unrecognised)
/// with the engine's message.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum IodError {
    /// The lines of sight are nearly coplanar.
    DegenerateGeometry,
    /// The Lambert arc between the trial ranges has no solution.
    NoSolution,
    /// The object came out behind the observer.
    NegativeSlantRange,
    /// The f and g refinement did not converge.
    NoConvergence {
        /// Iterations run.
        iterations: u64,
    },
    /// The universal anomaly solve failed.
    ChiSolveFailed {
        /// The solver's message.
        message: String,
    },
    /// Fewer than three observations.
    InsufficientObservations {
        /// Observations held.
        n_obs: u64,
    },
    /// No apparition holds three observations.
    InsufficientNights {
        /// Nights of the best-ranked apparition.
        nights: u64,
        /// Its span, days.
        span_days: f64,
    },
    /// The seed was refused by the gate.
    PoorlyConstrainedOrbit {
        /// Fractional sigma of the semi-major axis.
        fractional_sigma_a: f64,
        /// Its sigma, au.
        sigma_a_au: f64,
        /// \\( |a| \\), au.
        a_au: f64,
        /// The threshold.
        threshold: f64,
        /// The quantity the gate read; `None` when it read none.
        quantity: Option<SeedGateQuantity>,
        /// The read fractional sigma; `None` when it read no finite value.
        fractional_sigma: Option<f64>,
    },
    /// The two-body refinement failed.
    RefinementFailed {
        /// Its message.
        message: String,
    },
    /// The Gauss and Herget configurations name different origins.
    OriginConfigMismatch {
        /// The origin heliocentric determination requires.
        expected: Origin,
        /// The Gauss configuration's origin.
        gauss_origin: Origin,
        /// The Herget configuration's origin.
        herget_origin: Origin,
    },
    /// A reported observation uncertainty is invalid.
    InvalidObservationUncertainty {
        /// The engine's description of it.
        message: String,
    },
    /// A row is of a kind initial-orbit determination does not read.
    ObservableKindMismatch {
        /// The row.
        row: u64,
        /// The family read.
        expected: IodObservationFamily,
        /// The family found.
        found: IodObservationFamily,
    },
    /// An observer position was given without a centre.
    ObserverPositionWithoutCentre {
        /// The row.
        row: u64,
        /// The observation id, when the row has one.
        obs_id: Option<String>,
        /// The coordinate system named.
        sys: String,
    },
    /// The window does not determine the two-body state.
    UndeterminedSeed {
        /// Rank of the normal matrix.
        rank: u64,
        /// Its width.
        width: u64,
        /// Its smallest eigenvalue.
        smallest_eigenvalue: f64,
        /// The eta the cut uses.
        eta: f64,
        /// The cut.
        cut: f64,
    },
    /// No Herget basin converged.
    HergetNotConverged {
        /// Attempts made.
        attempts: u64,
    },
    /// The Herget grid held no range.
    HergetGridHasNoRange,
    /// A normal matrix was singular.
    SingularNormalMatrix {
        /// The solver.
        solver: IodSolver,
        /// The iteration.
        iteration: u64,
    },
    /// No candidate fits the window.
    NoCandidateFitsWindow {
        /// Candidates tried.
        candidates: u64,
        /// The limit.
        limit: f64,
        /// The curvature signal to noise.
        curvature_snr: f64,
    },
    /// No candidate was generated.
    NoCandidateGenerated {
        /// Candidates held.
        candidates: u64,
        /// Generator failures.
        generators: u64,
        /// The curvature signal to noise.
        curvature_snr: f64,
    },
    /// The request was refused.
    RequestRefused {
        /// The refusal.
        error: ODError,
    },
    /// Systematic ranging gave no sample.
    NoRangingSample {
        /// The origin.
        origin: Origin,
        /// The smallest range, au.
        rho_min: f64,
        /// The largest range, au.
        rho_max: f64,
        /// Grid points tried.
        grid_points: u64,
        /// Admissible points.
        admissible: u64,
        /// Converged points.
        converged: u64,
    },
    /// The observations are of a perturber.
    ObservationsOfPerturber {
        /// The body.
        body: Origin,
        /// The reduced chi-square.
        reduced_chi2: f64,
    },
    /// A cause this release has no name for.
    Unrecognised {
        /// The engine's message.
        message: String,
    },
}

/// One field of an [`IodError`], by value, for a channel that names fields
/// (the CLI line, the Python mapping).
#[derive(Debug, Clone, PartialEq)]
pub enum IodValue {
    /// A count or an index.
    Count(u64),
    /// A real number.
    Real(f64),
    /// A text, or the display name of an origin, quantity, family or solver.
    Text(String),
    /// A field the cause holds none of (an observation without an id).
    Absent,
}

impl IodError {
    /// The stable snake_case name of the cause, the same at every channel.
    pub fn variant_name(&self) -> &'static str {
        match self {
            IodError::DegenerateGeometry => "degenerate_geometry",
            IodError::NoSolution => "no_solution",
            IodError::NegativeSlantRange => "negative_slant_range",
            IodError::NoConvergence { .. } => "no_convergence",
            IodError::ChiSolveFailed { .. } => "chi_solve_failed",
            IodError::InsufficientObservations { .. } => "insufficient_observations",
            IodError::InsufficientNights { .. } => "insufficient_nights",
            IodError::PoorlyConstrainedOrbit { .. } => "poorly_constrained_orbit",
            IodError::RefinementFailed { .. } => "refinement_failed",
            IodError::OriginConfigMismatch { .. } => "origin_config_mismatch",
            IodError::InvalidObservationUncertainty { .. } => "invalid_observation_uncertainty",
            IodError::ObservableKindMismatch { .. } => "observable_kind_mismatch",
            IodError::ObserverPositionWithoutCentre { .. } => "observer_position_without_centre",
            IodError::UndeterminedSeed { .. } => "undetermined_seed",
            IodError::HergetNotConverged { .. } => "herget_not_converged",
            IodError::HergetGridHasNoRange => "herget_grid_has_no_range",
            IodError::SingularNormalMatrix { .. } => "singular_normal_matrix",
            IodError::NoCandidateFitsWindow { .. } => "no_candidate_fits_window",
            IodError::NoCandidateGenerated { .. } => "no_candidate_generated",
            IodError::RequestRefused { .. } => "request_refused",
            IodError::NoRangingSample { .. } => "no_ranging_sample",
            IodError::ObservationsOfPerturber { .. } => "observations_of_perturber",
            IodError::Unrecognised { .. } => "unrecognised",
        }
    }

    /// The fields of the cause, in declaration order, by name.
    pub fn fields(&self) -> Vec<(&'static str, IodValue)> {
        use IodValue::{Absent, Count, Real, Text};
        let quantity = |q: &Option<SeedGateQuantity>| match q {
            None => Absent,
            Some(SeedGateQuantity::SemiMajorAxis) => Text("semi_major_axis".into()),
            Some(SeedGateQuantity::PerihelionDistance) => Text("perihelion_distance".into()),
            Some(_) => Text("unrecognised".into()),
        };
        let family = |f: &IodObservationFamily| {
            Text(
                match f {
                    IodObservationFamily::Optical => "optical",
                    IodObservationFamily::Radar => "radar",
                    _ => "unrecognised",
                }
                .into(),
            )
        };
        match self {
            IodError::DegenerateGeometry
            | IodError::NoSolution
            | IodError::NegativeSlantRange
            | IodError::HergetGridHasNoRange => Vec::new(),
            IodError::NoConvergence { iterations } => vec![("iterations", Count(*iterations))],
            IodError::ChiSolveFailed { message }
            | IodError::RefinementFailed { message }
            | IodError::InvalidObservationUncertainty { message }
            | IodError::Unrecognised { message } => vec![("message", Text(message.clone()))],
            IodError::InsufficientObservations { n_obs } => vec![("n_obs", Count(*n_obs))],
            IodError::InsufficientNights { nights, span_days } => {
                vec![("nights", Count(*nights)), ("span_days", Real(*span_days))]
            }
            IodError::PoorlyConstrainedOrbit {
                fractional_sigma_a,
                sigma_a_au,
                a_au,
                threshold,
                quantity: q,
                fractional_sigma,
            } => vec![
                ("fractional_sigma_a", Real(*fractional_sigma_a)),
                ("sigma_a_au", Real(*sigma_a_au)),
                ("a_au", Real(*a_au)),
                ("threshold", Real(*threshold)),
                ("quantity", quantity(q)),
                ("fractional_sigma", fractional_sigma.map_or(Absent, Real)),
            ],
            IodError::OriginConfigMismatch {
                expected,
                gauss_origin,
                herget_origin,
            } => vec![
                ("expected", Text(expected.to_string())),
                ("gauss_origin", Text(gauss_origin.to_string())),
                ("herget_origin", Text(herget_origin.to_string())),
            ],
            IodError::ObservableKindMismatch {
                row,
                expected,
                found,
            } => vec![
                ("row", Count(*row)),
                ("expected", family(expected)),
                ("found", family(found)),
            ],
            IodError::ObserverPositionWithoutCentre { row, obs_id, sys } => vec![
                ("row", Count(*row)),
                ("obs_id", obs_id.clone().map_or(Absent, Text)),
                ("sys", Text(sys.clone())),
            ],
            IodError::UndeterminedSeed {
                rank,
                width,
                smallest_eigenvalue,
                eta,
                cut,
            } => vec![
                ("rank", Count(*rank)),
                ("width", Count(*width)),
                ("smallest_eigenvalue", Real(*smallest_eigenvalue)),
                ("eta", Real(*eta)),
                ("cut", Real(*cut)),
            ],
            IodError::HergetNotConverged { attempts } => vec![("attempts", Count(*attempts))],
            IodError::SingularNormalMatrix { solver, iteration } => vec![
                (
                    "solver",
                    Text(
                        match solver {
                            IodSolver::TwoBodyRefinement => "two_body_refinement",
                            _ => "unrecognised",
                        }
                        .into(),
                    ),
                ),
                ("iteration", Count(*iteration)),
            ],
            IodError::NoCandidateFitsWindow {
                candidates,
                limit,
                curvature_snr,
            } => vec![
                ("candidates", Count(*candidates)),
                ("limit", Real(*limit)),
                ("curvature_snr", Real(*curvature_snr)),
            ],
            IodError::NoCandidateGenerated {
                candidates,
                generators,
                curvature_snr,
            } => vec![
                ("candidates", Count(*candidates)),
                ("generators", Count(*generators)),
                ("curvature_snr", Real(*curvature_snr)),
            ],
            IodError::RequestRefused { error } => {
                vec![("error", Text(format!("{error:?}")))]
            }
            IodError::NoRangingSample {
                origin,
                rho_min,
                rho_max,
                grid_points,
                admissible,
                converged,
            } => vec![
                ("origin", Text(origin.to_string())),
                ("rho_min", Real(*rho_min)),
                ("rho_max", Real(*rho_max)),
                ("grid_points", Count(*grid_points)),
                ("admissible", Count(*admissible)),
                ("converged", Count(*converged)),
            ],
            IodError::ObservationsOfPerturber { body, reduced_chi2 } => vec![
                ("body", Text(body.to_string())),
                ("reduced_chi2", Real(*reduced_chi2)),
            ],
        }
    }

    /// One line naming the cause and its fields, as the CLI prints it.
    pub fn describe(&self) -> String {
        let fields: Vec<String> = self
            .fields()
            .into_iter()
            .map(|(k, v)| {
                let v = match v {
                    IodValue::Count(n) => n.to_string(),
                    IodValue::Real(x) => format!("{x}"),
                    IodValue::Text(t) => t,
                    IodValue::Absent => "none".to_string(),
                };
                format!("{k}={v}")
            })
            .collect();
        if fields.is_empty() {
            self.variant_name().to_string()
        } else {
            format!("{} ({})", self.variant_name(), fields.join(", "))
        }
    }

    /// The typed cause the C record carries; `None` when the record names no
    /// initial-orbit failure.
    pub(crate) fn from_ffi(r: &empyrean_sys::EmpyreanIodError, message: &str) -> Option<Self> {
        use empyrean_sys as sys;
        let text = |p: *mut std::ffi::c_char| -> Option<String> {
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        };
        let unrecognised = |why: String| IodError::Unrecognised {
            message: format!("{why}: {message}"),
        };
        let origin = |naif: i32, what: &str| -> Result<Origin, IodError> {
            Origin::from_naif_id(naif).ok_or_else(|| {
                unrecognised(format!("{what} origin NAIF id {naif} is not supported"))
            })
        };
        let family = |c: i32| match c {
            x if x == sys::EMPYREAN_IOD_FAMILY_OPTICAL as i32 => IodObservationFamily::Optical,
            x if x == sys::EMPYREAN_IOD_FAMILY_RADAR as i32 => IodObservationFamily::Radar,
            _ => IodObservationFamily::Unrecognised,
        };
        let code = r.code;
        let is = |c: u32| code == c as i32;
        if is(sys::EMPYREAN_IOD_ERROR_NONE) {
            return None;
        }
        let built = (|| -> Result<IodError, IodError> {
            Ok(if is(sys::EMPYREAN_IOD_ERROR_DEGENERATE_GEOMETRY) {
                IodError::DegenerateGeometry
            } else if is(sys::EMPYREAN_IOD_ERROR_NO_SOLUTION) {
                IodError::NoSolution
            } else if is(sys::EMPYREAN_IOD_ERROR_NEGATIVE_SLANT_RANGE) {
                IodError::NegativeSlantRange
            } else if is(sys::EMPYREAN_IOD_ERROR_NO_CONVERGENCE) {
                IodError::NoConvergence {
                    iterations: r.count_a,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_CHI_SOLVE_FAILED) {
                IodError::ChiSolveFailed {
                    message: text(r.text).unwrap_or_default(),
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_INSUFFICIENT_OBSERVATIONS) {
                IodError::InsufficientObservations { n_obs: r.count_a }
            } else if is(sys::EMPYREAN_IOD_ERROR_INSUFFICIENT_NIGHTS) {
                IodError::InsufficientNights {
                    nights: r.count_a,
                    span_days: r.real_a,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_POORLY_CONSTRAINED_ORBIT) {
                IodError::PoorlyConstrainedOrbit {
                    fractional_sigma_a: r.real_a,
                    sigma_a_au: r.real_b,
                    a_au: r.real_c,
                    threshold: r.real_d,
                    quantity: match r.quantity {
                        x if x == sys::EMPYREAN_SEED_GATE_QUANTITY_NONE as i32 => None,
                        x if x == sys::EMPYREAN_SEED_GATE_QUANTITY_SEMI_MAJOR_AXIS as i32 => {
                            Some(SeedGateQuantity::SemiMajorAxis)
                        }
                        x if x == sys::EMPYREAN_SEED_GATE_QUANTITY_PERIHELION_DISTANCE as i32 => {
                            Some(SeedGateQuantity::PerihelionDistance)
                        }
                        _ => Some(SeedGateQuantity::Unrecognized),
                    },
                    fractional_sigma: (!r.real_e.is_nan()).then_some(r.real_e),
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_REFINEMENT_FAILED) {
                IodError::RefinementFailed {
                    message: text(r.text).unwrap_or_default(),
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_ORIGIN_CONFIG_MISMATCH) {
                IodError::OriginConfigMismatch {
                    expected: origin(r.origin_a, "expected")?,
                    gauss_origin: origin(r.origin_b, "Gauss")?,
                    herget_origin: origin(r.origin_c, "Herget")?,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_INVALID_OBSERVATION_UNCERTAINTY) {
                IodError::InvalidObservationUncertainty {
                    message: text(r.text).unwrap_or_default(),
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_OBSERVABLE_KIND_MISMATCH) {
                IodError::ObservableKindMismatch {
                    row: r.count_a,
                    expected: family(r.family_expected),
                    found: family(r.family_found),
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE) {
                IodError::ObserverPositionWithoutCentre {
                    row: r.count_a,
                    obs_id: text(r.text_b),
                    sys: text(r.text).unwrap_or_default(),
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_UNDETERMINED_SEED) {
                IodError::UndeterminedSeed {
                    rank: r.count_a,
                    width: r.count_b,
                    smallest_eigenvalue: r.real_a,
                    eta: r.real_b,
                    cut: r.real_c,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_HERGET_NOT_CONVERGED) {
                IodError::HergetNotConverged {
                    attempts: r.count_a,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_HERGET_GRID_HAS_NO_RANGE) {
                IodError::HergetGridHasNoRange
            } else if is(sys::EMPYREAN_IOD_ERROR_SINGULAR_NORMAL_MATRIX) {
                IodError::SingularNormalMatrix {
                    solver: if r.solver == sys::EMPYREAN_IOD_SOLVER_TWO_BODY_REFINEMENT as i32 {
                        IodSolver::TwoBodyRefinement
                    } else {
                        IodSolver::Unrecognised
                    },
                    iteration: r.count_a,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_NO_CANDIDATE_FITS_WINDOW) {
                IodError::NoCandidateFitsWindow {
                    candidates: r.count_a,
                    limit: r.real_a,
                    curvature_snr: r.real_b,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_NO_CANDIDATE_GENERATED) {
                IodError::NoCandidateGenerated {
                    candidates: r.count_a,
                    generators: r.count_b,
                    curvature_snr: r.real_b,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_REQUEST_REFUSED) {
                IodError::RequestRefused {
                    error: ODError::from_code(r.nested_od_error_code),
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_NO_RANGING_SAMPLE) {
                IodError::NoRangingSample {
                    origin: origin(r.origin_a, "ranging")?,
                    rho_min: r.real_a,
                    rho_max: r.real_b,
                    grid_points: r.count_a,
                    admissible: r.count_b,
                    converged: r.count_c,
                }
            } else if is(sys::EMPYREAN_IOD_ERROR_OBSERVATIONS_OF_PERTURBER) {
                IodError::ObservationsOfPerturber {
                    body: origin(r.origin_a, "perturber")?,
                    reduced_chi2: r.real_a,
                }
            } else {
                IodError::Unrecognised {
                    message: text(r.text).unwrap_or_else(|| message.to_string()),
                }
            })
        })();
        Some(built.unwrap_or_else(|e| e))
    }
}

/// The quantity the initial orbit's seed gate read
/// ([`ODWarningKind::SeedGateSoftened`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SeedGateQuantity {
    /// The semi-major axis, \\( \\sigma_a / |a| \\).
    SemiMajorAxis,
    /// The perihelion distance, \\( \\sigma_q / q \\).
    PerihelionDistance,
    /// A quantity a newer engine reads that this release has no name for.
    Unrecognized,
}

/// What a fit warns about, with the numbers it carries.
///
/// One variant per engine warning. A warning from a newer engine than this
/// release knows arrives as [`ODWarningKind::Unrecognized`] with its message.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ODWarningKind {
    /// A declared-unidentifiable slot carried prior cross terms that were
    /// dropped.
    MaskedSlotCrossDropped {
        /// Which orbit.
        orbit_id: String,
        /// The masked solved slot.
        slot: usize,
        /// How many non-zero cross terms were discarded.
        n_terms: usize,
    },
    /// `Auto` uncertainty resolved to the first-order fit.
    AutoUncertaintyResolvedToFirstOrder,
    /// A propagation warning relayed from a stage of the fit.
    EngineWarning {
        /// The fit stage that raised it.
        stage: String,
        /// The propagation warning's variant name.
        kind: String,
        /// The orbit it names, when it names one.
        orbit_id: Option<String>,
        /// The propagation warning's own message.
        detail: String,
    },
    /// The post-fit photometric fit failed; the orbit is delivered without
    /// photometry.
    PhotometricFitFailed {
        /// The failure's variant name.
        reason: String,
        /// The failure's own message.
        detail: String,
    },
    /// The supplied prior was inconsistent with the data and was dropped.
    PriorDroppedAsInconsistent {
        /// Which orbit.
        orbit_id: String,
        /// The opposition step whose fit failed the check.
        group_index: usize,
        /// The check's statistic, as text.
        detail: String,
    },
    /// The cap on rows removed stopped rejection with rows still over their
    /// gate.
    RejectionCapReached {
        /// Rows the run removed.
        removed: usize,
        /// In-fit rows over their gate at the delivered fit.
        still_over_gate: usize,
    },
    /// The Earth-capture check could not classify a fitted state.
    EarthCaptureUndetermined {
        /// Which orbit.
        orbit_id: String,
        /// The epoch of the state the check read (MJD TDB), as text.
        detail: String,
    },
    /// A station's stated-sigma weighting rule skipped rows that state no
    /// sigma.
    StatedSigmaRuleSkipped {
        /// The station's MPC code.
        obs_code: String,
        /// How many of its rows state no sigma.
        n_rows: usize,
    },
    /// The initial orbit's window held more than one indistinguishable
    /// solution.
    MultipleSolutions {
        /// The number of other distinct solutions that remain.
        count: usize,
    },
    /// The initial orbit's seed was refused on its window and the refusal
    /// was softened.
    SeedGateSoftened {
        /// The quantity the gate read; `None` when it read none.
        quantity: Option<SeedGateQuantity>,
        /// That quantity's fractional formal uncertainty; `None` when the
        /// gate read no value.
        fractional_sigma: Option<f64>,
        /// The gate's threshold.
        threshold: f64,
        /// The rows the initial orbit's window read.
        window_rows: usize,
        /// The rows of the arc.
        arc_rows: usize,
    },
    /// A stretch of the arc the fit discarded on at least two nights: its
    /// covariance is wrong inside the arc, not only in extrapolation. The
    /// orbit is delivered in full.
    ArcBlockDiscarded {
        /// Where the stretch begins (MJD TDB).
        from_mjd_tdb: f64,
        /// Where it ends (MJD TDB).
        to_mjd_tdb: f64,
        /// The removed rows inside it.
        rows: usize,
        /// The nights they fall on.
        nights: usize,
        /// Why they were removed: each rejection reason with its row count,
        /// most rows first; `None` for a removed row that carries no
        /// rejection decision.
        reasons: Vec<(Option<RejectionReason>, usize)>,
    },
    /// The captured-object model could not tell whether the orbit is bound
    /// to a planet; no radial candidate was tried and the gravity-only fit
    /// is delivered.
    CaptureCheckFailed {
        /// The failure's variant name.
        kind: String,
        /// The failure's text.
        detail: String,
    },
    /// An `Auto` output epoch could not read the arc from the fitted orbit
    /// (the force model could not be assembled, the flight over the arc
    /// failed, or the arc had no observation epochs) and resolved as the
    /// middle of the arc, as the lower-level paths do. The epoch is still
    /// inside the data.
    OutputEpochAutoResolvedAsMidArc {
        /// The fitted orbit's id.
        orbit_id: String,
        /// Why the rule could not read the arc.
        detail: String,
    },
    /// The covariance trust gate could not run (no observations to span, the
    /// force model could not be assembled, or the flight over the arc
    /// failed): the fit carries no trust verdict, so its covariance is
    /// neither trusted nor flagged. This is not a statement that it is good.
    CovarianceTrustNotJudged {
        /// The fitted orbit's id.
        orbit_id: String,
        /// Why the gate could not run.
        detail: String,
    },
    /// A radar row the fit cannot test: its leverage leaves no redundancy to
    /// read a residual from.
    RadarRowUntestable {
        /// The row's observation id.
        row: String,
        /// Its leverage.
        leverage: f64,
        /// Its minimal detectable bias: s for a delay, Hz for a Doppler
        /// shift; infinite when untestable.
        minimal_detectable_bias: f64,
    },
    /// Radar rows over their gates read as a misfit of the model, not as
    /// blunders: they are kept in the fit and flagged, not removed.
    RadarMisfitNotRemoved {
        /// The rows' observation ids.
        rows: Vec<String>,
        /// The largest in-fit statistic among them at the delivered fit.
        worst_q: f64,
        /// The radar strikes counted when the misfit was read.
        strikes: usize,
        /// The independent tracks the rows span.
        tracks: usize,
    },
    /// Radar rows a single blunder cannot tell apart left the fit together.
    RadarRowsInseparable {
        /// The rows' observation ids, the worst first.
        rows: Vec<String>,
        /// The correlation of each row's studentized residual with the worst
        /// row's, aligned with `rows`.
        rho: Vec<f64>,
        /// The independent tracks the rows span.
        tracks: usize,
    },
    /// Every radar row was removed from the fit.
    EveryRadarRowRemoved {
        /// The rows' observation ids.
        rows: Vec<String>,
    },
    /// The rejection removed radar rows that another selection explains the
    /// data about as well as.
    RadarBlundersAmbiguous {
        /// The removed rows' observation ids.
        removed: Vec<String>,
        /// The rows the data may as well take out instead.
        coupled: Vec<String>,
        /// The independent tracks the removals span.
        tracks: usize,
    },
    /// Radar removals that could be a force the model lacks, beside a radar
    /// family that passes.
    RadarRemovalsCouldBeMissingForce {
        /// The removed rows' observation ids.
        rows: Vec<String>,
        /// The independent tracks the rows are on.
        tracks: usize,
        /// The radar family's chi-square with every radar row in the fit.
        chi2_every_row_in: f64,
        /// The bar that chi-square is held to with every radar row in.
        bar_every_row_in: f64,
        /// Whether a refine raised it: a refine never escalates to a wider
        /// model, and the engine's message says so.
        refine: bool,
    },
    /// A determination's delivered fit was solved with the supplied prior,
    /// and the prior's consistency check could not be formed: the data
    /// constrain no state direction with the solved parameters profiled.
    PriorUsedUntested {
        /// The orbit the warning is about.
        orbit_id: String,
        /// The observation group of the determination.
        group_index: usize,
        /// The axes the prior leaves without a prior, by name.
        axes_without_prior: Vec<String>,
    },
    /// A warning a newer engine raises that this release has no variant for;
    /// the message states it, and [`ODWarning::name`] names it.
    Unrecognized,
}

/// One non-fatal condition a fit reports about itself: its typed kind and
/// the engine's message for it.
#[derive(Debug, Clone, PartialEq)]
pub struct ODWarning {
    /// What the fit warns about.
    pub kind: ODWarningKind,
    /// The engine's message for the whole warning.
    pub message: String,
    /// The engine's own name for the warning variant (the engine's
    /// `od_warning_name`), set for every warning including one this release
    /// has no typed kind for.
    pub name: String,
}

impl std::fmt::Display for ODWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

fn ffi_opt_string(p: *mut std::ffi::c_char) -> Option<String> {
    (!p.is_null()).then(|| {
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned()
    })
}

fn ffi_req_string(p: *mut std::ffi::c_char, what: &str) -> crate::error::Result<String> {
    ffi_opt_string(p).ok_or_else(|| {
        crate::error::Error::invalid_input(format!("C ABI returned no {what} on a warning"))
    })
}

fn ffi_strings(p: *mut *mut std::ffi::c_char, n: usize) -> crate::error::Result<Vec<String>> {
    if p.is_null() || n == 0 {
        return Ok(Vec::new());
    }
    unsafe { std::slice::from_raw_parts(p, n) }
        .iter()
        .map(|s| ffi_req_string(*s, "row id"))
        .collect()
}

fn ffi_req_count(v: u64, what: &str) -> crate::error::Result<usize> {
    if v == empyrean_sys::EMPYREAN_COUNT_NOT_APPLICABLE {
        return Err(crate::error::Error::invalid_input(format!(
            "C ABI returned no {what} on a warning"
        )));
    }
    usize::try_from(v).map_err(|_| {
        crate::error::Error::invalid_input(format!("C ABI returned an out-of-range {what}"))
    })
}

impl ODWarning {
    /// Read one typed warning record from the C ABI.
    pub(crate) fn from_ffi(w: &empyrean_sys::EmpyreanODWarning) -> crate::error::Result<Self> {
        use empyrean_sys as sys;
        let message = ffi_opt_string(w.message).ok_or_else(|| {
            crate::error::Error::invalid_input("C ABI returned a warning without a message")
        })?;
        let name = ffi_req_string(w.name, "warning name")?;
        let kind = match w.code as u32 {
            sys::EMPYREAN_OD_WARNING_MASKED_SLOT_CROSS_DROPPED => {
                ODWarningKind::MaskedSlotCrossDropped {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit id")?,
                    slot: ffi_req_count(w.index, "slot")?,
                    n_terms: ffi_req_count(w.count, "term count")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_AUTO_UNCERTAINTY_RESOLVED_TO_FIRST_ORDER => {
                ODWarningKind::AutoUncertaintyResolvedToFirstOrder
            }
            sys::EMPYREAN_OD_WARNING_ENGINE_WARNING => ODWarningKind::EngineWarning {
                stage: ffi_req_string(w.stage, "stage")?,
                kind: ffi_req_string(w.kind, "kind")?,
                orbit_id: ffi_opt_string(w.orbit_id),
                detail: ffi_req_string(w.detail, "detail")?,
            },
            sys::EMPYREAN_OD_WARNING_PHOTOMETRIC_FIT_FAILED => {
                ODWarningKind::PhotometricFitFailed {
                    reason: ffi_req_string(w.kind, "reason")?,
                    detail: ffi_req_string(w.detail, "detail")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_PRIOR_DROPPED_AS_INCONSISTENT => {
                ODWarningKind::PriorDroppedAsInconsistent {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit id")?,
                    group_index: ffi_req_count(w.index, "group index")?,
                    detail: ffi_req_string(w.detail, "detail")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_REJECTION_CAP_REACHED => ODWarningKind::RejectionCapReached {
                removed: ffi_req_count(w.count, "removed count")?,
                still_over_gate: ffi_req_count(w.other_count, "still-over-gate count")?,
            },
            sys::EMPYREAN_OD_WARNING_EARTH_CAPTURE_UNDETERMINED => {
                ODWarningKind::EarthCaptureUndetermined {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit id")?,
                    detail: ffi_req_string(w.detail, "detail")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_STATED_SIGMA_RULE_SKIPPED => {
                ODWarningKind::StatedSigmaRuleSkipped {
                    obs_code: ffi_req_string(w.obs_code, "observatory code")?,
                    n_rows: ffi_req_count(w.count, "row count")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_MULTIPLE_SOLUTIONS => ODWarningKind::MultipleSolutions {
                count: ffi_req_count(w.count, "solution count")?,
            },
            sys::EMPYREAN_OD_WARNING_SEED_GATE_SOFTENED => {
                let quantity = match w.seed_gate_quantity {
                    q if q == sys::EMPYREAN_SEED_GATE_QUANTITY_NONE as i32 => None,
                    q if q == sys::EMPYREAN_SEED_GATE_QUANTITY_SEMI_MAJOR_AXIS as i32 => {
                        Some(SeedGateQuantity::SemiMajorAxis)
                    }
                    q if q == sys::EMPYREAN_SEED_GATE_QUANTITY_PERIHELION_DISTANCE as i32 => {
                        Some(SeedGateQuantity::PerihelionDistance)
                    }
                    q if q == sys::EMPYREAN_SEED_GATE_QUANTITY_UNRECOGNIZED as i32 => {
                        Some(SeedGateQuantity::Unrecognized)
                    }
                    other => {
                        return Err(crate::error::Error::invalid_input(format!(
                            "C ABI returned unknown seed-gate quantity code: {other}"
                        )));
                    }
                };
                ODWarningKind::SeedGateSoftened {
                    quantity,
                    fractional_sigma: (!w.fractional_sigma.is_nan()).then_some(w.fractional_sigma),
                    threshold: w.threshold,
                    window_rows: ffi_req_count(w.count, "window row count")?,
                    arc_rows: ffi_req_count(w.other_count, "arc row count")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_ARC_BLOCK_DISCARDED => {
                let reasons = if w.reasons.is_null() || w.num_reasons == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(w.reasons, w.num_reasons) }
                        .iter()
                        .map(|r| {
                            let why = if r.rejection == sys::EMPYREAN_DISCARD_REASON_NO_DECISION {
                                None
                            } else {
                                Some(RejectionReason::from_int(r.rejection))
                            };
                            Ok((why, ffi_req_count(r.count, "discard row count")?))
                        })
                        .collect::<crate::error::Result<Vec<_>>>()?
                };
                ODWarningKind::ArcBlockDiscarded {
                    from_mjd_tdb: w.from_mjd_tdb,
                    to_mjd_tdb: w.to_mjd_tdb,
                    rows: ffi_req_count(w.count, "removed row count")?,
                    nights: ffi_req_count(w.other_count, "night count")?,
                    reasons,
                }
            }
            sys::EMPYREAN_OD_WARNING_CAPTURE_CHECK_FAILED => ODWarningKind::CaptureCheckFailed {
                kind: ffi_req_string(w.kind, "failure kind")?,
                detail: ffi_req_string(w.detail, "failure text")?,
            },
            sys::EMPYREAN_OD_WARNING_OUTPUT_EPOCH_AUTO_RESOLVED_AS_MID_ARC => {
                ODWarningKind::OutputEpochAutoResolvedAsMidArc {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit id")?,
                    detail: ffi_req_string(w.detail, "detail")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_COVARIANCE_TRUST_NOT_JUDGED => {
                ODWarningKind::CovarianceTrustNotJudged {
                    orbit_id: ffi_req_string(w.orbit_id, "orbit id")?,
                    detail: ffi_req_string(w.detail, "detail")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_RADAR_ROW_UNTESTABLE => ODWarningKind::RadarRowUntestable {
                row: ffi_req_string(w.detail, "row id")?,
                leverage: w.statistic,
                minimal_detectable_bias: w.bound,
            },
            sys::EMPYREAN_OD_WARNING_RADAR_MISFIT_NOT_REMOVED => {
                ODWarningKind::RadarMisfitNotRemoved {
                    rows: ffi_strings(w.row_ids, w.num_row_ids)?,
                    worst_q: w.statistic,
                    strikes: ffi_req_count(w.other_count, "strike count")?,
                    tracks: ffi_req_count(w.count, "track count")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_RADAR_ROWS_INSEPARABLE => {
                let rows = ffi_strings(w.row_ids, w.num_row_ids)?;
                let rho = if w.values.is_null() || w.num_values == 0 {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(w.values, w.num_values) }.to_vec()
                };
                if rho.len() != rows.len() {
                    return Err(crate::error::Error::invalid_input(
                        "C ABI returned a different number of correlations than inseparable rows",
                    ));
                }
                ODWarningKind::RadarRowsInseparable {
                    rows,
                    rho,
                    tracks: ffi_req_count(w.count, "track count")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_EVERY_RADAR_ROW_REMOVED => {
                ODWarningKind::EveryRadarRowRemoved {
                    rows: ffi_strings(w.row_ids, w.num_row_ids)?,
                }
            }
            sys::EMPYREAN_OD_WARNING_RADAR_BLUNDERS_AMBIGUOUS => {
                ODWarningKind::RadarBlundersAmbiguous {
                    removed: ffi_strings(w.row_ids, w.num_row_ids)?,
                    coupled: ffi_strings(w.other_row_ids, w.num_other_row_ids)?,
                    tracks: ffi_req_count(w.count, "track count")?,
                }
            }
            sys::EMPYREAN_OD_WARNING_RADAR_REMOVALS_COULD_BE_MISSING_FORCE => {
                ODWarningKind::RadarRemovalsCouldBeMissingForce {
                    rows: ffi_strings(w.row_ids, w.num_row_ids)?,
                    tracks: ffi_req_count(w.count, "track count")?,
                    chi2_every_row_in: w.statistic,
                    bar_every_row_in: w.bound,
                    refine: match w.other_count {
                        0 => false,
                        1 => true,
                        other => {
                            return Err(crate::error::Error::invalid_input(format!(
                                "C ABI returned a refine flag of {other}, not 0 or 1"
                            )));
                        }
                    },
                }
            }
            sys::EMPYREAN_OD_WARNING_PRIOR_USED_UNTESTED => ODWarningKind::PriorUsedUntested {
                orbit_id: ffi_req_string(w.orbit_id, "orbit id")?,
                group_index: ffi_req_count(w.index, "group index")?,
                axes_without_prior: ffi_strings(w.row_ids, w.num_row_ids)?,
            },
            sys::EMPYREAN_OD_WARNING_UNRECOGNIZED => ODWarningKind::Unrecognized,
            other => {
                return Err(crate::error::Error::invalid_input(format!(
                    "C ABI returned unknown warning code: {other}"
                )));
            }
        };
        Ok(ODWarning {
            kind,
            message,
            name,
        })
    }
}

/// What the whole arc made of another solution the initial orbit's window
/// held.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AlternateOutcome {
    /// Its cold-start fit was delivered and is a distinct solution.
    Delivered {
        /// The candidate's own fit of the whole arc.
        fit: Box<DetermineResult>,
        /// This fit's chi-square minus the delivered fit's, over the rows
        /// any delivered flown fit kept; infinite when this fit could not
        /// evaluate a row the delivered fit could.
        delta_chi2: f64,
    },
    /// Its fit is the same orbit as one flown before it: not another
    /// solution.
    SameSolution {
        /// The squared distance of the two fits in weighted observation
        /// space.
        distance2: f64,
    },
    /// Its cold start was refused.
    Refused {
        /// The refusal's message.
        message: String,
        /// The engine's error class, when the refusal is an engine error
        /// rather than a delivery error of this distribution.
        error: Option<ODError>,
    },
    /// An outcome a newer engine reports that this release has no variant
    /// for; no fit is carried.
    Unrecognized,
}

/// One other solution the initial orbit's window held, flown through the
/// whole arc.
#[derive(Debug, Clone, PartialEq)]
pub struct AlternateSolution {
    /// The candidate's index in the initial orbit's candidate list.
    pub candidate: usize,
    /// What the whole arc made of it.
    pub outcome: AlternateOutcome,
}

/// One object's slot in a batch determine: its identifier and either the
/// delivered fit or the typed failure.
#[derive(Debug, Clone, PartialEq)]
pub struct DetermineEntry {
    /// ADES object identifier (permID / provID / trkSub) the
    /// observations were grouped under.
    pub object_id: String,
    /// The fit, or why this object did not produce one.
    pub outcome: std::result::Result<DetermineResult, DetermineFailure>,
}

impl DetermineEntry {
    /// The fit, when this object delivered one.
    pub fn result(&self) -> Option<&DetermineResult> {
        self.outcome.as_ref().ok()
    }

    /// The failure, when this object did not deliver.
    pub fn failure(&self) -> Option<&DetermineFailure> {
        self.outcome.as_ref().err()
    }

    /// Did this object produce a fit?
    pub fn delivered(&self) -> bool {
        self.outcome.is_ok()
    }
}

/// The result of a batch [`Context::determine`](crate::Context::determine),
/// one [`DetermineEntry`] per ADES object in the observations, ordered
/// by `object_id`.
///
/// determine is batch-first: fitting one object is the one-entry case of
/// this type, not a separate call. A failure never removes an object from
/// the table, so `len()` always equals the number of objects the
/// observations grouped into.
///
/// ```no_run
/// use empyrean::{Context, ODConfig};
///
/// let ctx = Context::from_data_dir(None)?;
/// let obs = ctx.read_ades("many_objects.psv")?;
/// let fits = ctx.determine(&obs, None, &ODConfig::default())?;
///
/// for entry in fits.iter() {
///     match &entry.outcome {
///         Ok(fit) => println!(
///             "{}: χ²_red={:.2} extrapolable={}",
///             entry.object_id,
///             fit.summary.reduced_chi2,
///             fit.acceptability.extrapolation_acceptable,
///         ),
///         Err(e) => eprintln!("{}: FAILED, {}", entry.object_id, e.message),
///     }
/// }
/// # Ok::<(), empyrean::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DetermineResults {
    entries: Vec<DetermineEntry>,
    unmatched_orbit_ids: Vec<String>,
}

impl DetermineResults {
    /// The entries, mutably: for the wrapper to attach what the engine's result
    /// has no slot for.
    pub(crate) fn entries_mut(&mut self) -> &mut [DetermineEntry] {
        &mut self.entries
    }

    /// Assemble a batch from per-object entries.
    ///
    /// The engine builds this from a determine call; it is public so a
    /// caller that composes its own multi-pass fit (e.g. a seed solve
    /// followed by a per-object wide refine) can report the composed
    /// result through the same type, failures included, instead of
    /// inventing a parallel shape.
    ///
    /// Entries are expected in `object_id` order; that is the order the
    /// engine produces and the order every consumer writes rows in.
    pub fn from_entries(entries: Vec<DetermineEntry>, unmatched_orbit_ids: Vec<String>) -> Self {
        Self {
            entries,
            unmatched_orbit_ids,
        }
    }

    pub(crate) fn new(entries: Vec<DetermineEntry>, unmatched_orbit_ids: Vec<String>) -> Self {
        Self::from_entries(entries, unmatched_orbit_ids)
    }

    /// Number of objects the observations grouped into, delivered and
    /// failed alike.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Were there no objects at all?
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every slot, in `object_id` order.
    pub fn iter(&self) -> std::slice::Iter<'_, DetermineEntry> {
        self.entries.iter()
    }

    /// The rows of the nuisance covariance table: one per nuisance
    /// parameter of every delivered fit that has one, keyed by the object's
    /// identifier (the id the fitted orbit is written under), in entry
    /// order.
    pub fn nuisance_covariance_rows(&self) -> Vec<super::fit_record::NuisanceCovarianceRow> {
        self.entries
            .iter()
            .filter_map(|e| {
                let fit = e.result()?;
                fit.nuisance_covariance
                    .as_ref()
                    .map(|c| c.rows(&e.object_id))
            })
            .flatten()
            .collect()
    }

    /// The rows of the TT minus UT1 offsets table: one per correlation
    /// window of every delivered fit, keyed by the object's identifier, in
    /// entry order and window order.
    pub fn tt_minus_ut1_offset_rows(&self) -> Vec<super::fit_record::TTMinusUT1OffsetRow> {
        self.entries
            .iter()
            .filter_map(|e| {
                let fit = e.result()?;
                Some(fit.tt_minus_ut1_offsets.iter().map(|o| {
                    super::fit_record::TTMinusUT1OffsetRow {
                        orbit_id: e.object_id.clone(),
                        offset: o.clone(),
                    }
                }))
            })
            .flatten()
            .collect()
    }

    /// Every object identifier, in table order.
    pub fn object_ids(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.object_id.as_str())
    }

    /// The slot for one object, or `None` when the observations carried
    /// no such identifier.
    pub fn get(&self, object_id: &str) -> Option<&DetermineEntry> {
        self.entries.iter().find(|e| e.object_id == object_id)
    }

    /// Only the objects that produced a fit, paired with their id.
    pub fn delivered(&self) -> impl Iterator<Item = (&str, &DetermineResult)> {
        self.entries
            .iter()
            .filter_map(|e| e.result().map(|r| (e.object_id.as_str(), r)))
    }

    /// How many objects produced a fit.
    pub fn delivered_count(&self) -> usize {
        self.entries.iter().filter(|e| e.delivered()).count()
    }

    /// Only the objects that failed.
    pub fn failures(&self) -> impl Iterator<Item = &DetermineFailure> {
        self.entries.iter().filter_map(|e| e.failure())
    }

    /// True when the batch ran but **no** object produced a fit. The
    /// per-object [`failures`](Self::failures) are the diagnosis.
    pub fn all_failed(&self) -> bool {
        !self.entries.is_empty() && self.delivered_count() == 0
    }

    /// Seed orbits from `initial_orbits` that matched no observation
    /// group.
    ///
    /// A non-empty list means those seeds' identities do not appear in
    /// the observations, so they constrained nothing. They are reported
    /// rather than dropped.
    pub fn unmatched_orbit_ids(&self) -> &[String] {
        &self.unmatched_orbit_ids
    }

    /// The one fit, for the common single-object call.
    ///
    /// Errors, loudly, when the batch holds anything other than
    /// exactly one delivered object: zero objects, more than one object
    /// (naming them, so the caller can pick with [`get`](Self::get)
    /// instead), or one object whose fit failed. It never chooses among
    /// several fits on the caller's behalf.
    pub fn into_single(self) -> crate::error::Result<DetermineResult> {
        match self.entries.len() {
            1 => {
                let entry = self.entries.into_iter().next().expect("length checked");
                entry.outcome.map_err(|f| {
                    crate::error::Error::invalid_input(format!(
                        "orbit determination failed for {}: {}",
                        f.object_id, f.message
                    ))
                })
            }
            0 => Err(crate::error::Error::invalid_input(
                "orbit determination produced no objects: the observations \
                 carried no rows to group",
            )),
            n => {
                let ids: Vec<&str> = self.object_ids().collect();
                Err(crate::error::Error::invalid_input(format!(
                    "orbit determination fitted {n} objects ({}); into_single \
                     refuses to choose one, iterate the batch or select with \
                     `get(object_id)`",
                    ids.join(", ")
                )))
            }
        }
    }
}

impl<'a> IntoIterator for &'a DetermineResults {
    type Item = &'a DetermineEntry;
    type IntoIter = std::slice::Iter<'a, DetermineEntry>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

impl IntoIterator for DetermineResults {
    type Item = DetermineEntry;
    type IntoIter = std::vec::IntoIter<DetermineEntry>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

#[cfg(test)]
mod iod_error_tests {
    use super::*;
    use empyrean_sys as sys;

    fn record(code: u32) -> sys::EmpyreanIodError {
        sys::EmpyreanIodError {
            code: code as i32,
            ..Default::default()
        }
    }

    fn decode(r: &sys::EmpyreanIodError) -> IodError {
        IodError::from_ffi(r, "engine text").expect("a code names a cause")
    }

    #[test]
    fn every_cause_names_itself_and_its_fields() {
        let e = IodError::InsufficientObservations { n_obs: 2 };
        assert_eq!(e.variant_name(), "insufficient_observations");
        assert_eq!(e.fields(), vec![("n_obs", IodValue::Count(2))]);
        assert_eq!(e.describe(), "insufficient_observations (n_obs=2)");
        assert_eq!(IodError::NoSolution.describe(), "no_solution");
        let e = IodError::ObserverPositionWithoutCentre {
            row: 1,
            obs_id: None,
            sys: "ICRF".into(),
        };
        assert_eq!(e.fields()[1], ("obs_id", IodValue::Absent));
    }

    #[test]
    fn a_none_record_names_no_cause() {
        assert!(IodError::from_ffi(&record(sys::EMPYREAN_IOD_ERROR_NONE), "m").is_none());
    }

    #[test]
    fn every_code_decodes_to_its_variant_with_its_fields() {
        let mut r = record(sys::EMPYREAN_IOD_ERROR_NO_CONVERGENCE);
        r.count_a = 9;
        assert_eq!(decode(&r), IodError::NoConvergence { iterations: 9 });
        let mut r = record(sys::EMPYREAN_IOD_ERROR_INSUFFICIENT_NIGHTS);
        r.count_a = 2;
        r.real_a = 1.5;
        assert_eq!(
            decode(&r),
            IodError::InsufficientNights {
                nights: 2,
                span_days: 1.5
            }
        );
        let mut r = record(sys::EMPYREAN_IOD_ERROR_POORLY_CONSTRAINED_ORBIT);
        r.quantity = sys::EMPYREAN_SEED_GATE_QUANTITY_PERIHELION_DISTANCE as i32;
        (r.real_a, r.real_b, r.real_c, r.real_d, r.real_e) = (1.0, 2.0, 3.0, 4.0, f64::NAN);
        assert_eq!(
            decode(&r),
            IodError::PoorlyConstrainedOrbit {
                fractional_sigma_a: 1.0,
                sigma_a_au: 2.0,
                a_au: 3.0,
                threshold: 4.0,
                quantity: Some(SeedGateQuantity::PerihelionDistance),
                fractional_sigma: None,
            }
        );
        r.quantity = sys::EMPYREAN_SEED_GATE_QUANTITY_NONE as i32;
        r.real_e = 0.5;
        assert!(matches!(
            decode(&r),
            IodError::PoorlyConstrainedOrbit {
                quantity: None,
                fractional_sigma: Some(x),
                ..
            } if x == 0.5
        ));
        let mut r = record(sys::EMPYREAN_IOD_ERROR_ORIGIN_CONFIG_MISMATCH);
        (r.origin_a, r.origin_b, r.origin_c) = (10, 399, 0);
        assert_eq!(
            decode(&r),
            IodError::OriginConfigMismatch {
                expected: Origin::Sun,
                gauss_origin: Origin::Earth,
                herget_origin: Origin::SolarSystemBarycenter
            }
        );
        let mut r = record(sys::EMPYREAN_IOD_ERROR_OBSERVABLE_KIND_MISMATCH);
        r.count_a = 4;
        r.family_expected = sys::EMPYREAN_IOD_FAMILY_OPTICAL as i32;
        r.family_found = sys::EMPYREAN_IOD_FAMILY_RADAR as i32;
        assert_eq!(
            decode(&r),
            IodError::ObservableKindMismatch {
                row: 4,
                expected: IodObservationFamily::Optical,
                found: IodObservationFamily::Radar
            }
        );
        let mut r = record(sys::EMPYREAN_IOD_ERROR_UNDETERMINED_SEED);
        (r.count_a, r.count_b, r.real_a, r.real_b, r.real_c) = (5, 6, 1e-9, 2.0, 1e-6);
        assert_eq!(
            decode(&r),
            IodError::UndeterminedSeed {
                rank: 5,
                width: 6,
                smallest_eigenvalue: 1e-9,
                eta: 2.0,
                cut: 1e-6
            }
        );
        let mut r = record(sys::EMPYREAN_IOD_ERROR_SINGULAR_NORMAL_MATRIX);
        r.solver = sys::EMPYREAN_IOD_SOLVER_TWO_BODY_REFINEMENT as i32;
        r.count_a = 3;
        assert_eq!(
            decode(&r),
            IodError::SingularNormalMatrix {
                solver: IodSolver::TwoBodyRefinement,
                iteration: 3
            }
        );
        let mut r = record(sys::EMPYREAN_IOD_ERROR_NO_RANGING_SAMPLE);
        r.origin_a = 10;
        (r.real_a, r.real_b) = (0.1, 9.0);
        (r.count_a, r.count_b, r.count_c) = (50, 20, 7);
        assert_eq!(
            decode(&r),
            IodError::NoRangingSample {
                origin: Origin::Sun,
                rho_min: 0.1,
                rho_max: 9.0,
                grid_points: 50,
                admissible: 20,
                converged: 7
            }
        );
        let mut r = record(sys::EMPYREAN_IOD_ERROR_OBSERVATIONS_OF_PERTURBER);
        r.origin_a = 399;
        r.real_a = 4.25;
        assert_eq!(
            decode(&r),
            IodError::ObservationsOfPerturber {
                body: Origin::Earth,
                reduced_chi2: 4.25
            }
        );
        assert_eq!(
            decode(&record(sys::EMPYREAN_IOD_ERROR_HERGET_GRID_HAS_NO_RANGE)),
            IodError::HergetGridHasNoRange
        );
    }

    #[test]
    fn an_unknown_code_is_unrecognised_with_the_message() {
        let r = record(sys::EMPYREAN_IOD_ERROR_UNRECOGNIZED);
        assert_eq!(
            decode(&r),
            IodError::Unrecognised {
                message: "engine text".to_string()
            }
        );
        let r = record(200);
        assert!(matches!(decode(&r), IodError::Unrecognised { .. }));
    }

    #[test]
    fn an_origin_the_wrapper_cannot_name_is_unrecognised_not_a_wrong_origin() {
        let mut r = record(sys::EMPYREAN_IOD_ERROR_OBSERVATIONS_OF_PERTURBER);
        r.origin_a = 12345;
        assert!(matches!(decode(&r), IodError::Unrecognised { .. }));
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use crate::coordinate::{Frame, Origin};
    use crate::propagate::ForceModelTier;

    fn summary() -> ResidualSummary {
        ResidualSummary {
            num_obs: 42,
            num_selected: 40,
            num_rejected: 2,
            n_eff: 40.0,
            expected_median_d2: 1.3863,
            expected_tail: 0.0111,
            chi2: 38.0,
            dof: 34,
            reduced_chi2: 1.12,
            rms_ra_arcsec: 0.31,
            rms_dec_arcsec: 0.28,
            rms_combined_arcsec: 0.30,
            weighted_rms_ra: 0.9,
            weighted_rms_dec: 0.8,
            weighted_rms_combined: 0.85,
            mean_ra_arcsec: 0.01,
            mean_dec_arcsec: -0.02,
            std_ra_arcsec: 0.31,
            std_dec_arcsec: 0.28,
            rms_along_track_arcsec: f64::NAN,
            rms_cross_track_arcsec: f64::NAN,
            optical_chi2: 40.0,
            optical_dof: 74,
            optical_effective_dof: f64::NAN,
            optical_reduced_chi2: 0.54,
            optical_noise_dof: f64::NAN,
            optical_noise_reduced_chi2: f64::NAN,
            radar_chi2: 0.0,
            num_radar_selected: 0,
            num_radar_rejected: 0,
            radar_effective_dof: f64::NAN,
        }
    }

    fn acceptability() -> AcceptabilityReport {
        AcceptabilityReport {
            fit_acceptable: true,
            extrapolation_acceptable: true,
            converged_ok: true,
            reduced_chi2_ok: true,
            reduced_chi2_value: 1.12,
            reduced_chi2_threshold: 2.0,
            rms_ok: true,
            rms_value_arcsec: 0.31,
            rms_threshold_arcsec: 1.0,
            residual_isotropy_ok: true,
            at_ct_ratio_value: f64::NAN,
            at_ct_ratio_threshold: 3.0,
            covariance_ok: true,
            arc_coverage_ok: true,
            arc_days_value: 900.0,
            arc_days_threshold: 30.0,
            fractional_sigma_a_ok: true,
            fractional_sigma_a_value: 1.0e-6,
            fractional_sigma_a_threshold: 1.0e-3,
            selection_fraction_ok: true,
            selection_fraction_value: 40.0 / 42.0,
            selection_fraction_threshold: 0.7,
            selected_arc_coverage_ok: true,
            selected_arc_days_value: 890.0,
            selected_arc_fraction_value: 0.99,
            selected_arc_fraction_threshold: 0.8,
            trailing_gap_ok: true,
            trailing_gap_days_value: 0.0,
            trailing_gap_threshold: 30.0,
            radar_fit_ok: None,
            residuals_acceptable: true,
            kept_coverage_ok: true,
            kept_coverage_value: 0.97,
            kept_coverage_threshold: 0.7,
        }
    }

    fn fit() -> DetermineResult {
        let state = crate::CoordinateState::cartesian(
            crate::Epoch::from_mjd_tdb(60000.0),
            [1.0, 0.1, 0.02, -0.003, 0.017, 0.0006],
            Frame::EclipticJ2000,
            Origin::Sun,
        );
        DetermineResult {
            od_warnings: Vec::new(),
            alternate_solutions: None,
            non_grav_significance: None,
            non_grav_selection: None,
            cr_area_to_mass: None,
            geodesic_declines: crate::od::fit_record::GeodesicDeclines {
                count: 0,
                last: None,
            },
            rejection_schedule: crate::od::fit_record::RejectionScheduleRun::NotRun,
            prior_outcome: crate::od::fit_record::PriorOutcome::Unused,
            nuisance_covariance: None,
            tt_minus_ut1_offsets: Vec::new(),
            non_grav_model_source: None,
            non_grav_model_comparison: None,
            gn_rescues: 0,
            ladder_merges: Vec::new(),
            truncation_escalation: None,
            alternate_law_fit: None,
            posterior: crate::Orbit::new(state),
            posterior_cartesian: [0.0; 6],
            posterior_covariance: [[0.0; 6]; 6],
            fit_epoch: crate::Epoch::from_mjd_tdb(60000.0),
            delivery: crate::od::Delivery::Solved,
            covariance_mean_offset: None,
            orbit: crate::Orbit::new(state),
            residuals: Vec::new(),
            summary: summary(),
            iterations: 5,
            update_norm: 1.0e-12,
            converged: true,
            covariance: [[0.0; 6]; 6],
            cartesian: [1.0, 0.1, 0.02, -0.003, 0.017, 0.0006],
            covariance_representation: CovarianceRepresentation::Cartesian,
            covariance_9x9: None,
            non_grav_delta: None,
            rejection_passes: 1,
            rejection_kind: DeliveredRejectionKind::Known(
                crate::od::rejection::RejectionKind::Adaptive,
            ),
            rejection_enabled: true,
            not_debiased: Vec::new(),
            orbit_dv_corrections: Vec::new(),
            weighting_used: crate::od::weighting::WeightingUsed {
                table: crate::od::weighting::WeightingTable::Empyrean { revision: 2 },
                sigma_policy: crate::od::weighting::SigmaPolicy::Floor,
                nightly: Some(crate::od::weighting::NightlyUsed {
                    scheme: crate::od::weighting::NightlyScheme::VFCC2017,
                    scope: crate::od::weighting::NightlyScope::CcdRows,
                    max_gap_days: 0.5,
                }),
            },
            num_oppositions_fit: 3,
            force_model_used: ForceModelTier::Standard,
            solve_for_used: SolveForParams::StateOnly,
            acceptability: acceptability(),
            station_biases: Vec::new(),
            solved_covariance: None,
            dt_delta: None,
            amrat_delta: None,
            thrust_delta_m_per_s: Vec::new(),
            thrust_correction_covariances: Vec::new(),
            dispositions: SolveFor::default(),
            warnings: Vec::new(),
            dv_frame: None,
            photometry: None,
            covariance_trust: None,
            // A hand-built fixture, not a solver run: `None` throughout
            // is exactly what that reads as on the real surface.
            termination: None,
            gn_step_qnorm: None,
            mu_final: None,
            accepted_steps: 0,
            final_solve_iterations: None,
            stall_delivery: None,
            resolved_method: crate::CovarianceKind::Linear,
        }
    }

    fn delivered(object_id: &str) -> DetermineEntry {
        DetermineEntry {
            object_id: object_id.to_string(),
            outcome: Ok(fit()),
        }
    }

    fn failed(object_id: &str, kind: DetermineFailureKind) -> DetermineEntry {
        DetermineEntry {
            object_id: object_id.to_string(),
            outcome: Err(DetermineFailure {
                object_id: object_id.to_string(),
                message: "no viable IOD seed".to_string(),
                kind,
                od_error: None,
                iod_error: None,
                category: None,
                od_detail: None,
            }),
        }
    }

    /// A failed object stays in the table. Dropping it would leave the
    /// caller with a shorter batch than they submitted and no signal.
    #[test]
    fn failures_stay_in_the_table() {
        let batch = DetermineResults::new(
            vec![
                delivered("2024 YR4"),
                failed("K25A00B", DetermineFailureKind::IOD),
                delivered("433"),
            ],
            Vec::new(),
        );
        assert_eq!(batch.len(), 3, "every input object keeps its row");
        assert_eq!(batch.delivered_count(), 2);
        assert_eq!(batch.failures().count(), 1);
        assert!(!batch.all_failed());
        assert_eq!(
            batch.object_ids().collect::<Vec<_>>(),
            vec!["2024 YR4", "K25A00B", "433"]
        );
    }

    #[test]
    fn lookup_finds_delivered_and_failed_objects() {
        let batch = DetermineResults::new(
            vec![
                delivered("2024 YR4"),
                failed("K25A00B", DetermineFailureKind::RadarOnly),
            ],
            Vec::new(),
        );

        let hit = batch.get("2024 YR4").expect("delivered object is findable");
        assert!(hit.delivered());
        assert!(hit.result().is_some());
        assert!(hit.failure().is_none());

        let miss = batch.get("K25A00B").expect("failed object is findable");
        assert!(!miss.delivered());
        assert!(miss.result().is_none());
        let f = miss.failure().expect("carries a typed failure");
        assert_eq!(f.kind, DetermineFailureKind::RadarOnly);
        assert_eq!(f.object_id, "K25A00B");
        assert!(f.to_string().contains("K25A00B"));

        assert!(batch.get("1997 XF11").is_none(), "absent object is None");
    }

    /// The whole point of the batch surface: `into_single` must refuse
    /// rather than pick, because picking is how N−1 fits used to vanish.
    #[test]
    fn into_single_refuses_a_multi_object_batch() {
        let batch =
            DetermineResults::new(vec![delivered("2024 YR4"), delivered("433")], Vec::new());
        let err = batch.into_single().expect_err("must refuse to choose");
        assert!(err.message.contains("2 objects"), "{}", err.message);
        // Both identities are named so the caller can select one.
        assert!(err.message.contains("2024 YR4"), "{}", err.message);
        assert!(err.message.contains("433"), "{}", err.message);
    }

    #[test]
    fn into_single_unwraps_the_one_object_case() {
        let batch = DetermineResults::new(vec![delivered("2024 YR4")], Vec::new());
        let fit = batch.into_single().expect("one delivered object unwraps");
        assert!(fit.converged);
        assert_eq!(fit.summary.num_obs, 42);
    }

    #[test]
    fn into_single_surfaces_the_failure_of_a_lone_failed_object() {
        let batch = DetermineResults::new(
            vec![failed("K25A00B", DetermineFailureKind::OD)],
            Vec::new(),
        );
        let err = batch.into_single().expect_err("a failed fit is not a fit");
        assert!(err.message.contains("K25A00B"), "{}", err.message);
        assert!(
            err.message.contains("no viable IOD seed"),
            "{}",
            err.message
        );
    }

    #[test]
    fn into_single_reports_an_empty_batch_as_such() {
        let batch = DetermineResults::new(Vec::new(), Vec::new());
        assert!(batch.is_empty());
        let err = batch.into_single().expect_err("nothing to unwrap");
        assert!(err.message.contains("no objects"), "{}", err.message);
    }

    /// Zero delivered is a state the caller can detect and diagnose, not
    /// an empty success.
    #[test]
    fn all_failed_is_detectable_with_per_object_reasons() {
        let batch = DetermineResults::new(
            vec![
                failed("A", DetermineFailureKind::IOD),
                failed("B", DetermineFailureKind::EarthOrientationCoverage),
            ],
            Vec::new(),
        );
        assert!(batch.all_failed());
        assert_eq!(batch.delivered_count(), 0);
        let kinds: Vec<_> = batch.failures().map(|f| f.kind).collect();
        assert_eq!(
            kinds,
            vec![
                DetermineFailureKind::IOD,
                DetermineFailureKind::EarthOrientationCoverage
            ]
        );
    }

    /// An empty batch is not "all failed"; there was nothing to fail.
    #[test]
    fn an_empty_batch_is_not_all_failed() {
        assert!(!DetermineResults::new(Vec::new(), Vec::new()).all_failed());
    }

    /// A seed that matched no observation group is reported, not
    /// silently ignored.
    #[test]
    fn unmatched_seeds_are_reported() {
        let batch =
            DetermineResults::new(vec![delivered("2024 YR4")], vec!["1997 XF11".to_string()]);
        assert_eq!(batch.unmatched_orbit_ids(), ["1997 XF11"]);
    }

    /// An engine failure code this build does not know keeps its raw
    /// value rather than collapsing into a generic bucket.
    #[test]
    fn unknown_failure_codes_keep_their_raw_value() {
        assert_eq!(
            DetermineFailureKind::from_code(9999),
            DetermineFailureKind::Unknown(9999)
        );
        assert_eq!(
            DetermineFailureKind::from_code(empyrean_sys::EMPYREAN_OD_FAILURE_IOD),
            DetermineFailureKind::IOD
        );
        assert_eq!(
            DetermineFailureKind::from_code(
                empyrean_sys::EMPYREAN_OD_FAILURE_NON_GRAV_NOT_RECOVERED
            ),
            DetermineFailureKind::NonGravNotRecovered
        );
    }

    /// Every `EMPYREAN_OD_FAILURE_*` code the C header defines has a variant
    /// here: none reaches a caller as `Unknown`. The codes are read from the
    /// header text itself, so a code added to the header without a variant
    /// fails this test by name.
    #[test]
    fn every_header_failure_code_has_a_variant() {
        let header = include_str!("../../../include/empyrean.h");
        let mut seen = 0;
        for line in header.lines() {
            let Some(rest) = line.strip_prefix("#define EMPYREAN_OD_FAILURE_") else {
                continue;
            };
            let mut parts = rest.split_whitespace();
            let (Some(name), Some(value)) = (parts.next(), parts.next()) else {
                continue;
            };
            let code: i32 = value.parse().expect("a failure code is an integer");
            if name == "NONE" {
                // The delivered case: no failure, so no variant.
                continue;
            }
            assert!(
                !matches!(
                    DetermineFailureKind::from_code(code),
                    DetermineFailureKind::Unknown(_)
                ),
                "EMPYREAN_OD_FAILURE_{name} ({code}) has no DetermineFailureKind variant"
            );
            seen += 1;
        }
        assert!(
            seen >= 13,
            "the header lists at least thirteen failure codes, found {seen}"
        );
    }

    /// Both iteration shapes reach every slot.
    #[test]
    fn iteration_covers_every_slot() {
        let batch = DetermineResults::new(
            vec![delivered("A"), failed("B", DetermineFailureKind::OD)],
            Vec::new(),
        );
        assert_eq!(batch.iter().count(), 2);
        assert_eq!((&batch).into_iter().count(), 2);
        assert_eq!(batch.into_iter().count(), 2);
    }

    /// The fit summary describes every INPUT object, so a failed fit is
    /// a row with NaN measurements and a reason, never an absence.
    #[test]
    fn fit_summary_rows_cover_failures_with_nan_not_zero() {
        let batch = DetermineResults::new(
            vec![
                delivered("2024 YR4"),
                failed("K25A00B", DetermineFailureKind::IOD),
            ],
            Vec::new(),
        );
        let rows = crate::FitSummaryRow::from_results(&batch);
        assert_eq!(rows.len(), 2, "one row per input object");

        assert_eq!(rows[0].status, "delivered");
        assert_eq!(rows[0].object_id, "2024 YR4");
        assert!(rows[0].converged);
        assert_eq!(rows[0].n_obs, 42);
        assert_eq!(rows[0].n_selected, 40);
        assert!(rows[0].error.is_none());
        assert!(rows[0].extrapolation_acceptable);
        assert_eq!(rows[0].trailing_gap_days, 0.0);
        // A state-only fit has no tagged solved covariance; its width is 6.
        assert_eq!(rows[0].solve_for_width, 6);

        assert_eq!(rows[1].status, "failed");
        assert_eq!(rows[1].object_id, "K25A00B");
        assert!(!rows[1].converged);
        assert!(rows[1].reduced_chi2.is_nan(), "no fit means no χ², not 0");
        assert!(rows[1].rms_ra_arcsec.is_nan());
        assert!(rows[1].selection_fraction.is_nan());
        assert!(rows[1].fractional_sigma_a.is_nan());
        assert!(!rows[1].fit_acceptable && !rows[1].extrapolation_acceptable);
        assert_eq!(rows[1].error.as_deref(), Some("no viable IOD seed"));
    }

    #[test]
    fn solver_stop_criterion_line_matches_the_engine() {
        // The four genuine convergence criteria and nothing else; the
        // same line scott draws; StalledDelivered explicitly means no
        // criterion latched.
        use super::SolverStop as S;
        let all = [
            S::GradientTolerance,
            S::StepTolerance,
            S::CostTolerance,
            S::MaxIterations,
            S::DampingExhausted,
            S::InnerTrialsExhausted,
            S::StalledDelivered,
            S::NoiseFloor,
            S::Unrecognized,
        ];
        let criteria: Vec<_> = all.iter().filter(|s| s.is_solver_criterion()).collect();
        assert_eq!(
            criteria,
            [&S::GradientTolerance, &S::StepTolerance, &S::CostTolerance]
        );
        // Tag strings are the stable wire vocabulary, all distinct.
        let mut tags: Vec<_> = all.iter().map(|s| s.as_str()).collect();
        tags.sort_unstable();
        tags.dedup();
        assert_eq!(tags.len(), all.len());
    }

    #[test]
    fn stall_step_sigmas_is_the_root_of_the_quadratic_form() {
        let stall = super::StallDelivery {
            underlying_stop: super::SolverStop::DampingExhausted,
            gn_qnorm: 4.0e-4,
            convergence_tol: 1.0e-5,
            optical_reduced_chi2: 1.1,
        };
        assert_eq!(stall.step_sigmas(), 2.0e-2);
    }
}

#[cfg(test)]
mod noise_model_decode_tests {
    use super::*;
    use crate::od::rejection::RejectionKind;
    use crate::od::weighting::NoiseModel;

    #[test]
    fn blunder_reason_arrives_as_code_16() {
        assert_eq!(empyrean_sys::EMPYREAN_REJECTION_BLUNDER, 16);
        assert_eq!(RejectionReason::from_int(16), RejectionReason::Blunder);
    }

    /// Every published code decodes to its own reason and encodes back to
    /// itself; a code nobody named keeps its number and is never read as
    /// "not evaluated".
    #[test]
    fn every_rejection_code_has_its_own_reason_and_unknown_keeps_its_number() {
        use empyrean_sys as sys;
        let published = [
            (
                sys::EMPYREAN_REJECTION_ACCEPTED as i32,
                RejectionReason::Accepted,
            ),
            (
                sys::EMPYREAN_REJECTION_CHI_SQUARED as i32,
                RejectionReason::ChiSquared,
            ),
            (
                sys::EMPYREAN_REJECTION_SIGMA_CLIP as i32,
                RejectionReason::SigmaClip,
            ),
            (
                sys::EMPYREAN_REJECTION_ADAPTIVE as i32,
                RejectionReason::Adaptive,
            ),
            (
                sys::EMPYREAN_REJECTION_UNSUPPORTED_OBSERVATORY as i32,
                RejectionReason::UnsupportedObservatory,
            ),
            (
                sys::EMPYREAN_REJECTION_CMC2003 as i32,
                RejectionReason::CMC2003,
            ),
            (
                sys::EMPYREAN_REJECTION_RADAR_UNSUPPORTED as i32,
                RejectionReason::RadarObservationsUnsupported,
            ),
            (
                sys::EMPYREAN_REJECTION_OCCULTATION_UNSUPPORTED as i32,
                RejectionReason::OccultationObservationsUnsupported,
            ),
            (
                sys::EMPYREAN_REJECTION_OUTSIDE_ARC as i32,
                RejectionReason::OutsideArc,
            ),
            (
                sys::EMPYREAN_REJECTION_NON_FINITE_CHI2 as i32,
                RejectionReason::NonFiniteChi2,
            ),
            (
                sys::EMPYREAN_REJECTION_MISSING_JACOBIAN as i32,
                RejectionReason::MissingJacobian,
            ),
            (
                sys::EMPYREAN_REJECTION_SPACECRAFT_KERNEL_MISSING as i32,
                RejectionReason::SpacecraftKernelMissing,
            ),
            (
                sys::EMPYREAN_REJECTION_OBSERVER_CONSTRUCTION_FAILED as i32,
                RejectionReason::ObserverConstructionFailed,
            ),
            (
                sys::EMPYREAN_REJECTION_NEVER_ABSORBED as i32,
                RejectionReason::NeverAbsorbed,
            ),
            (
                sys::EMPYREAN_REJECTION_PER_OBSERVATION_SITE_REQUIRED as i32,
                RejectionReason::PerObservationSiteRequired,
            ),
            (
                sys::EMPYREAN_REJECTION_BLUNDER as i32,
                RejectionReason::Blunder,
            ),
            (
                sys::EMPYREAN_REJECTION_DEPRECATED_OBSERVATION as i32,
                RejectionReason::DeprecatedObservation,
            ),
            (
                sys::EMPYREAN_REJECTION_NOT_EVALUATED,
                RejectionReason::NotEvaluated,
            ),
        ];
        for (code, reason) in published {
            assert_eq!(RejectionReason::from_int(code), reason, "code {code}");
            assert_eq!(reason.to_int(), code, "{reason:?}");
        }
        for code in [3, 18, 99, -2] {
            let reason = RejectionReason::from_int(code);
            assert_eq!(reason, RejectionReason::Unknown(code));
            assert_ne!(reason, RejectionReason::NotEvaluated);
            assert_eq!(reason.to_int(), code);
        }
    }

    #[test]
    fn sigma_source_tags_decode() {
        assert_eq!(
            SigmaSource::from_int(empyrean_sys::EMPYREAN_SIGMA_SOURCE_REPORTED as u8),
            SigmaSource::Reported
        );
        assert_eq!(
            SigmaSource::from_int(empyrean_sys::EMPYREAN_SIGMA_SOURCE_PRESET as u8),
            SigmaSource::Preset
        );
        assert_eq!(
            SigmaSource::from_int(empyrean_sys::EMPYREAN_SIGMA_SOURCE_LAYER as u8),
            SigmaSource::Layer
        );
        assert_eq!(
            SigmaSource::from_int(empyrean_sys::EMPYREAN_SIGMA_SOURCE_DEFAULT as u8),
            SigmaSource::Default
        );
        assert_eq!(
            SigmaSource::from_int(empyrean_sys::EMPYREAN_SIGMA_SOURCE_NOT_WEIGHTED as u8),
            SigmaSource::NotWeighted
        );
    }

    #[test]
    fn per_row_noise_model_decodes() {
        assert_eq!(
            noise_model_from_ffi(empyrean_sys::EMPYREAN_NOISE_MODEL_GAUSSIAN as u8, f64::NAN),
            DeliveredNoiseModel::Known(NoiseModel::Gaussian)
        );
        assert_eq!(
            noise_model_from_ffi(empyrean_sys::EMPYREAN_NOISE_MODEL_STUDENT_T as u8, 4.0),
            DeliveredNoiseModel::Known(NoiseModel::StudentT { nu: 4.0 })
        );
        assert_eq!(
            noise_model_from_ffi(empyrean_sys::EMPYREAN_NOISE_MODEL_NIGHT_SCALE as u8, 6.0),
            DeliveredNoiseModel::Known(NoiseModel::NightScale { nu: 6.0 })
        );
    }

    #[test]
    fn an_unknown_law_tag_keeps_its_raw_value_and_is_not_gaussian() {
        // A library newer than this wrapper mints a fourth law tag: it must
        // surface as itself, never silently as Gaussian.
        let decoded = noise_model_from_ffi(99, 4.0);
        assert_eq!(decoded, DeliveredNoiseModel::Unknown(99));
        assert_ne!(decoded, DeliveredNoiseModel::Known(NoiseModel::Gaussian));
    }

    #[test]
    fn rejection_kind_tags_decode() {
        assert_eq!(
            rejection_kind_from_ffi(empyrean_sys::EMPYREAN_REJECTION_KIND_ADAPTIVE as u8),
            DeliveredRejectionKind::Known(RejectionKind::Adaptive)
        );
        assert_eq!(
            rejection_kind_from_ffi(empyrean_sys::EMPYREAN_REJECTION_KIND_CMC2003 as u8),
            DeliveredRejectionKind::Known(RejectionKind::CMC2003)
        );
        assert_eq!(
            rejection_kind_from_ffi(empyrean_sys::EMPYREAN_REJECTION_KIND_BLUNDER as u8),
            DeliveredRejectionKind::Known(RejectionKind::Blunder)
        );
    }

    #[test]
    fn an_unknown_gate_tag_keeps_its_raw_value_and_is_not_adaptive() {
        let decoded = rejection_kind_from_ffi(99);
        assert_eq!(decoded, DeliveredRejectionKind::Unknown(99));
        assert_ne!(
            decoded,
            DeliveredRejectionKind::Known(RejectionKind::Adaptive)
        );
    }
}

#[cfg(test)]
mod od_error_tests {
    use super::{ODError, OdErrorDetail};

    /// Every EMPYREAN_OD_ERROR_* code round-trips to the same-named wrapper
    /// variant, all 93 map to distinct variants, and none collides with
    /// the NONE sentinel.
    #[test]
    fn od_error_codes_round_trip_to_named_variants() {
        let table: [(i32, ODError); 97] = [
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NOT_CARTESIAN as i32,
                ODError::NotCartesian,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NO_COVARIANCE_ON_ORBIT as i32,
                ODError::NoCovarianceOnOrbit,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_UNSUPPORTED_UNCERTAINTY_METHOD as i32,
                ODError::UnsupportedUncertaintyMethod,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NOT_SINGLE_ORBIT as i32,
                ODError::NotSingleOrbit,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_EPHEMERIS_GENERATION as i32,
                ODError::EphemerisGeneration,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NO_VALID_OBSERVATIONS as i32,
                ODError::NoValidObservations,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NO_OBSERVATIONS_FOR_ORBIT as i32,
                ODError::NoObservationsForOrbit,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NOT_CONVERGED as i32,
                ODError::NotConverged,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_RETRY_LADDER_EXHAUSTED as i32,
                ODError::RetryLadderExhausted,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NON_FINITE_TRIAL_COSTS as i32,
                ODError::NonFiniteTrialCosts,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NON_FINITE_EVALUATION as i32,
                ODError::NonFiniteEvaluation,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_PERIHELION_EPOCH_REQUIRES_HELIOCENTRIC as i32,
                ODError::PerihelionEpochRequiresHeliocentric,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_PERIHELION_EPOCH_NON_FINITE as i32,
                ODError::PerihelionEpochNonFinite,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SOLVER_CONTRACT_VIOLATION as i32,
                ODError::SolverContractViolation,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_INVALID_SOLVER_CONFIG as i32,
                ODError::InvalidSolverConfig,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_RETIRED_SOLVER_KNOB as i32,
                ODError::RetiredSolverKnob,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_PRIOR_CONSTRUCTION as i32,
                ODError::PriorConstruction,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_THRUST_PARAMS_MISSING as i32,
                ODError::ThrustParamsMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_THRUST_PRIOR_MISMATCH as i32,
                ODError::ThrustPriorMismatch,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_CONSIDER_PRIOR_UNAVAILABLE as i32,
                ODError::ConsiderPriorUnavailable,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_MANEUVER_NOT_BRACKETED as i32,
                ODError::ManeuverNotBracketed,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NON_GRAV_DT_MISSING as i32,
                ODError::NonGravDTMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_DT_PRIOR_MISSING as i32,
                ODError::DTPriorMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_UNSUPPORTED_SOLVED_WIDTH as i32,
                ODError::UnsupportedSolvedWidth,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SRP_PARAMS_MISSING as i32,
                ODError::SRPParamsMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_AMRAT_PRIOR_MISSING as i32,
                ODError::AMRATPriorMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_AMRAT_NOT_PHYSICAL as i32,
                ODError::AMRATNotPhysical,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_ARC_TRUNCATION_DISABLED as i32,
                ODError::ArcTruncationDisabled,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_INVALID_OBSERVATION_UNCERTAINTY as i32,
                ODError::InvalidObservationUncertainty,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OBSERVATION_CONVERSION as i32,
                ODError::ObservationConversion,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OBSERVER_CONSTRUCTION as i32,
                ODError::ObserverConstruction,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_EARTH_ORIENTATION_COVERAGE_INCOMPLETE as i32,
                ODError::EarthOrientationCoverageIncomplete,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_PATHOLOGICAL_IOD as i32,
                ODError::PathologicalIOD,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_PROPAGATION_OUT_OF_COVERAGE as i32,
                ODError::PropagationOutOfCoverage,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_UNSUPPORTED_OUTPUT_REPRESENTATION as i32,
                ODError::UnsupportedOutputRepresentation,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_DEGENERATE_REPRESENTATION as i32,
                ODError::DegenerateRepresentation,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_PHOTOMETRIC_FIT as i32,
                ODError::PhotometricFit,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NOISE_MODEL_REJECTION_UNSET as i32,
                ODError::NoiseModelRejectionUnset,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NIGHT_SCALE_NOT_YET_VALIDATED as i32,
                ODError::NightScaleNotYetValidated,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NOISE_MODEL_COMPOSITION_UNSUPPORTED as i32,
                ODError::NoiseModelCompositionUnsupported,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OBSERVED_INFORMATION_NOT_POSITIVE_DEFINITE as i32,
                ODError::ObservedInformationNotPositiveDefinite,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NOISE_MODEL_IRLS_NOT_CONVERGED as i32,
                ODError::NoiseModelIrlsNotConverged,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_UNKNOWN_OBSERVATORY_CODE as i32,
                ODError::UnknownObservatoryCode,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_INVALID_WEIGHTING_CONFIG as i32,
                ODError::InvalidWeightingConfig,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NON_FINITE_WEIGHT_MATRIX as i32,
                ODError::NonFiniteWeightMatrix,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_WEIGHT_MATRIX_NOT_POSITIVE_DEFINITE as i32,
                ODError::WeightMatrixNotPositiveDefinite,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED as i32,
                ODError::SolvedAxisUnconstrained,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_FRAME_NOT_ROTATABLE_TO_ICRF as i32,
                ODError::SeedFrameNotRotatableToICRF,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_ORIGIN_NOT_RESOLVABLE_TO_SSB as i32,
                ODError::SeedOriginNotResolvableToSSB,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_REPRESENTATION_NOT_CONVERTIBLE as i32,
                ODError::SeedRepresentationNotConvertible,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_JOINT_NOT_TRANSPORTABLE as i32,
                ODError::SeedJointNotTransportable,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_MISSING_GRAVITATIONAL_PARAMETER as i32,
                ODError::MissingGravitationalParameter,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_ORIGIN_NOT_RESOLVABLE as i32,
                ODError::OriginNotResolvable,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_CURVATURE_FLIGHT_REFUSED as i32,
                ODError::CurvatureFlightRefused,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_RANK_DEFICIENT_NORMAL_MATRIX as i32,
                ODError::RankDeficientNormalMatrix,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NON_POSITIVE_DEGREES_OF_FREEDOM as i32,
                ODError::NonPositiveDegreesOfFreedom,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_REJECTION_FLOOR_REACHED as i32,
                ODError::RejectionFloorReached,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_REJECTION_DID_NOT_SETTLE as i32,
                ODError::RejectionDidNotSettle,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_INVALID_NON_GRAV_MODEL as i32,
                ODError::InvalidNonGravModel,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITHOUT_NON_GRAV_FIT as i32,
                ODError::NonGravModelWithoutNonGravFit,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NON_GRAV_MODEL_WITH_UNSOLVED_COEFFICIENT as i32,
                ODError::NonGravModelWithUnsolvedCoefficient,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_DECLARED_COVARIANCE_NEEDS_CONSIDER as i32,
                ODError::DeclaredCovarianceNeedsConsider,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_THRUST_SEGMENT_PRIOR_MISSING as i32,
                ODError::ThrustSegmentPriorMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_MARSDEN_PRIOR_MISSING as i32,
                ODError::MarsdenPriorMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_WINDOW_ROWS_NOT_ABSORBED as i32,
                ODError::SeedWindowRowsNotAbsorbed,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OUTPUT_EPOCH_CONFIRMATION as i32,
                ODError::OutputEpochConfirmation,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_CONFIRMATION_POSTERIOR_DISAGREES as i32,
                ODError::ConfirmationPosteriorDisagrees,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_POST_FIT_EVALUATION as i32,
                ODError::PostFitEvaluation,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OBSERVER_POSITION_WITHOUT_CENTRE as i32,
                ODError::ObserverPositionWithoutCentre,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_DEBIASING_TABLE_MISSING as i32,
                ODError::DebiasingTableMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_TRAJECTORY_IMPACTS_BODY as i32,
                ODError::TrajectoryImpactsBody,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_PARAMETER_AXIS_WITHOUT_FORCE_RECORD as i32,
                ODError::ParameterAxisWithoutForceRecord,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_THRUST_CENTRAL_BODY_UNRESOLVED as i32,
                ODError::ThrustCentralBodyUnresolved,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_THRUST_SEGMENT_OUTSIDE_AXIS_TABLE as i32,
                ODError::ThrustSegmentOutsideAxisTable,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_TRANSFERRED_COVARIANCE_WITHHELD as i32,
                ODError::TransferredCovarianceWithheld,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_INFLUENCE as i32,
                ODError::Influence,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_NUISANCE as i32,
                ODError::Nuisance,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_TIMING_RATES_MISSING as i32,
                ODError::TimingRatesMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_TIMING_INFLATION_NOT_CONVERGED as i32,
                ODError::TimingInflationNotConverged,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_EOP_SIGMA_NOT_COVERED as i32,
                ODError::EOPSigmaNotCovered,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_EOP_SIGMA_TABLE_MISSING as i32,
                ODError::EOPSigmaTableMissing,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OBSERVATION_LIGHT_TIME as i32,
                ODError::ObservationLightTime,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OBSERVABLE_KIND_MISMATCH as i32,
                ODError::ObservableKindMismatch,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_RADAR_ONLY as i32,
                ODError::RadarOnly,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OBSERVATION_TYPE_REFUSED as i32,
                ODError::ObservationTypeRefused,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED as i32,
                ODError::FlightRowRefused,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_REJECTION_CYCLED as i32,
                ODError::RejectionCycled,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_PRIOR_WITHOUT_SEED as i32,
                ODError::SeedPriorWithoutSeed,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_PRIOR_DECLARES_NO_PARAMETER as i32,
                ODError::SeedPriorDeclaresNoParameter,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SEED_PRIOR_ON_REFINE as i32,
                ODError::SeedPriorOnRefine,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_ORBIT_PROPAGATION_FAILED as i32,
                ODError::OrbitPropagationFailed,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_ORBIT_EPHEMERIS_FAILED as i32,
                ODError::OrbitEphemerisFailed,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_POSTERIOR_JOINT_CONSTRUCTION as i32,
                ODError::PosteriorJointConstruction,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_THREAD_BUDGET as i32,
                ODError::ThreadBudget,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SPK_SUBSTITUTED_BODY as i32,
                ODError::SPKSubstitutedBody,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_OUTPUT_EPOCH_TRANSPORT as i32,
                ODError::OutputEpochTransport,
            ),
            (
                empyrean_sys::EMPYREAN_OD_ERROR_SAMPLED_COVARIANCE_AS_PRIOR as i32,
                ODError::SampledCovarianceAsPrior,
            ),
        ];
        let mut seen_codes = std::collections::BTreeSet::new();
        let mut seen_variants = std::collections::BTreeSet::new();
        for (code, variant) in table {
            assert_eq!(
                ODError::from_code(code),
                variant,
                "code {code} must decode to its variant"
            );
            assert_ne!(
                code,
                empyrean_sys::EMPYREAN_OD_ERROR_NONE as i32,
                "no variant code is NONE"
            );
            assert!(seen_codes.insert(code), "code {code} is not distinct");
            assert!(
                seen_variants.insert(format!("{variant:?}")),
                "variant {variant:?} is not distinct"
            );
        }
        assert_eq!(seen_codes.len(), 97);
        // The unconstrained-axis code decodes to its own named variant,
        // never Unknown, the mutation point for the new arm.
        assert_eq!(
            ODError::from_code(empyrean_sys::EMPYREAN_OD_ERROR_SOLVED_AXIS_UNCONSTRAINED as i32),
            ODError::SolvedAxisUnconstrained,
        );
    }

    /// A code this build does not know decodes to Unknown(raw), never a
    /// valid-looking variant.
    #[test]
    fn an_unknown_od_error_code_keeps_its_raw_value() {
        assert_eq!(ODError::from_code(9999), ODError::Unknown(9999));
        assert_ne!(ODError::from_code(9999), ODError::NotCartesian);
    }

    /// A flight-row refusal's C record reads back as its own detail, with
    /// every field, and its fields are named the same at every channel.
    ///
    /// Mutations that must fail it: read the event epoch into the asked
    /// epoch, drop the component or the periapsis altitude, or decode code 5
    /// as the unrecognised detail.
    #[test]
    fn a_flight_row_refusal_reads_back_with_its_fields() {
        use empyrean_sys as sys;
        let own = |t: &str| std::ffi::CString::new(t).unwrap().into_raw();
        let mut r: sys::EmpyreanOdErrorDetail = unsafe { std::mem::zeroed() };
        r.category = -4;
        r.orbit_id = own("99942");
        r.stage = own("output epoch propagation");
        r.epoch_mjd_tdb = 62240.5;
        r.event_epoch_mjd_tdb = 62240.125;
        r.body_origin = own("Earth");
        r.component = 3;
        r.periapsis_altitude_km = -412.5;
        r.code = sys::EMPYREAN_OD_DETAIL_ROW_PAST_STRUCK_COMPONENT as i32;
        let d = OdErrorDetail::from_ffi(&r).expect("a detail");
        assert_eq!(
            d,
            OdErrorDetail::RowPastStruckComponent {
                orbit_id: "99942".into(),
                stage: "output epoch propagation".into(),
                epoch_mjd_tdb: 62240.5,
                split_epoch_mjd_tdb: 62240.125,
                body_origin: "Earth".into(),
                component: 3,
                periapsis_altitude_km: -412.5,
            }
        );
        assert_eq!(d.variant_name(), "row_past_struck_component");
        assert_eq!(d.fields().len(), 7);
        // The line the CLI prints names the refusal and every field.
        let line = d.describe();
        for part in [
            "row_past_struck_component (",
            "orbit_id=99942",
            "stage=output epoch propagation",
            "component=3",
            "periapsis_altitude_km=-412.5",
            "body_origin=Earth",
        ] {
            assert!(line.contains(part), "{part} missing from {line}");
        }
        r.code = sys::EMPYREAN_OD_DETAIL_ROW_PAST_NOMINAL_IMPACT as i32;
        match OdErrorDetail::from_ffi(&r).unwrap() {
            OdErrorDetail::RowPastNominalImpact {
                impact_epoch_mjd_tdb,
                epoch_mjd_tdb,
                ..
            } => {
                assert_eq!(impact_epoch_mjd_tdb, 62240.125);
                assert_eq!(epoch_mjd_tdb, 62240.5);
            }
            other => panic!("{other:?}"),
        }
        r.code = sys::EMPYREAN_OD_DETAIL_ROW_BEFORE_NOMINAL_EGRESS as i32;
        assert_eq!(
            OdErrorDetail::from_ffi(&r).unwrap().variant_name(),
            "row_before_nominal_egress"
        );
        r.code = sys::EMPYREAN_OD_DETAIL_FLIGHT_ROW_UNRECOGNIZED as i32;
        r.message = own("an engine refusal");
        match OdErrorDetail::from_ffi(&r).unwrap() {
            OdErrorDetail::FlightRowUnrecognised { message, .. } => {
                assert_eq!(message, "an engine refusal")
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            ODError::from_code(sys::EMPYREAN_OD_ERROR_FLIGHT_ROW_REFUSED as i32),
            ODError::FlightRowRefused
        );
        for p in [r.orbit_id, r.stage, r.body_origin, r.message] {
            drop(unsafe { std::ffi::CString::from_raw(p) });
        }
    }
}
