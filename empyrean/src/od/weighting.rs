//! Per-observation weighting pipeline used by orbit determination.
//!
//! The default chain is the production hot path: the empyrean weighting, the
//! VFCC2017 scheme (Vereš, Farnocchia, Chesley & Chamberlin 2017) as the
//! paper states it with empyrean's stated-sigma rule for station 274 ahead of
//! it, and no layer added. It weights each optical row by its observation type,
//! station and catalogue, and ends with the paper's nightly law for CCD-class
//! rows (σ unchanged for a night of four rows or fewer, then
//! \\(\\sigma\\sqrt{N/4}\\)). Every row must state its observation type (ADES
//! `mode`): a row that states none is refused by name. Set `enabled = false`
//! for uniform 1″ weighting, pick a different preset, or add layers ahead of
//! the preset for custom pipelines.

/// How a weighting layer's `sigma` combines with a per-observation
/// reported `sigma`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SigmaPolicy {
    /// Default: preserves the reported per-obs σ as the source of
    /// truth; rule's σ used only when the observation has no
    /// reported value.
    #[default]
    DefaultOnly,
    /// `σ = max(reported, rule)`; rule acts as a noise floor.
    /// VFCC2017 production policy.
    Floor,
    /// `σ = rule`: the rule's σ replaces a reported one wholesale. Only for
    /// data whose stated σ values are known to be wrong.
    Replace,
}

/// Which matched rows a station rule's σ applies to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SigmaScope {
    /// Every matched row: the rule combines its σ with a stated σ under the
    /// [`SigmaPolicy`] and assigns its σ to a row that states none. The
    /// engine's default.
    #[default]
    EveryRow,
    /// Only rows that state a σ (both ADES `rmsRA` and `rmsDec`). A row that
    /// states none is not matched for σ: it falls through to the next rule,
    /// else to the default σ. Scale and error-law resolution are unaffected.
    StatedOnly,
}

impl SigmaScope {
    /// The C wire value.
    pub(crate) fn to_ffi(self) -> u8 {
        (match self {
            SigmaScope::EveryRow => empyrean_sys::EMPYREAN_SIGMA_SCOPE_EVERY_ROW,
            SigmaScope::StatedOnly => empyrean_sys::EMPYREAN_SIGMA_SCOPE_STATED_ONLY,
        }) as u8
    }
}

/// The law a nightly layer deweights a night by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NightlyScheme {
    /// The paper's law (Vereš, Farnocchia, Chesley & Chamberlin 2017): σ
    /// unchanged for a night of four rows or fewer, then
    /// \\(\\sigma\\sqrt{N/4}\\). The default.
    #[default]
    VFCC2017,
    /// The older full-batch law: \\(\\sigma\\sqrt{N}\\) for a night of
    /// \\(N\\) rows.
    FullBatch,
}

impl NightlyScheme {
    /// The C wire value.
    pub(crate) fn to_ffi(self) -> u8 {
        (match self {
            NightlyScheme::VFCC2017 => empyrean_sys::EMPYREAN_NIGHTLY_SCHEME_PAPER,
            NightlyScheme::FullBatch => empyrean_sys::EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH,
        }) as u8
    }
}

/// The observation-error **law**: the shape axis of the error model.
///
/// [`Gaussian`](Self::Gaussian) is the default, under which the fit is
/// bit-identical to the pre-noise-model engine: no iteratively-reweighted
/// least-squares pass runs and every per-row `robust_weight` is `1.0`.
/// [`StudentT`](Self::StudentT) is the heavy-tailed law fitted by
/// iteratively-reweighted least squares: a residual at squared distance
/// \\(\delta^2\\) carries robust weight \\(\nu/(\nu+\delta^2) \in (0,1]\\),
/// so a large residual is down-weighted rather than removed, and is best
/// paired with [`RejectionKind::Blunder`](super::rejection::RejectionKind::Blunder).
///
/// \\(\nu \le 2\\) has no finite variance and is refused by the engine at
/// the FFI boundary; a stray `nu` on [`Gaussian`](Self::Gaussian) is
/// likewise refused rather than dropped.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum NoiseModel {
    /// The classical Gaussian (normal) error law. Default.
    #[default]
    Gaussian,
    /// A Student-t error law with \\(\nu > 2\\) degrees of freedom.
    StudentT {
        /// Degrees of freedom \\(\nu > 2\\).
        nu: f64,
    },
    /// A per-station-night latent-scale mixture with \\(\nu > 2\\). Accepted
    /// by the config surface so the type is stable, but a fit configured
    /// with it is refused by the engine at fit time (its calibration is
    /// downstream work); use [`StudentT`](Self::StudentT) with the nightly
    /// de-weighting layer until then.
    NightScale {
        /// Degrees of freedom \\(\nu > 2\\).
        nu: f64,
    },
}

impl NoiseModel {
    /// Pack into the C-ABI tagged value. The Gaussian law carries no ν
    /// (0.0, which the engine reads as unset).
    pub(crate) fn to_ffi(self) -> empyrean_sys::EmpyreanNoiseModel {
        let (tag, nu) = match self {
            NoiseModel::Gaussian => (empyrean_sys::EMPYREAN_NOISE_MODEL_GAUSSIAN as u8, 0.0),
            NoiseModel::StudentT { nu } => (empyrean_sys::EMPYREAN_NOISE_MODEL_STUDENT_T as u8, nu),
            NoiseModel::NightScale { nu } => {
                (empyrean_sys::EMPYREAN_NOISE_MODEL_NIGHT_SCALE as u8, nu)
            }
        };
        empyrean_sys::EmpyreanNoiseModel { tag, nu }
    }
}

/// Which information matrix the fit inverts for the posterior covariance
/// under a non-Gaussian [`NoiseModel`]. Both reduce to the Gauss-Newton
/// normal matrix under [`NoiseModel::Gaussian`], so this only bites for a
/// heavy-tailed law.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CovarianceInformation {
    /// **Observed** information: the negative Hessian of the robust
    /// log-likelihood at the solution (Efron & Hinkley 1978); the default.
    /// Conditions on which rows this fit down-weighted; can be
    /// non-positive-definite, which the engine refuses by name.
    #[default]
    Observed,
    /// **Expected** (Fisher) information: a scalar multiple of the Gaussian
    /// normal matrix, always positive definite when that is, but blind to
    /// which rows were down-weighted.
    Expected,
}

impl CovarianceInformation {
    pub(super) fn to_ffi(self) -> u8 {
        match self {
            CovarianceInformation::Observed => {
                empyrean_sys::EMPYREAN_COVARIANCE_INFORMATION_OBSERVED as u8
            }
            CovarianceInformation::Expected => {
                empyrean_sys::EMPYREAN_COVARIANCE_INFORMATION_EXPECTED as u8
            }
        }
    }
}

/// One element of the weighting pipeline.
#[derive(Debug, Clone, PartialEq)]
pub enum WeightingLayer {
    /// Assign default sigma (and optional scale + time range) for a
    /// specific MPC observatory code.
    ObservatoryRule {
        /// MPC observatory code (e.g. "F51").
        obs_code: String,
        /// 1σ (RA·cos(δ), Dec) in arcseconds, or `None` for a rule that
        /// carries no σ of its own (a scale-only or law-only rule), which
        /// leaves the row's σ to the earlier rules, the preset or its stated
        /// value.
        sigma: Option<[f64; 2]>,
        /// Which matched rows the σ applies to. Default
        /// [`SigmaScope::EveryRow`]; [`SigmaScope::StatedOnly`] needs a σ.
        sigma_scope: SigmaScope,
        /// Start of the applicable time range, a scale-carrying input
        /// (converted to TDB at the FFI). `None` = unbounded.
        start_epoch: Option<crate::Epoch>,
        /// End of the applicable time range (converted to TDB at the FFI).
        /// `None` = unbounded.
        end_epoch: Option<crate::Epoch>,
        /// Scale factor on the final weight. Default 1.0.
        scale: f64,
        /// Per-station error **law**, or `None` to inherit the global
        /// [`WeightingConfig::noise_model`]. Resolved by first match on
        /// `obs_code` + time range, on a pass separate from σ resolution.
        noise_model: Option<NoiseModel>,
    },
    /// Down-weight correlated observations from the same observing
    /// night (same station within `max_gap_days`), by the paper's law.
    ///
    /// The VFCC2017 preset already ends with this layer, for CCD-class rows
    /// and a 0.5-day gap. A layer of this kind in
    /// [`WeightingConfig::additional_layers`] **takes the place of** the
    /// preset's, in gap and in scope; the two never both apply. At most one
    /// is accepted.
    NightlyDeweighting {
        /// Maximum gap (days) between observations to count as the
        /// same night. The preset's is 0.5.
        max_gap_days: f64,
        /// Which rows the layer batches and deweights: every optical row
        /// (the engine's default) or only the CCD-class rows, as the paper
        /// states its law and as the preset installs it.
        scope: NightlyScope,
        /// The law the layer deweights a night by. Default
        /// [`NightlyScheme::VFCC2017`], the paper's.
        scheme: NightlyScheme,
    },
}

/// Which rows a [`WeightingLayer::NightlyDeweighting`] layer batches and
/// deweights.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NightlyScope {
    /// Every optical row. The engine's default.
    #[default]
    EveryRow,
    /// The CCD-class rows: ADES `mode` `CCD`, `TDI` or `CMO`, whatever the
    /// station. A row of any other type, or of none, is neither counted in a
    /// batch nor deweighted. The scope of the VFCC2017 preset's own nightly
    /// layer.
    CcdRows,
}

impl NightlyScope {
    /// The C wire value.
    pub(crate) fn to_ffi(self) -> u8 {
        (match self {
            NightlyScope::EveryRow => empyrean_sys::EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW,
            NightlyScope::CcdRows => empyrean_sys::EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS,
        }) as u8
    }
}

/// Preset selector for [`WeightingConfig`]. Picking a preset seeds the
/// layer chain with curated layers; entries in
/// [`WeightingConfig::additional_layers`] are placed ahead of the
/// preset's rules (sigma resolution is first-match-wins, so they
/// override the preset for their stations).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightingPreset {
    /// No preset: only `additional_layers` apply.
    None,
    /// VFCC2017: the Vereš, Farnocchia, Chesley & Chamberlin (2017) scheme:
    /// its rules by observation type, station and catalogue, at floor-σ
    /// policy, ending with the paper's nightly law for CCD-class rows.
    /// The paper alone: a row of a station it does not list (the James Webb
    /// Space Telescope, station 274) is weighted at its satellite floor of
    /// 1.5 arcsec whatever σ it states. Request
    /// [`Empyrean`](Self::Empyrean) for the engine's default.
    VFCC2017,
    /// empyrean: the engine's default weighting. The VFCC2017 rules and
    /// nightly law with empyrean's stated-sigma rule for the James Webb Space
    /// Telescope (station 274, floor 0.010 arcsec) ahead of them. The
    /// default, with no layer added.
    #[default]
    Empyrean,
}

/// Observation weighting pipeline.
///
/// Default = `enabled` + [`WeightingPreset::Empyrean`] with no additional
/// layer: the preset is the production combination, nightly law included.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightingConfig {
    /// `true` → run weighting (default), `false` → uniform 1″.
    pub enabled: bool,
    /// Preset selector. Default [`WeightingPreset::Empyrean`].
    pub preset: WeightingPreset,
    /// Default 1σ (arcsec) when no rule applies. Used only when
    /// `preset = None`. Default 1.0.
    pub default_sigma_arcsec: f64,
    /// Sigma combination policy override. `None` = use the preset's policy.
    pub sigma_policy: Option<SigmaPolicy>,
    /// Layers placed ahead of the preset's chain, first-match-wins,
    /// so they override preset rules for their stations; the preset
    /// is the fallback.
    ///
    /// Empty by default: the presets already end with the paper's
    /// nightly law. A [`WeightingLayer::NightlyDeweighting`] entry here takes
    /// the place of the preset's own nightly layer, in gap and scope; two
    /// such entries are refused. A station rule alone leaves the preset's
    /// nightly law in place.
    pub additional_layers: Vec<WeightingLayer>,
    /// `true` (default) keeps the preset's own nightly layer; `false`
    /// removes it, so no night is deweighted unless
    /// [`additional_layers`](Self::additional_layers) adds a nightly layer
    /// (which `false` refuses: the two contradict). Refused with
    /// [`WeightingPreset::None`], which has no nightly layer to remove.
    pub preset_nightly: bool,
    /// The global observation-error **law** for every row a per-station
    /// [`WeightingLayer::ObservatoryRule`] does not override. Default
    /// [`NoiseModel::Gaussian`], under which the fit is bit-identical to the
    /// pre-noise-model engine.
    pub noise_model: NoiseModel,
    /// Which information matrix the fit inverts for the posterior covariance
    /// under a non-Gaussian [`noise_model`](Self::noise_model). Default
    /// [`CovarianceInformation::Observed`]; irrelevant under the Gaussian
    /// law.
    pub covariance_information: CovarianceInformation,
}

impl Default for WeightingConfig {
    fn default() -> Self {
        // The empyrean preset, nothing added: it ends with the paper's
        // nightly law for CCD-class rows, so a second layer would apply the
        // law twice (the engine refuses a chain that does).
        Self {
            enabled: true,
            preset: WeightingPreset::Empyrean,
            default_sigma_arcsec: 1.0,
            sigma_policy: None,
            additional_layers: Vec::new(),
            preset_nightly: true,
            noise_model: NoiseModel::Gaussian,
            covariance_information: CovarianceInformation::Observed,
        }
    }
}

/// Convert a [`WeightingLayer`] into its C-ABI tagged-union mirror.
///
/// `idx` is the layer's position in
/// [`WeightingConfig::additional_layers`], used to name the offending
/// layer in validation errors.
///
/// The `obs_code` is validated against the C-ABI field before packing:
/// codes longer than 4 bytes, non-ASCII codes, and codes containing
/// whitespace are rejected (station matching is exact and
/// case-sensitive engine-side; a silently truncated or trimmed code
/// would match the wrong station, or none).
pub(super) fn weighting_layer_to_ffi(
    idx: usize,
    layer: &WeightingLayer,
) -> crate::error::Result<empyrean_sys::EmpyreanWeightingLayer> {
    let mut ffi = empyrean_sys::EmpyreanWeightingLayer {
        kind: 0,
        obs_code: [0u8; 4],
        sigma_ra_arcsec: 0.0,
        sigma_dec_arcsec: 0.0,
        start_epoch_mjd_tdb: f64::NAN,
        end_epoch_mjd_tdb: f64::NAN,
        scale: 0.0,
        max_gap_days: 0.0,
        has_noise_model: 0,
        noise_model: NoiseModel::Gaussian.to_ffi(),
        nightly_scope: 0,
        sigma_scope: 0,
        nightly_scheme: 0,
    };
    match layer {
        WeightingLayer::ObservatoryRule {
            obs_code,
            sigma,
            sigma_scope,
            start_epoch,
            end_epoch,
            scale,
            noise_model,
        } => {
            let bytes = obs_code.as_bytes();
            if bytes.len() > 4 {
                return Err(crate::error::Error::invalid_input(format!(
                    "weighting.additional_layers[{idx}]: obs_code {obs_code:?} is longer than \
                     the 4-byte MPC station field; truncating would match the wrong station"
                )));
            }
            if obs_code.is_empty() {
                return Err(crate::error::Error::invalid_input(format!(
                    "weighting.additional_layers[{idx}]: ObservatoryRule has empty obs_code"
                )));
            }
            if !obs_code.chars().all(|ch| ch.is_ascii_graphic()) {
                return Err(crate::error::Error::invalid_input(format!(
                    "weighting.additional_layers[{idx}]: obs_code {obs_code:?} must be \
                     printable ASCII with no whitespace, MPC station matching is exact and \
                     case-sensitive"
                )));
            }
            ffi.kind = empyrean_sys::EMPYREAN_WEIGHTING_LAYER_OBSERVATORY_RULE as i32;
            for (i, &b) in bytes.iter().enumerate() {
                ffi.obs_code[i] = b;
            }
            // A rule without a σ is the NaN pair of the C ABI.
            let [sigma_ra, sigma_dec] = sigma.unwrap_or([f64::NAN, f64::NAN]);
            ffi.sigma_ra_arcsec = sigma_ra;
            ffi.sigma_dec_arcsec = sigma_dec;
            ffi.sigma_scope = sigma_scope.to_ffi();
            // Scale-carrying time range → TDB at the FFI; `None` stays
            // unbounded (NaN sentinel).
            ffi.start_epoch_mjd_tdb = start_epoch
                .as_ref()
                .map(|e| e.mjd_tdb())
                .transpose()?
                .unwrap_or(f64::NAN);
            ffi.end_epoch_mjd_tdb = end_epoch
                .as_ref()
                .map(|e| e.mjd_tdb())
                .transpose()?
                .unwrap_or(f64::NAN);
            ffi.scale = *scale;
            // Per-station error law: a presence flag guards it so a rule
            // that sets no law INHERITS the global one rather than forcing
            // Gaussian on its station.
            if let Some(nm) = noise_model {
                ffi.has_noise_model = 1;
                ffi.noise_model = nm.to_ffi();
            }
        }
        WeightingLayer::NightlyDeweighting {
            max_gap_days,
            scope,
            scheme,
        } => {
            ffi.kind = empyrean_sys::EMPYREAN_WEIGHTING_LAYER_NIGHTLY_DEWEIGHTING as i32;
            ffi.max_gap_days = *max_gap_days;
            ffi.nightly_scope = scope.to_ffi();
            ffi.nightly_scheme = scheme.to_ffi();
        }
    }
    Ok(ffi)
}

/// The published table a fit's weights came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightingTable {
    /// A chain the caller assembled, or the uniform weighting.
    Custom,
    /// The VFCC2017 rules as the paper states them.
    VFCC2017,
    /// The VFCC2017 rules with empyrean's stated-sigma rule for station 274
    /// ahead of them, at this revision of those rules.
    Empyrean {
        /// The revision of the empyrean station rules.
        revision: u32,
    },
}

impl WeightingTable {
    /// The stable name written to files: `custom`, `vfcc2017` or `empyrean`.
    pub fn name(&self) -> &'static str {
        match self {
            WeightingTable::Custom => "custom",
            WeightingTable::VFCC2017 => "vfcc2017",
            WeightingTable::Empyrean { .. } => "empyrean",
        }
    }
}

impl SigmaPolicy {
    /// The stable name written to files: `default_only`, `floor` or `replace`.
    pub fn name(&self) -> &'static str {
        match self {
            SigmaPolicy::DefaultOnly => "default_only",
            SigmaPolicy::Floor => "floor",
            SigmaPolicy::Replace => "replace",
        }
    }
}

impl NightlyScheme {
    /// The stable name written to files: `vfcc2017` or `full_batch`.
    pub fn name(&self) -> &'static str {
        match self {
            NightlyScheme::VFCC2017 => "vfcc2017",
            NightlyScheme::FullBatch => "full_batch",
        }
    }
}

impl NightlyScope {
    /// The stable name written to files: `every_row` or `ccd_rows`.
    pub fn name(&self) -> &'static str {
        match self {
            NightlyScope::EveryRow => "every_row",
            NightlyScope::CcdRows => "ccd_rows",
        }
    }
}

/// The nightly layer a fit was weighted with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NightlyUsed {
    /// The law the nights were deweighted by.
    pub scheme: NightlyScheme,
    /// The rows the layer batched and deweighted.
    pub scope: NightlyScope,
    /// The gap (days) that separated two nights.
    pub max_gap_days: f64,
}

/// What weighting a delivered fit used: the engine's record of the chain it
/// weighted by, read back from the fit and not from the request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightingUsed {
    /// The published table the station rules came from.
    pub table: WeightingTable,
    /// How a rule's σ combined with a stated one.
    pub sigma_policy: SigmaPolicy,
    /// The nightly layer, or `None` when the chain had none.
    pub nightly: Option<NightlyUsed>,
}

impl WeightingUsed {
    /// Read the record off a delivered C result. A code this build has no
    /// name for is an error, never a default.
    pub(crate) fn from_ffi(r: &empyrean_sys::EmpyreanODResult) -> crate::error::Result<Self> {
        use crate::error::Error;
        let table = match r.weighting_table as u32 {
            x if x == empyrean_sys::EMPYREAN_WEIGHTING_TABLE_CUSTOM => WeightingTable::Custom,
            x if x == empyrean_sys::EMPYREAN_WEIGHTING_TABLE_VFCC2017 => WeightingTable::VFCC2017,
            x if x == empyrean_sys::EMPYREAN_WEIGHTING_TABLE_EMPYREAN => {
                let revision = u32::try_from(r.weighting_table_revision).map_err(|_| {
                    Error::invalid_input(format!(
                        "C ABI returned the empyrean weighting table with revision {}",
                        r.weighting_table_revision
                    ))
                })?;
                WeightingTable::Empyrean { revision }
            }
            _ => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned an unknown weighting table code {}",
                    r.weighting_table
                )));
            }
        };
        let sigma_policy = match r.weighting_sigma_policy {
            x if x == empyrean_sys::EMPYREAN_SIGMA_POLICY_DEFAULT_ONLY as i32 => {
                SigmaPolicy::DefaultOnly
            }
            x if x == empyrean_sys::EMPYREAN_SIGMA_POLICY_FLOOR as i32 => SigmaPolicy::Floor,
            x if x == empyrean_sys::EMPYREAN_SIGMA_POLICY_REPLACE as i32 => SigmaPolicy::Replace,
            other => {
                return Err(Error::invalid_input(format!(
                    "C ABI returned an unknown weighting sigma policy code {other}"
                )));
            }
        };
        let nightly = if r.weighting_nightly_scheme < 0 {
            None
        } else {
            let scheme = match r.weighting_nightly_scheme as u32 {
                x if x == empyrean_sys::EMPYREAN_NIGHTLY_SCHEME_PAPER => NightlyScheme::VFCC2017,
                x if x == empyrean_sys::EMPYREAN_NIGHTLY_SCHEME_FULL_BATCH => {
                    NightlyScheme::FullBatch
                }
                _ => {
                    return Err(Error::invalid_input(format!(
                        "C ABI returned an unknown nightly scheme code {}",
                        r.weighting_nightly_scheme
                    )));
                }
            };
            let scope = match r.weighting_nightly_scope as u32 {
                x if x == empyrean_sys::EMPYREAN_NIGHTLY_SCOPE_EVERY_ROW => NightlyScope::EveryRow,
                x if x == empyrean_sys::EMPYREAN_NIGHTLY_SCOPE_CCD_ROWS => NightlyScope::CcdRows,
                _ => {
                    return Err(Error::invalid_input(format!(
                        "C ABI returned an unknown nightly scope code {}",
                        r.weighting_nightly_scope
                    )));
                }
            };
            Some(NightlyUsed {
                scheme,
                scope,
                max_gap_days: r.weighting_nightly_gap_days,
            })
        };
        Ok(Self {
            table,
            sigma_policy,
            nightly,
        })
    }
}

#[cfg(test)]
mod weighting_default_tests {
    use super::{WeightingConfig, WeightingPreset};

    /// The wrapper's OD weighting default mirrors the production default the C
    /// surface reports: the empyrean preset with no layer added, enabled, a
    /// 1″ fallback σ.
    ///
    /// The wrapper has no engine access, so this is a wrapper-vs-C comparison
    /// rather than wrapper-vs-engine: it pins the wrapper-side default against
    /// the same production default the C ruling test pins engine-side (that
    /// test compares the C preset default against
    /// `empyrean_core::determination::WeightingConfig::default()`). The two
    /// must agree, or `determine()` diverges from the direct-engine path on
    /// same-night / same-station observation clusters.
    #[test]
    fn the_default_weighting_mirrors_the_production_default() {
        let d = WeightingConfig::default();
        assert!(d.enabled, "weighting is on by default");
        assert_eq!(d.preset, WeightingPreset::Empyrean);
        assert_eq!(d.default_sigma_arcsec, 1.0);
        assert!(
            d.additional_layers.is_empty(),
            "the preset ends with the paper's nightly law: no layer is added \
             on top, which would apply it twice"
        );
    }
}

#[cfg(test)]
mod noise_model_tests {
    use super::*;

    #[test]
    fn noise_model_packs_tag_and_nu() {
        let g = NoiseModel::Gaussian.to_ffi();
        assert_eq!(g.tag as u32, empyrean_sys::EMPYREAN_NOISE_MODEL_GAUSSIAN);
        assert_eq!(g.nu, 0.0, "the Gaussian law carries no nu");

        let t = NoiseModel::StudentT { nu: 4.0 }.to_ffi();
        assert_eq!(t.tag as u32, empyrean_sys::EMPYREAN_NOISE_MODEL_STUDENT_T);
        assert_eq!(t.nu, 4.0);

        let n = NoiseModel::NightScale { nu: 6.0 }.to_ffi();
        assert_eq!(n.tag as u32, empyrean_sys::EMPYREAN_NOISE_MODEL_NIGHT_SCALE);
        assert_eq!(n.nu, 6.0);
    }

    #[test]
    fn covariance_information_packs_its_selector() {
        assert_eq!(
            CovarianceInformation::Observed.to_ffi() as u32,
            empyrean_sys::EMPYREAN_COVARIANCE_INFORMATION_OBSERVED
        );
        assert_eq!(
            CovarianceInformation::Expected.to_ffi() as u32,
            empyrean_sys::EMPYREAN_COVARIANCE_INFORMATION_EXPECTED
        );
    }

    #[test]
    fn a_law_only_station_rule_sets_the_presence_flag() {
        let layer = WeightingLayer::ObservatoryRule {
            obs_code: "F51".to_string(),
            sigma: Some([0.2, 0.2]),
            sigma_scope: SigmaScope::EveryRow,
            start_epoch: None,
            end_epoch: None,
            scale: 1.0,
            noise_model: Some(NoiseModel::StudentT { nu: 4.0 }),
        };
        let ffi = weighting_layer_to_ffi(0, &layer).unwrap();
        assert_eq!(ffi.has_noise_model, 1);
        assert_eq!(
            ffi.noise_model.tag as u32,
            empyrean_sys::EMPYREAN_NOISE_MODEL_STUDENT_T
        );
        assert_eq!(ffi.noise_model.nu, 4.0);

        // A rule with no per-station law inherits the global one: the
        // presence flag stays 0 rather than forcing Gaussian.
        let inherit = WeightingLayer::ObservatoryRule {
            obs_code: "F51".to_string(),
            sigma: Some([0.2, 0.2]),
            sigma_scope: SigmaScope::EveryRow,
            start_epoch: None,
            end_epoch: None,
            scale: 1.0,
            noise_model: None,
        };
        assert_eq!(
            weighting_layer_to_ffi(0, &inherit).unwrap().has_noise_model,
            0
        );
    }
}
