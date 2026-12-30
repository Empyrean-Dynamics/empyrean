//! The parity manifest's published orbits, built into wrapper orbits.
//!
//! Included by the wrapper's parity test and the command line's, so the two
//! build a scenario's orbit by one function. Every scenario starts from an
//! object's own published solution: `input_cov_source` names it
//! (`sbdb:<orbit_id>`) and `input_cov` holds its state and full joint inline,
//! cometary elements in au and degrees with the time of perihelion as MJD
//! TDB, and the packed triangle in the same units, in the engine's axis
//! order. The orbit carries that joint as published, the joint quality the
//! manifest states (which empyrean-core's oracle checks against the engine's
//! own classification) and the published non-gravitational point values,
//! exactly as empyrean-core's `build_seeded_orbit` attaches them. No
//! covariance is made up here.

use empyrean::{
    AssertedSource, AxisLayout, CoordinateState, CovarianceKind, Epoch, Frame, JointFunctional,
    JointProvenance, JointQuality, Orbit, Origin, PackedJoint,
};
use serde::Deserialize;

/// The published solution's state and joint (the validation schema's
/// `InputCovariance`).
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seed {
    pub orbit_id: String,
    pub epoch_mjd_tdb: f64,
    pub elements: [f64; 6],
    pub layout_present: u32,
    pub width: u8,
    pub tri: Vec<f64>,
}

/// The joint quality the manifest states.
#[derive(Deserialize, Clone, Copy)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Quality {
    PositiveDefinite,
    PositiveSemidefinite { rank: u8, null_axes: u32 },
}

/// The fields of a scenario that say what its orbit starts from.
#[derive(Deserialize)]
pub struct Published {
    pub input_cov_source: String,
    pub input_cov: Seed,
    pub joint_quality: Quality,
    #[serde(default)]
    pub ic_a1: Option<f64>,
    #[serde(default)]
    pub ic_a2: Option<f64>,
    #[serde(default)]
    pub ic_a3: Option<f64>,
    #[serde(default)]
    pub ic_g_alpha: Option<f64>,
    #[serde(default)]
    pub ic_g_r0: Option<f64>,
    #[serde(default)]
    pub ic_g_m: Option<f64>,
    #[serde(default)]
    pub ic_g_n: Option<f64>,
    #[serde(default)]
    pub ic_g_k: Option<f64>,
}

impl Published {
    /// The published joint, as published.
    pub fn joint(&self) -> PackedJoint {
        let s = &self.input_cov;
        PackedJoint {
            layout: AxisLayout {
                present: s.layout_present,
                considered: 0,
                marginalized: 0,
            },
            width: s.width,
            tri: s.tri.clone(),
            kind: CovarianceKind::Linear,
            quality: match self.joint_quality {
                Quality::PositiveDefinite => JointQuality::PositiveDefinite,
                Quality::PositiveSemidefinite { rank, null_axes } => {
                    JointQuality::PositiveSemidefinite { rank, null_axes }
                }
            },
            functional: JointFunctional::State,
            provenance: JointProvenance::Asserted,
            asserted_source: Some(AssertedSource::SBDB),
            expansion_index: None,
        }
    }

    /// The scenario's orbit under the id `id`: the published state at the
    /// covariance epoch, the published joint, and the published
    /// non-gravitational point values, all eight or none.
    pub fn orbit(&self, id: &str) -> Orbit {
        let s = &self.input_cov;
        assert_eq!(
            self.input_cov_source,
            format!("sbdb:{}", s.orbit_id),
            "scenario {id}: input_cov_source does not name its seed"
        );
        let state = CoordinateState::cometary(
            Epoch::from_mjd_tdb(s.epoch_mjd_tdb),
            s.elements,
            Frame::EclipticJ2000,
            Origin::Sun,
        );
        let orbit = Orbit::new(state)
            .with_orbit_id(id)
            .with_object_id(id)
            .with_covariance(self.joint());
        let a = [self.ic_a1, self.ic_a2, self.ic_a3];
        let g = [
            self.ic_g_alpha,
            self.ic_g_r0,
            self.ic_g_m,
            self.ic_g_n,
            self.ic_g_k,
        ];
        match (a, g) {
            (
                [Some(a1), Some(a2), Some(a3)],
                [Some(alpha), Some(r0), Some(m), Some(n), Some(k)],
            ) => orbit
                .with_nongrav(a1, a2, a3)
                .with_g_function(alpha, r0, m, n, k),
            ([None, None, None], [None, None, None, None, None]) => orbit,
            _ => panic!(
                "scenario {id}: a scenario states all eight non-gravitational point values \
                 (ic_a1..3, ic_g_alpha, ic_g_r0, ic_g_m, ic_g_n, ic_g_k) or none"
            ),
        }
    }
}

/// The largest difference allowed between core's value and a channel's.
///
/// A sigma, a length in au, and the encounter's relative state (au and
/// au/day) are far below 1 in their own unit, so each is held to `rtol` of
/// its own size: a floor of 1 would allow a sigma of 1e-8 au to be wrong by
/// a hundred times itself. Every other field keeps
/// `atol + rtol * max(|core|, 1)`.
pub fn band(key: &str, core: f64, atol: f64, rtol: f64) -> f64 {
    let field = key.rsplit('/').next().unwrap_or(key);
    let own_size =
        field.starts_with("sigma_") || field.starts_with("relative_") || field.ends_with("_au");
    if own_size {
        rtol * core.abs()
    } else {
        atol + rtol * core.abs().max(1.0)
    }
}

/// How closely a channel agreed with the oracle: the largest difference seen,
/// as a fraction of the band the comparison allows
/// ([`band`], so at most 1 inside the tolerance), and
/// the largest epoch offset between paired events. Printed by each parity
/// test so a run states its margin, not only its verdict.
#[derive(Default)]
pub struct Agreement {
    values: usize,
    worst: f64,
    worst_key: String,
    worst_epoch_days: f64,
}

impl Agreement {
    /// Record one compared value (a pair with a null side is not a margin).
    pub fn value(&mut self, key: &str, core: Option<f64>, chan: Option<f64>, atol: f64, rtol: f64) {
        if let (Some(x), Some(y)) = (core, chan) {
            self.values += 1;
            let diff = (x - y).abs();
            let r = if diff == 0.0 {
                0.0
            } else {
                diff / band(key, x, atol, rtol)
            };
            if self.worst_key.is_empty() || r > self.worst {
                self.worst = r;
                self.worst_key = key.to_string();
            }
        }
    }

    /// Record one paired epoch.
    pub fn epoch(&mut self, core: Option<f64>, chan: Option<f64>) {
        if let (Some(a), Some(b)) = (core, chan) {
            self.worst_epoch_days = self.worst_epoch_days.max((a - b).abs());
        }
    }

    /// The one-line statement of the margin.
    pub fn line(&self, channel: &str, epoch_tol_days: f64) -> String {
        format!(
            "parity agreement ({channel}): {} values compared; worst |core - {channel}| / band \
             = {:.3e} at {}; worst epoch offset {:.3e} d (tolerance {epoch_tol_days} d)",
            self.values, self.worst, self.worst_key, self.worst_epoch_days
        )
    }
}
