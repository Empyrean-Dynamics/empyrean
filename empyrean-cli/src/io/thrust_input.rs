//! Continuous-thrust input for the `propagate`, `determine` and `refine`
//! commands (`--thrust-arcs`), and the solved record a fit writes with
//! `--thrust-output`, in the same format.
//!
//! Parses a JSON thrust file into the wrapper's [`empyrean::ThrustParams`]
//! so finite-burn / low-thrust arcs can be attached to the propagated
//! orbits. The arc times are stated with their scale (`start_mjd`,
//! `end_mjd`, `scale`); the remaining fields (`thrust_n`, `mass_kg`,
//! `isp_s`, `steering`, `sharpness`, `central_body`, plus
//! `dv_corrections`) match the engine surface one-for-one.
//!
//! JSON schema (one file describes one [`empyrean::ThrustParams`], applied
//! to every orbit in the batch):
//!
//! ```json
//! {
//!   "arcs": [
//!     {
//!       "start_mjd":    59000.0,
//!       "end_mjd":      59010.0,
//!       "scale":        "tdb",
//!       "thrust_n":     1000.0,
//!       "mass_kg":      1000.0,
//!       "isp_s":        3000.0,
//!       "steering":     { "type": "constant_rtn", "alpha_rad": 0.1, "beta_rad": 0.2 },
//!       "sharpness":    100.0,
//!       "central_body": 10
//!     }
//!   ],
//!   "dv_corrections": [[0.0, 0.0, 0.0]],
//!   "dv_frame": "ecliptic_j2000"
//! }
//! ```
//!
//! - `scale` is required and is `"utc"` or `"tdb"`: an MJD carries no
//!   scale, so it is stated rather than assumed. `start_mjd` / `end_mjd`
//!   are then converted to TDB once at the FFI boundary.
//! - `isp_s` is optional (omit or `null` = constant mass; `Some` depletes
//!   mass at \\( \dot m = F/(I_{sp}\,g_0) \\)).
//! - `central_body` is a NAIF integer body code (10 = Sun, 399 = Earth,
//!   301 = Moon, …); it is the RTN / velocity-tangent frame reference.
//! - `steering.type` is one of `constant_rtn` (with `alpha_rad`,
//!   `beta_rad`), `velocity_tangent`, or `inertial_fixed` (with
//!   `direction` and `frame`).
//! - `frame` of an `inertial_fixed` arc and `dv_frame` of the file are
//!   `"icrf"` or `"ecliptic_j2000"`. They are required, with no default:
//!   the same components point two ways in the two frames. A file written
//!   before frames were stated (an `inertial_fixed` arc without `frame`, or
//!   `dv_corrections` without `dv_frame`) is refused with this instruction.
//! - `dv_corrections` is positional with `arcs`. A per-correction burn
//!   prior rides the orbit's packed joint (its thrust axes) now, not a
//!   separate `correction_covariances` carrier; that removed field is
//!   refused by name if a stale file still carries it, never silently
//!   dropped.

use std::path::Path;

use anyhow::{Context, Result, bail};
use empyrean::{Epoch, Frame, Origin, SteeringLaw, ThrustArc, ThrustParams, TimeScale};
use serde::Deserialize;

/// One steering law, tagged by `type`. Field names match the engine
/// (`alpha_rad`, `beta_rad`, `direction`).
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SteeringLawJson {
    /// Constant RTN angles relative to the arc's central body.
    ConstantRtn { alpha_rad: f64, beta_rad: f64 },
    /// Thrust aligned with the velocity vector relative to the central body.
    VelocityTangent,
    /// Fixed direction in the inertial frame (normalized by the engine),
    /// stated in `frame`. `frame` is parsed as an option only so that its
    /// absence is refused with the instruction to state it.
    InertialFixed {
        direction: [f64; 3],
        #[serde(default)]
        frame: Option<String>,
    },
}

/// The frame a thrust file states a direction or its corrections in.
fn thrust_frame(text: &str, what: &str) -> Result<Frame> {
    match text.to_ascii_lowercase().replace('-', "_").as_str() {
        "icrf" => Ok(Frame::ICRF),
        "ecliptic_j2000" | "eclipticj2000" => Ok(Frame::EclipticJ2000),
        other => bail!(
            "thrust file {what} {other:?} is not a frame a thrust record can be stated in; \
             use \"icrf\" or \"ecliptic_j2000\""
        ),
    }
}

impl SteeringLawJson {
    fn into_law(self, arc: usize) -> Result<SteeringLaw> {
        Ok(match self {
            SteeringLawJson::ConstantRtn {
                alpha_rad,
                beta_rad,
            } => SteeringLaw::ConstantRTN {
                alpha_rad,
                beta_rad,
            },
            SteeringLawJson::VelocityTangent => SteeringLaw::VelocityTangent,
            SteeringLawJson::InertialFixed { direction, frame } => {
                let Some(frame) = frame else {
                    bail!(
                        "thrust arc {arc}: an inertial_fixed direction has no \"frame\". A file \
                         written before frames were stated is read in no frame: add \
                         \"frame\": \"icrf\" or \"frame\": \"ecliptic_j2000\" to its steering \
                         (the frame the direction was written in)"
                    );
                };
                SteeringLaw::InertialFixed {
                    direction,
                    frame: thrust_frame(&frame, &format!("arc {arc} frame"))?,
                }
            }
        })
    }
}

/// One continuous-thrust arc. `isp_s` is optional (constant mass when
/// absent); every other field is required, matching the engine, so a
/// missing value surfaces loudly rather than defaulting silently.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ThrustArcJson {
    start_mjd: f64,
    end_mjd: f64,
    /// Time scale of `start_mjd` / `end_mjd`: `"utc"` or `"tdb"`.
    /// Required. An MJD carries no scale, so it is stated here rather than
    /// assumed, and an old file without it is refused instead of being
    /// silently read as TDB.
    scale: String,
    thrust_n: f64,
    mass_kg: f64,
    /// Specific impulse (seconds). Omit or `null` = constant mass.
    #[serde(default)]
    isp_s: Option<f64>,
    steering: SteeringLawJson,
    sharpness: f64,
    /// NAIF integer body code for the RTN / velocity-tangent reference.
    central_body: i32,
}

impl ThrustArcJson {
    fn into_arc(self, index: usize) -> Result<ThrustArc> {
        let central_body = Origin::from_naif_id(self.central_body).ok_or_else(|| {
            anyhow::anyhow!(
                "thrust arc central_body = {} is not a supported NAIF body code \
                 (expected e.g. 10 = Sun, 399 = Earth, 301 = Moon)",
                self.central_body
            )
        })?;
        let scale: TimeScale = TimeScale::from_str(&self.scale)
            .map_err(|e| anyhow::anyhow!("thrust arc scale: {e}"))?;
        Ok(ThrustArc::new(
            Epoch::new(self.start_mjd, scale),
            Epoch::new(self.end_mjd, scale),
            self.thrust_n,
            self.mass_kg,
            self.sharpness,
            self.steering.into_law(index)?,
            central_body,
        )
        .with_isp(self.isp_s))
    }
}

/// Top-level thrust file: arcs plus optional Δv targeting corrections and
/// their covariances.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ThrustParamsJson {
    arcs: Vec<ThrustArcJson>,
    /// Per-arc Δv corrections (au/day), positional with `arcs`.
    #[serde(default)]
    dv_corrections: Vec<[f64; 3]>,
    /// The frame `dv_corrections` are stated in: `"icrf"` or
    /// `"ecliptic_j2000"`. Required beside any correction.
    #[serde(default)]
    dv_frame: Option<String>,
}

/// Load a thrust file and convert it into the wrapper's
/// [`empyrean::ThrustParams`].
///
/// A per-correction burn prior now rides the orbit's packed joint (its
/// thrust axes), not a separate `correction_covariances` carrier; a stale
/// file still naming that removed field is refused by name
/// (`deny_unknown_fields`), never silently dropped. The `dv_corrections`
/// length contract is enforced by the engine at propagation time and
/// surfaces as a propagation error, never repaired here.
pub fn load_thrust_params(path: &Path) -> Result<ThrustParams> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read thrust file {}", path.display()))?;
    let parsed: ThrustParamsJson = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse thrust JSON {}", path.display()))?;

    if parsed.arcs.is_empty() {
        bail!(
            "thrust file {} contains no arcs; remove --thrust-arcs for a \
             pure gravity + non-grav propagation",
            path.display()
        );
    }

    let arcs = parsed
        .arcs
        .into_iter()
        .enumerate()
        .map(|(i, a)| a.into_arc(i))
        .collect::<Result<Vec<_>>>()?;

    let mut params = ThrustParams::new(arcs).with_dv_corrections(parsed.dv_corrections);
    match parsed.dv_frame {
        Some(f) => params = params.with_dv_frame(thrust_frame(&f, "dv_frame")?),
        None if !params.dv_corrections.is_empty() => bail!(
            "thrust file {} states dv_corrections with no \"dv_frame\". A file written before \
             frames were stated is read in no frame: add \"dv_frame\": \"icrf\" or \
             \"dv_frame\": \"ecliptic_j2000\" (the frame the corrections were solved or \
             chosen in)",
            path.display()
        ),
        None => {}
    }
    Ok(params)
}

/// A frame as the thrust file spells it.
fn frame_text(frame: Frame, what: &str) -> Result<&'static str> {
    match frame {
        Frame::ICRF => Ok("icrf"),
        Frame::EclipticJ2000 => Ok("ecliptic_j2000"),
        other => bail!(
            "{what} is stated in {other}, which a thrust file cannot hold; a thrust record is \
             stated in \"icrf\" or \"ecliptic_j2000\""
        ),
    }
}

/// A thrust record as the JSON document [`load_thrust_params`] reads: the
/// same keys, the arc times in the scale they were stated in, every float in
/// the shortest text that reads back as the same bits, so a record written
/// and read again is the record.
pub fn thrust_params_json(params: &ThrustParams) -> Result<serde_json::Value> {
    use serde_json::{Value, json};
    let mut arcs = Vec::with_capacity(params.arcs.len());
    for (i, arc) in params.arcs.iter().enumerate() {
        let steering = match &arc.steering {
            SteeringLaw::ConstantRTN {
                alpha_rad,
                beta_rad,
            } => json!({ "type": "constant_rtn", "alpha_rad": alpha_rad, "beta_rad": beta_rad }),
            SteeringLaw::VelocityTangent => json!({ "type": "velocity_tangent" }),
            SteeringLaw::InertialFixed { direction, frame } => json!({
                "type": "inertial_fixed",
                "direction": direction,
                "frame": frame_text(*frame, &format!("arc {i} direction"))?,
            }),
        };
        let scale = |e: &Epoch| match e.scale() {
            TimeScale::UTC => "utc",
            TimeScale::TDB => "tdb",
        };
        if scale(&arc.start) != scale(&arc.end) {
            bail!("thrust arc {i} states its start and end in different time scales");
        }
        let mut a = json!({
            "start_mjd": arc.start.mjd(),
            "end_mjd": arc.end.mjd(),
            "scale": scale(&arc.start),
            "thrust_n": arc.thrust_n,
            "mass_kg": arc.mass_kg,
            "steering": steering,
            "sharpness": arc.sharpness,
            "central_body": arc.central_body.naif_id(),
        });
        if let Some(isp) = arc.isp_s {
            a["isp_s"] = json!(isp);
        }
        arcs.push(a);
    }
    let mut out = json!({ "arcs": arcs });
    if !params.dv_corrections.is_empty() {
        out["dv_corrections"] = json!(params.dv_corrections);
    }
    if let Some(frame) = params.dv_frame {
        out["dv_frame"] = Value::String(frame_text(frame, "dv_frame")?.to_string());
    }
    Ok(out)
}

/// Write a thrust record to `path` in the format [`load_thrust_params`] reads.
pub fn write_thrust_params(path: &Path, params: &ThrustParams) -> Result<()> {
    let value = thrust_params_json(params)?;
    let mut text = serde_json::to_string_pretty(&value)
        .with_context(|| format!("failed to render the thrust record for {}", path.display()))?;
    text.push('\n');
    std::fs::write(path, text)
        .with_context(|| format!("failed to write thrust file {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> Result<ThrustParams> {
        use std::sync::atomic::{AtomicU64, Ordering};
        // Unique per call so parallel tests never share a temp file.
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "empyrean_cli_thrust_test_{}_{}.json",
            std::process::id(),
            n
        ));
        std::fs::write(&path, json).unwrap();
        let out = load_thrust_params(&path);
        let _ = std::fs::remove_file(&path);
        out
    }

    #[test]
    fn parses_full_constant_rtn_arc_with_corrections() {
        let json = r#"{
            "arcs": [{
                "start_mjd": 59000.0,
                "end_mjd": 59010.0,
                "scale": "tdb",
                "thrust_n": 1000.0,
                "mass_kg": 1000.0,
                "isp_s": 3000.0,
                "steering": {"type": "constant_rtn", "alpha_rad": 0.1, "beta_rad": 0.2},
                "sharpness": 100.0,
                "central_body": 10
            }],
            "dv_corrections": [[1e-6, 2e-6, 3e-6]],
            "dv_frame": "ecliptic_j2000"
        }"#;
        let tp = parse(json).expect("parse");
        assert_eq!(tp.dv_frame, Some(Frame::EclipticJ2000));
        assert_eq!(tp.arcs.len(), 1);
        let arc = &tp.arcs[0];
        assert_eq!(arc.start.mjd(), 59000.0);
        assert_eq!(arc.start.scale(), TimeScale::TDB);
        assert_eq!(arc.end.mjd(), 59010.0);
        assert_eq!(arc.end.scale(), TimeScale::TDB);
        assert_eq!(arc.thrust_n, 1000.0);
        assert_eq!(arc.mass_kg, 1000.0);
        assert_eq!(arc.isp_s, Some(3000.0));
        assert_eq!(arc.sharpness, 100.0);
        assert_eq!(arc.central_body, Origin::SUN);
        assert_eq!(
            arc.steering,
            SteeringLaw::ConstantRTN {
                alpha_rad: 0.1,
                beta_rad: 0.2
            }
        );
        assert_eq!(tp.dv_corrections, vec![[1e-6, 2e-6, 3e-6]]);
    }

    #[test]
    fn rejects_removed_correction_covariances_field() {
        // The per-correction burn prior rides the orbit's packed joint now,
        // so a thrust file still carrying the removed `correction_covariances`
        // field must be refused by name, never silently dropped.
        let json = r#"{
            "arcs": [{
                "start_mjd": 59000.0,
                "end_mjd": 59010.0,
                "scale": "tdb",
                "thrust_n": 1000.0,
                "mass_kg": 1000.0,
                "steering": {"type": "velocity_tangent"},
                "sharpness": 50.0,
                "central_body": 10
            }],
            "dv_corrections": [[0.0, 0.0, 0.0]],
            "dv_frame": "icrf",
            "correction_covariances": [[[1e-20, 0, 0], [0, 1e-20, 0], [0, 0, 1e-20]]]
        }"#;
        let err = parse(json).expect_err("removed field must be refused");
        assert!(
            err.to_string().contains("correction_covariances")
                || err.to_string().contains("parse")
                || err.to_string().contains("unknown"),
            "error must name the removed field: {err}"
        );
    }

    #[test]
    fn isp_omitted_is_constant_mass() {
        let json = r#"{
            "arcs": [{
                "start_mjd": 59000.0,
                "end_mjd": 59010.0,
                "scale": "tdb",
                "thrust_n": 1.0,
                "mass_kg": 500.0,
                "steering": {"type": "velocity_tangent"},
                "sharpness": 50.0,
                "central_body": 399
            }]
        }"#;
        let tp = parse(json).expect("parse");
        assert_eq!(tp.arcs[0].isp_s, None);
        assert_eq!(tp.arcs[0].steering, SteeringLaw::VelocityTangent);
        assert_eq!(tp.arcs[0].central_body, Origin::EARTH);
        // A missing dv_corrections array defaults to empty.
        assert!(tp.dv_corrections.is_empty());
    }

    #[test]
    fn parses_inertial_fixed_direction() {
        let json = r#"{
            "arcs": [{
                "start_mjd": 59000.0,
                "end_mjd": 59010.0,
                "scale": "tdb",
                "thrust_n": 1.0,
                "mass_kg": 500.0,
                "steering": {"type": "inertial_fixed", "direction": [1.0, 0.0, 0.0], "frame": "icrf"},
                "sharpness": 50.0,
                "central_body": 10
            }]
        }"#;
        let tp = parse(json).expect("parse");
        assert_eq!(
            tp.arcs[0].steering,
            SteeringLaw::InertialFixed {
                direction: [1.0, 0.0, 0.0],
                frame: Frame::ICRF
            }
        );
    }

    /// A file written before frames were stated is refused with the way to
    /// state them, never read in a default frame.
    #[test]
    fn a_direction_or_a_correction_without_its_frame_is_refused_with_the_fix() {
        let direction = r#"{
            "arcs": [{
                "start_mjd": 59000.0, "end_mjd": 59010.0, "scale": "tdb",
                "thrust_n": 1.0, "mass_kg": 500.0,
                "steering": {"type": "inertial_fixed", "direction": [1.0, 0.0, 0.0]},
                "sharpness": 50.0, "central_body": 10
            }]
        }"#;
        let err = parse(direction).expect_err("no frame").to_string();
        assert!(
            err.contains("\"frame\"") && err.contains("ecliptic_j2000"),
            "{err}"
        );
        let corrections = r#"{
            "arcs": [{
                "start_mjd": 59000.0, "end_mjd": 59010.0, "scale": "tdb",
                "thrust_n": 1.0, "mass_kg": 500.0,
                "steering": {"type": "velocity_tangent"},
                "sharpness": 50.0, "central_body": 10
            }],
            "dv_corrections": [[1e-6, 0.0, 0.0]]
        }"#;
        let err = parse(corrections).expect_err("no dv_frame").to_string();
        assert!(
            err.contains("\"dv_frame\"") && err.contains("icrf"),
            "{err}"
        );
        // A frame that is not one is refused by name, not read as another.
        let bad = corrections.replace(
            "\"dv_corrections\": [[1e-6, 0.0, 0.0]]",
            "\"dv_corrections\": [[1e-6, 0.0, 0.0]], \"dv_frame\": \"galactic\"",
        );
        let err = parse(&bad).expect_err("galactic").to_string();
        assert!(err.contains("galactic") && err.contains("icrf"), "{err}");
    }

    #[test]
    fn rejects_unknown_naif_central_body() {
        // Planet body-center 599 (Jupiter) is not a supported Origin:
        // must surface loudly, not silently fall back to a default body.
        let json = r#"{
            "arcs": [{
                "start_mjd": 59000.0,
                "end_mjd": 59010.0,
                "scale": "tdb",
                "thrust_n": 1.0,
                "mass_kg": 500.0,
                "steering": {"type": "velocity_tangent"},
                "sharpness": 50.0,
                "central_body": 599
            }]
        }"#;
        let err = parse(json).expect_err("unsupported NAIF id must error");
        assert!(
            err.to_string().contains("599"),
            "error must echo the bad NAIF id: {err}"
        );
    }

    #[test]
    fn rejects_empty_arcs() {
        let json = r#"{ "arcs": [] }"#;
        let err = parse(json).expect_err("empty arcs must error");
        assert!(
            err.to_string().contains("no arcs"),
            "error must explain the empty-arcs rejection: {err}"
        );
    }

    #[test]
    fn rejects_unknown_field() {
        // A typo'd field name must surface loudly (deny_unknown_fields),
        // never be silently ignored.
        let json = r#"{
            "arcs": [{
                "start_mjd": 59000.0,
                "end_mjd": 59010.0,
                "scale": "tdb",
                "thrust_n": 1.0,
                "mass_kg": 500.0,
                "steering": {"type": "velocity_tangent"},
                "sharpness": 50.0,
                "central_body": 10,
                "thrust_newtons": 999.0
            }]
        }"#;
        let err = parse(json).expect_err("unknown field must error");
        assert!(
            err.to_string().contains("parse")
                || err.to_string().contains("thrust_newtons")
                || err.to_string().contains("unknown"),
            "error should surface the unknown field: {err}"
        );
    }

    #[test]
    fn utc_scale_arc_carries_utc() {
        // A UTC-scale arc keeps its scale on the typed epoch; the wrapper
        // converts to TDB only at the FFI boundary.
        let json = r#"{
            "arcs": [{
                "start_mjd": 60000.0,
                "end_mjd": 60001.0,
                "scale": "utc",
                "thrust_n": 1.0,
                "mass_kg": 500.0,
                "steering": {"type": "velocity_tangent"},
                "sharpness": 50.0,
                "central_body": 10
            }]
        }"#;
        let tp = parse(json).expect("parse");
        assert_eq!(tp.arcs[0].start.scale(), TimeScale::UTC);
        assert_eq!(tp.arcs[0].start.mjd(), 60000.0);
        assert_eq!(tp.arcs[0].end.scale(), TimeScale::UTC);
    }

    #[test]
    fn missing_scale_is_refused() {
        // No `scale` key: an MJD carries no scale, so the file is refused
        // rather than silently reinterpreted as TDB.
        let json = r#"{
            "arcs": [{
                "start_mjd": 59000.0,
                "end_mjd": 59010.0,
                "thrust_n": 1.0,
                "mass_kg": 500.0,
                "steering": {"type": "velocity_tangent"},
                "sharpness": 50.0,
                "central_body": 10
            }]
        }"#;
        let err = parse(json).expect_err("missing scale must be refused");
        assert!(
            err.to_string().contains("scale")
                || err.to_string().contains("parse")
                || err.to_string().contains("missing"),
            "error should name the missing scale: {err}"
        );
    }
}
