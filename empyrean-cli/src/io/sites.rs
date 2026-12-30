//! The sites file of `empyrean visibility`: a JSON list of observatories,
//! each with the fields of the library's `ObservatoryConfig`, named as
//! `empyrean.ObservatoryConfig` names them.
//!
//! A site that has an unknown field, lacks a required one or states one out
//! of range is refused with the site and the field, before the engine is
//! touched. A field the library has a default for may be left out, and then
//! the library's default stands; none is stated here.

use std::path::Path;

use anyhow::{Context, Result, bail};
use empyrean::{Epoch, ObservatoryConfig, TimeScale, TwilightThresholds};
use serde_json::{Map, Value};

/// Every field a site may carry, in the order the library declares them.
const FIELDS: [&str; 11] = [
    "obs_code",
    "sigma_arcsec",
    "max_apparent_mag",
    "min_elongation_deg",
    "min_elevation_deg",
    "max_sun_altitude_deg",
    "sunset_sun_altitude_deg",
    "civil_twilight_sun_altitude_deg",
    "nautical_twilight_sun_altitude_deg",
    "astronomical_twilight_sun_altitude_deg",
    "explicit_anchor_utc",
];

const TWILIGHT: [&str; 4] = [
    "sunset_sun_altitude_deg",
    "civil_twilight_sun_altitude_deg",
    "nautical_twilight_sun_altitude_deg",
    "astronomical_twilight_sun_altitude_deg",
];

/// Read the sites file: a JSON list of sites, at least one.
pub fn read_sites(path: &Path) -> Result<Vec<ObservatoryConfig>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("--sites: failed to read {}", path.display()))?;
    parse_sites(&text).with_context(|| format!("--sites {}", path.display()))
}

pub fn parse_sites(text: &str) -> Result<Vec<ObservatoryConfig>> {
    let value: Value = serde_json::from_str(text).context("the file is not valid JSON")?;
    let Value::Array(entries) = value else {
        bail!("the file must be a JSON list of sites, each an object with an obs_code");
    };
    if entries.is_empty() {
        bail!("the file lists no site; a visibility survey needs at least one");
    }
    entries
        .iter()
        .enumerate()
        .map(|(i, entry)| site(i, entry))
        .collect()
}

/// How a refusal names a site: its code when it has one, else its place.
fn label(i: usize, entry: &Value) -> String {
    match entry.get("obs_code").and_then(Value::as_str) {
        Some(code) if !code.is_empty() => format!("site {code:?} (entry {i})"),
        _ => format!("site entry {i}"),
    }
}

fn site(i: usize, entry: &Value) -> Result<ObservatoryConfig> {
    let who = label(i, entry);
    let Value::Object(fields) = entry else {
        bail!("{who}: a site must be a JSON object");
    };
    for name in fields.keys() {
        if !FIELDS.contains(&name.as_str()) {
            bail!(
                "{who}: unknown field {name:?}; the fields of a site are {}",
                FIELDS.join(", ")
            );
        }
    }
    let number = |name: &str, low: f64, high: f64, what: &str| -> Result<Option<f64>> {
        let Some(v) = fields.get(name) else {
            return Ok(None);
        };
        let x = v
            .as_f64()
            .filter(|x| x.is_finite())
            .with_context(|| format!("{who}: field {name:?} must be a finite number, got {v}"))?;
        if !(low..=high).contains(&x) {
            bail!("{who}: field {name:?} is {x}, out of range: {what}");
        }
        Ok(Some(x))
    };
    let required = |name: &str, low: f64, high: f64, what: &str| -> Result<f64> {
        number(name, low, high, what)?.with_context(|| format!("{who}: field {name:?} is missing"))
    };

    let obs_code = match fields.get("obs_code") {
        Some(Value::String(code)) if !code.is_empty() => code.clone(),
        Some(other) => bail!("{who}: field \"obs_code\" must be a non-empty string, got {other}"),
        None => bail!("{who}: field \"obs_code\" is missing"),
    };
    let sigma_arcsec = sigma(&who, fields)?;
    let max_apparent_mag = required(
        "max_apparent_mag",
        f64::MIN,
        f64::MAX,
        "any finite magnitude is allowed",
    )?;
    let min_elongation_deg = required(
        "min_elongation_deg",
        0.0,
        180.0,
        "a solar elongation is between 0 and 180 degrees",
    )?;
    let min_elevation_deg = number(
        "min_elevation_deg",
        -90.0,
        90.0,
        "an elevation is between -90 and 90 degrees",
    )?;
    let max_sun_altitude_deg = number(
        "max_sun_altitude_deg",
        -90.0,
        f64::MAX,
        "a solar altitude is at least -90 degrees (above 90 the darkness gate is off)",
    )?;
    let mut twilight = Vec::new();
    for name in TWILIGHT {
        twilight.push(number(
            name,
            -90.0,
            90.0,
            "a solar altitude is between -90 and 90 degrees",
        )?);
    }
    let twilight_thresholds = match twilight.iter().filter(|t| t.is_some()).count() {
        0 => None,
        4 => Some(TwilightThresholds {
            sunset_sun_altitude_deg: twilight[0].expect("counted"),
            civil_twilight_sun_altitude_deg: twilight[1].expect("counted"),
            nautical_twilight_sun_altitude_deg: twilight[2].expect("counted"),
            astronomical_twilight_sun_altitude_deg: twilight[3].expect("counted"),
        }),
        _ => bail!(
            "{who}: the four twilight thresholds are all-or-nothing (the engine validates them as \
             a strictly-descending group); give all four of {} or none",
            TWILIGHT.join(", ")
        ),
    };
    let explicit_anchor_utc = number(
        "explicit_anchor_utc",
        f64::MIN,
        f64::MAX,
        "any finite MJD is allowed",
    )?
    .map(|mjd| Epoch::new(mjd, TimeScale::UTC));

    Ok(ObservatoryConfig {
        obs_code,
        sigma_arcsec,
        max_apparent_mag,
        min_elongation_deg,
        // The library states no constant for this default; its docs and
        // `empyrean.ObservatoryConfig` say the geometric horizon, 0 degrees.
        min_elevation_deg: min_elevation_deg.unwrap_or(0.0),
        max_sun_altitude_deg,
        twilight_thresholds,
        explicit_anchor_utc,
    })
}

fn sigma(who: &str, fields: &Map<String, Value>) -> Result<[f64; 2]> {
    let Some(v) = fields.get("sigma_arcsec") else {
        bail!("{who}: field \"sigma_arcsec\" is missing");
    };
    let pair: Option<Vec<f64>> = v
        .as_array()
        .filter(|a| a.len() == 2)
        .and_then(|a| a.iter().map(Value::as_f64).collect());
    let Some(pair) = pair else {
        bail!(
            "{who}: field \"sigma_arcsec\" must be a list of two numbers [RA*cos(dec), Dec], got {v}"
        );
    };
    if !pair.iter().all(|s| s.is_finite() && *s > 0.0) {
        bail!(
            "{who}: field \"sigma_arcsec\" is {v}, out of range: both uncertainties must be \
             finite and greater than zero"
        );
    }
    Ok([pair[0], pair[1]])
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#"[{"obs_code":"F51","sigma_arcsec":[0.2,0.3],
        "max_apparent_mag":24.0,"min_elongation_deg":60.0}]"#;

    fn refusal(text: &str) -> String {
        format!("{:#}", parse_sites(text).unwrap_err())
    }

    #[test]
    fn a_site_with_only_the_required_fields_reads() {
        let sites = parse_sites(GOOD).unwrap();
        assert_eq!(sites[0].obs_code, "F51");
        assert_eq!(sites[0].sigma_arcsec, [0.2, 0.3]);
        assert!(sites[0].max_sun_altitude_deg.is_none());
        assert!(sites[0].twilight_thresholds.is_none());
    }

    #[test]
    fn each_refusal_names_the_site_and_the_field() {
        for (text, needle) in [
            (r#"{"a":1}"#, "list of sites"),
            ("[]", "no site"),
            (
                r#"[{"obs_code":"F51","sigma_arcsec":[1,1],"max_apparent_mag":24,"min_elongation_deg":60,"sigma":2}]"#,
                "site \"F51\" (entry 0): unknown field \"sigma\"",
            ),
            (
                r#"[{"obs_code":"F51","sigma_arcsec":[1,1],"max_apparent_mag":24}]"#,
                "site \"F51\" (entry 0): field \"min_elongation_deg\" is missing",
            ),
            (
                r#"[{"obs_code":"F51","sigma_arcsec":[1,1],"max_apparent_mag":24,"min_elongation_deg":200}]"#,
                "field \"min_elongation_deg\" is 200, out of range",
            ),
            (
                r#"[{"obs_code":"F51","sigma_arcsec":[1,0],"max_apparent_mag":24,"min_elongation_deg":60}]"#,
                "field \"sigma_arcsec\"",
            ),
            (
                r#"[{"obs_code":"F51","sigma_arcsec":[1,1],"max_apparent_mag":24,"min_elongation_deg":60,"min_elevation_deg":95}]"#,
                "field \"min_elevation_deg\" is 95, out of range",
            ),
            (
                r#"[{"sigma_arcsec":[1,1],"max_apparent_mag":24,"min_elongation_deg":60}]"#,
                "site entry 0: field \"obs_code\" is missing",
            ),
            (
                r#"[{"obs_code":"F51","sigma_arcsec":[1,1],"max_apparent_mag":24,"min_elongation_deg":60,"sunset_sun_altitude_deg":-1}]"#,
                "all-or-nothing",
            ),
            (
                r#"[{"obs_code":"F51","sigma_arcsec":[1,1],"max_apparent_mag":"x","min_elongation_deg":60}]"#,
                "field \"max_apparent_mag\" must be a finite number",
            ),
        ] {
            let e = refusal(text);
            assert!(e.contains(needle), "{needle:?} not in {e}");
        }
    }
}
