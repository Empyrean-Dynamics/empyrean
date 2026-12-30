//! A written events file holds every event the result holds, and every field.
//!
//! Each row below fills every field of an [`Event`] with a distinct value
//! (one row leaves every optional field absent), the three writers write
//! them, and the file is read back and compared cell by cell with the
//! values written. A column the writer drops, a row it omits, or a field it
//! zeroes fails here.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use arrow::array::{Array, Float64Array, Int32Array, Int64Array, StringArray};
use arrow::datatypes::DataType;
use empyrean::propagate::{
    CaptureCriterion, ContactKind, ContactSurface, CovarianceKind, EpisodeProbabilityStatus,
    ExpansionValidityKind, SampleMethod, UnattributedContactReason,
};
use empyrean::{DiscRefusalKind, Epoch, Event, Origin, PlaneRegion, PlaneStatePoint};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// One cell of an events file, in the form every format can give back.
#[derive(Debug, Clone, PartialEq)]
enum Cell {
    Num(f64),
    Text(String),
}

fn num(v: f64) -> Cell {
    Cell::Num(v)
}
fn code(v: i64) -> Cell {
    Cell::Num(v as f64)
}
fn text(v: &str) -> Cell {
    Cell::Text(v.to_string())
}

/// Every event type the engine reports, one row each, fully populated; plus
/// one row with every optional field absent.
fn events() -> Vec<Event> {
    let types = [
        "close_approach_start",
        "close_approach_end",
        "periapsis",
        "impact",
        "surface_exit",
        "possible_impact",
        "sampled_contact_outside_encounters",
        "atmospheric_entry",
        "atmospheric_exit",
        "capture_start",
        "capture_end",
        "captured_at_epoch",
        "capture_episode",
        "capture_periapsis",
        "shadow_entry",
        "shadow_exit",
        "covariance_regime_change",
        "high_sensitivity",
        "chaotic_region",
        "high_nonlinearity",
        "keyhole",
        "bifurcation",
        "central_periapse",
        "ephemeris_overlap",
    ];
    let mut out: Vec<Event> = types
        .iter()
        .enumerate()
        .map(|(i, t)| populated(i, t))
        .collect();
    out.push(absent());
    out
}

fn populated(i: usize, event_type: &str) -> Event {
    let x = 1.0 + i as f64;
    Event {
        event_type: event_type.to_string(),
        orbit_id: format!("orbit-{i}"),
        object_id: format!("object-{i}"),
        body: Some(Origin::EARTH),
        epoch: Epoch::from_mjd_tdb(60000.0 + x),
        distance_au: 0.01 * x,
        distance_km: 1.0e6 * x,
        relative_velocity_au_day: 0.02 * x,
        two_body_energy: -0.001 * x,
        jacobi_constant: 3.0 + x,
        jacobi_constant_sigma: 0.1 * x,
        jacobi_constant_l1: 3.1 + x,
        jacobi_constant_l2: 3.2 + x,
        n_periapses: Some(i as u32 + 2),
        impact_latitude_deg: 10.0 + x,
        impact_longitude_deg: 20.0 + x,
        impact_altitude_km: 30.0 + x,
        shadow_fraction: 0.5 / x,
        illumination: 0.25 / x,
        relative_x: 1.1 * x,
        relative_y: 1.2 * x,
        relative_z: 1.3 * x,
        relative_vx: 1.4 * x,
        relative_vy: 1.5 * x,
        relative_vz: 1.6 * x,
        effective_radius_au: 4.0e-5 * x,
        effective_radius_km: 6.0 * x,
        sigma_distance_au: 1.0e-4 * x,
        ip_linear: 1.0e-3 * x,
        ip_second_order: 2.0e-3 * x,
        nonlinearity: 0.3 * x,
        ip_agm: 4.0e-3 * x,
        ip_mc: 5.0e-3 * x,
        previous_kind: Some(CovarianceKind::Linear),
        regime_resolved_kind: Some(CovarianceKind::SecondOrder),
        kappa: 0.7 * x,
        threshold_below: 0.1 * x,
        threshold_above: 0.9 * x,
        capture_criterion: Some(CaptureCriterion::Individual),
        episode_start: Some(Epoch::from_mjd_tdb(59000.0 + x)),
        starts_captured: Some(i.is_multiple_of(2)),
        episode_end: Some(Epoch::from_mjd_tdb(59500.0 + x)),
        episode_method: Some(CovarianceKind::MonteCarlo),
        episode_status: Some(EpisodeProbabilityStatus::MonteCarlo),
        episode_probability: 0.011 * x,
        episode_interval_lo: 0.001 * x,
        episode_interval_hi: 0.021 * x,
        contact_surface: Some(ContactSurface::Sphere),
        sample_method: Some(SampleMethod::MonteCarlo),
        tally_impactors: Some(11 + i as u64),
        tally_atmospheric_entries: Some(12 + i as u64),
        tally_periapsis_misses: Some(13 + i as u64),
        tally_wide_misses: Some(14 + i as u64),
        tally_absorbed: Some(15 + i as u64),
        tally_unresolved: Some(16 + i as u64),
        tally_failed: Some(17 + i as u64),
        tally_bound_to_body: Some(18 + i as u64),
        tally_near_parabolic: Some(19 + i as u64),
        drawn: Some(100 + i as u64),
        contact_kind: Some(ContactKind::AtmosphericEntry),
        member_index: Some(7 + i as u64),
        unattributed_reason: Some(UnattributedContactReason::InsideNominalCapture),
        reason_start: Some(Epoch::from_mjd_tdb(58000.0 + x)),
        reason_end: Some(Epoch::from_mjd_tdb(58100.0 + x)),
        periapsis_probability: 0.031 * x,
        validity_kind: Some(ExpansionValidityKind::Assessed),
        validity_index: 0.41 * x,
        validity_bound: 0.51 * x,
        diagnostic_value: 61.0 * x,
        diagnostic_threshold: 71.0 * x,
        keyhole_width_km: 81.0 * x,
        detail: format!("detail {i}"),
        periapsis_below_surface: Some(i.is_multiple_of(2)),
        plane_region: Some(PlaneRegion::PeriapsisPlaneDisc),
        plane_disc_refusal: Some(DiscRefusalKind::NearParabolicEncounter),
        plane_center_1_km: 101.0 * x,
        plane_center_2_km: 102.0 * x,
        plane_radius_km: 103.0 * x,
        plane_axis_1: [0.11 * x, 0.12 * x, 0.13 * x],
        plane_axis_2: [0.21 * x, 0.22 * x, 0.23 * x],
        plane_state_point: Some(PlaneStatePoint::InboundReferenceCrossing),
        plane_state_crossing_radius_au: 104.0 * x,
        plane_state_epoch: Some(Epoch::from_mjd_tdb(60100.0 + x)),
        plane_state_position_au: [0.31 * x, 0.32 * x, 0.33 * x],
        plane_state_velocity_au_day: [0.41 * x, 0.42 * x, 0.43 * x],
    }
}

fn absent() -> Event {
    let mut e = populated(30, "capture_periapsis");
    e.body = None;
    e.object_id = String::new();
    e.n_periapses = None;
    e.previous_kind = None;
    e.regime_resolved_kind = None;
    e.capture_criterion = None;
    e.episode_start = None;
    e.starts_captured = None;
    e.episode_end = None;
    e.episode_method = None;
    e.episode_status = None;
    e.contact_surface = None;
    e.sample_method = None;
    e.tally_impactors = None;
    e.tally_atmospheric_entries = None;
    e.tally_periapsis_misses = None;
    e.tally_wide_misses = None;
    e.tally_absorbed = None;
    e.tally_unresolved = None;
    e.tally_failed = None;
    e.tally_bound_to_body = None;
    e.tally_near_parabolic = None;
    e.drawn = None;
    e.contact_kind = None;
    e.member_index = None;
    e.unattributed_reason = None;
    e.reason_start = None;
    e.reason_end = None;
    e.validity_kind = None;
    e.periapsis_below_surface = None;
    e.plane_region = None;
    e.plane_disc_refusal = None;
    e.plane_state_point = None;
    e.plane_state_epoch = None;
    e.ip_second_order = f64::NAN;
    e.jacobi_constant = f64::NAN;
    e
}

/// What the file must say about `e`, column by column, written from the
/// event's public fields and the documented codes (not from the writer).
fn expected(e: &Event) -> BTreeMap<&'static str, Cell> {
    let kind = |k: Option<CovarianceKind>| code(k.map_or(-1, |k| i64::from(k.to_u8())));
    let epoch = |t: Option<Epoch>| num(t.map_or(f64::NAN, |t| t.mjd_tdb().unwrap()));
    let count = |n: Option<u64>| code(n.map_or(-1, |n| n as i64));
    let mut m: BTreeMap<&'static str, Cell> = BTreeMap::new();
    m.insert("orbit_id", text(&e.orbit_id));
    m.insert("object_id", text(&e.object_id));
    m.insert("event_type", text(&e.event_type));
    m.insert(
        "body",
        text(&e.body.map(|o| o.to_string()).unwrap_or_default()),
    );
    m.insert(
        "body_naif_id",
        code(e.body.map_or(-1, |o| o.naif_id()) as i64),
    );
    m.insert("epoch_mjd_tdb", num(e.epoch.mjd_tdb().unwrap()));
    for (k, v) in [
        ("distance_au", e.distance_au),
        ("distance_km", e.distance_km),
        ("relative_velocity_au_day", e.relative_velocity_au_day),
        ("two_body_energy", e.two_body_energy),
        ("jacobi_constant", e.jacobi_constant),
        ("jacobi_constant_sigma", e.jacobi_constant_sigma),
        ("jacobi_constant_l1", e.jacobi_constant_l1),
        ("jacobi_constant_l2", e.jacobi_constant_l2),
        ("impact_latitude_deg", e.impact_latitude_deg),
        ("impact_longitude_deg", e.impact_longitude_deg),
        ("impact_altitude_km", e.impact_altitude_km),
        ("shadow_fraction", e.shadow_fraction),
        ("illumination", e.illumination),
        ("relative_x", e.relative_x),
        ("relative_y", e.relative_y),
        ("relative_z", e.relative_z),
        ("relative_vx", e.relative_vx),
        ("relative_vy", e.relative_vy),
        ("relative_vz", e.relative_vz),
        ("effective_radius_au", e.effective_radius_au),
        ("effective_radius_km", e.effective_radius_km),
        ("sigma_distance_au", e.sigma_distance_au),
        ("ip_linear", e.ip_linear),
        ("ip_second_order", e.ip_second_order),
        ("nonlinearity", e.nonlinearity),
        ("ip_agm", e.ip_agm),
        ("ip_mc", e.ip_mc),
        ("kappa", e.kappa),
        ("threshold_below", e.threshold_below),
        ("threshold_above", e.threshold_above),
        ("episode_probability", e.episode_probability),
        ("episode_interval_lo", e.episode_interval_lo),
        ("episode_interval_hi", e.episode_interval_hi),
        ("periapsis_probability", e.periapsis_probability),
        ("validity_index", e.validity_index),
        ("validity_bound", e.validity_bound),
        ("diagnostic_value", e.diagnostic_value),
        ("diagnostic_threshold", e.diagnostic_threshold),
        ("keyhole_width_km", e.keyhole_width_km),
        ("plane_center_1_km", e.plane_center_1_km),
        ("plane_center_2_km", e.plane_center_2_km),
        ("plane_radius_km", e.plane_radius_km),
        ("plane_axis_1_x", e.plane_axis_1[0]),
        ("plane_axis_1_y", e.plane_axis_1[1]),
        ("plane_axis_1_z", e.plane_axis_1[2]),
        ("plane_axis_2_x", e.plane_axis_2[0]),
        ("plane_axis_2_y", e.plane_axis_2[1]),
        ("plane_axis_2_z", e.plane_axis_2[2]),
        (
            "plane_state_crossing_radius_au",
            e.plane_state_crossing_radius_au,
        ),
        ("plane_state_x", e.plane_state_position_au[0]),
        ("plane_state_y", e.plane_state_position_au[1]),
        ("plane_state_z", e.plane_state_position_au[2]),
        ("plane_state_vx", e.plane_state_velocity_au_day[0]),
        ("plane_state_vy", e.plane_state_velocity_au_day[1]),
        ("plane_state_vz", e.plane_state_velocity_au_day[2]),
    ] {
        m.insert(k, num(v));
    }
    m.insert("n_periapses", count(e.n_periapses.map(u64::from)));
    m.insert("previous_kind", kind(e.previous_kind));
    m.insert("resolved_kind", kind(e.regime_resolved_kind));
    m.insert(
        "capture_criterion",
        code(match e.capture_criterion {
            None => 0,
            Some(CaptureCriterion::Population) => {
                i64::from(empyrean_sys::EMPYREAN_CAPTURE_CRITERION_POPULATION)
            }
            Some(CaptureCriterion::Individual) => {
                i64::from(empyrean_sys::EMPYREAN_CAPTURE_CRITERION_INDIVIDUAL)
            }
            Some(CaptureCriterion::EnergyOnly) => {
                i64::from(empyrean_sys::EMPYREAN_CAPTURE_CRITERION_ENERGY_ONLY)
            }
        }),
    );
    m.insert("episode_start_mjd_tdb", epoch(e.episode_start));
    m.insert(
        "starts_captured",
        code(e.starts_captured.map_or(-1, i64::from)),
    );
    m.insert("end_epoch_mjd_tdb", epoch(e.episode_end));
    m.insert("episode_method", kind(e.episode_method));
    m.insert(
        "episode_status",
        code(e.episode_status.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert(
        "contact_surface",
        code(e.contact_surface.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert(
        "sample_method",
        code(e.sample_method.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert("tally_impactors", count(e.tally_impactors));
    m.insert(
        "tally_atmospheric_entries",
        count(e.tally_atmospheric_entries),
    );
    m.insert("tally_periapsis_misses", count(e.tally_periapsis_misses));
    m.insert("tally_wide_misses", count(e.tally_wide_misses));
    m.insert("tally_absorbed", count(e.tally_absorbed));
    m.insert("tally_unresolved", count(e.tally_unresolved));
    m.insert("tally_failed", count(e.tally_failed));
    m.insert("tally_bound_to_body", count(e.tally_bound_to_body));
    m.insert("tally_near_parabolic", count(e.tally_near_parabolic));
    m.insert("drawn", count(e.drawn));
    m.insert(
        "contact_kind",
        code(e.contact_kind.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert("member_index", count(e.member_index));
    m.insert(
        "unattributed_reason",
        code(e.unattributed_reason.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert("reason_start_mjd_tdb", epoch(e.reason_start));
    m.insert("reason_end_mjd_tdb", epoch(e.reason_end));
    m.insert(
        "validity_kind",
        code(e.validity_kind.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert("detail", text(&e.detail));
    m.insert(
        "periapsis_below_surface",
        code(e.periapsis_below_surface.map_or(-1, i64::from)),
    );
    m.insert(
        "plane_region",
        code(e.plane_region.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert(
        "plane_disc_refusal",
        code(
            e.plane_disc_refusal
                .map_or(-1, |v| i64::from(v.code().unwrap())),
        ),
    );
    m.insert(
        "plane_state_point",
        code(e.plane_state_point.map_or(-1, |v| i64::from(v.code()))),
    );
    m.insert("plane_state_epoch_mjd_tdb", epoch(e.plane_state_epoch));
    m
}

fn same(a: &Cell, b: &Cell) -> bool {
    match (a, b) {
        (Cell::Num(x), Cell::Num(y)) => (x.is_nan() && y.is_nan()) || x == y,
        _ => a == b,
    }
}

fn check(format: &str, want: &[BTreeMap<&'static str, Cell>], got: &[BTreeMap<String, Cell>]) {
    assert_eq!(
        got.len(),
        want.len(),
        "{format}: the file holds {} rows, the result {}",
        got.len(),
        want.len()
    );
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        for (col, cell) in w {
            let have = g
                .get(*col)
                .unwrap_or_else(|| panic!("{format}: row {i} has no `{col}` column"));
            assert!(
                same(cell, have),
                "{format}: row {i} ({}) column `{col}`: wrote {cell:?}, file holds {have:?}",
                want[i]["event_type"].clone().text()
            );
        }
        assert_eq!(
            g.len(),
            w.len(),
            "{format}: row {i} carries columns the result does not: {:?}",
            g.keys()
                .filter(|k| !w.contains_key(k.as_str()))
                .collect::<Vec<_>>()
        );
    }
}

impl Cell {
    fn text(self) -> String {
        match self {
            Cell::Text(s) => s,
            Cell::Num(v) => v.to_string(),
        }
    }
}

fn read_parquet(path: &Path) -> Vec<BTreeMap<String, Cell>> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
        .unwrap()
        .build()
        .unwrap();
    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        for r in 0..batch.num_rows() {
            let mut row = BTreeMap::new();
            for (f, col) in batch.schema().fields().iter().zip(batch.columns()) {
                let cell = match f.data_type() {
                    DataType::Utf8 => {
                        let a = col.as_any().downcast_ref::<StringArray>().unwrap();
                        Cell::Text(a.value(r).to_string())
                    }
                    DataType::Float64 => {
                        let a = col.as_any().downcast_ref::<Float64Array>().unwrap();
                        assert!(!a.is_null(r), "{}: a null cell", f.name());
                        Cell::Num(a.value(r))
                    }
                    DataType::Int32 => {
                        let a = col.as_any().downcast_ref::<Int32Array>().unwrap();
                        Cell::Num(f64::from(a.value(r)))
                    }
                    DataType::Int64 => {
                        let a = col.as_any().downcast_ref::<Int64Array>().unwrap();
                        Cell::Num(a.value(r) as f64)
                    }
                    other => panic!("{}: unexpected column type {other:?}", f.name()),
                };
                row.insert(f.name().to_string(), cell);
            }
            rows.push(row);
        }
    }
    rows
}

fn read_json(path: &Path) -> Vec<BTreeMap<String, Cell>> {
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    v.as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_object()
                .unwrap()
                .iter()
                .map(|(k, v)| {
                    let cell = match v {
                        serde_json::Value::String(s) => Cell::Text(s.clone()),
                        serde_json::Value::Number(n) => Cell::Num(n.as_f64().unwrap()),
                        // serde_json writes a non-finite float as null.
                        serde_json::Value::Null => Cell::Num(f64::NAN),
                        other => panic!("{k}: unexpected json value {other:?}"),
                    };
                    (k.clone(), cell)
                })
                .collect()
        })
        .collect()
}

fn read_csv(path: &Path) -> Vec<BTreeMap<String, Cell>> {
    let mut rdr = csv::Reader::from_path(path).unwrap();
    let header: Vec<String> = rdr.headers().unwrap().iter().map(String::from).collect();
    rdr.records()
        .map(|rec| {
            let rec = rec.unwrap();
            header
                .iter()
                .zip(rec.iter())
                .map(|(k, v)| {
                    let cell = match v.parse::<f64>() {
                        Ok(x) if !v.is_empty() => Cell::Num(x),
                        _ => Cell::Text(v.to_string()),
                    };
                    (k.clone(), cell)
                })
                .collect()
        })
        .collect()
}

fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("empyrean_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[test]
fn every_event_and_every_field_reaches_the_parquet_file() {
    let events = events();
    let dir = scratch("event_files_parquet");
    let path = dir.join("events.parquet");
    empyrean::write_events_parquet(&path, &events).expect("write");
    let want: Vec<_> = events.iter().map(expected).collect();
    check("parquet", &want, &read_parquet(&path));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_event_and_every_field_reaches_the_json_file() {
    let events = events();
    let dir = scratch("event_files_json");
    let path = dir.join("events.json");
    empyrean::write_events_json(&path, &events).expect("write");
    let want: Vec<_> = events.iter().map(expected).collect();
    check("json", &want, &read_json(&path));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn every_event_and_every_field_reaches_the_csv_file() {
    let events = events();
    let dir = scratch("event_files_csv");
    let path = dir.join("events.csv");
    empyrean::write_events_csv(&path, &events).expect("write");
    let want: Vec<_> = events.iter().map(expected).collect();
    check("csv", &want, &read_csv(&path));
    let _ = std::fs::remove_dir_all(&dir);
}
