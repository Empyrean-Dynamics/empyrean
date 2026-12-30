//! A temporary capture is delivered whole: the episode, its periapsis
//! records, and the events file that carries them.
//!
//! 2020 CD3 is captured by Earth over 2017-2020. The engine reports the
//! capture as one `capture_episode` event with a `capture_periapsis` row per
//! nested periapsis record. Before the conversion was made exhaustive these
//! engine events were dropped on the way to the caller.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`); fails loudly
//! without it.

use std::path::PathBuf;

use empyrean::{
    AdvancedIntegratorConfig, Context, CoordinateState, Epoch, Event, ForceModelTier, Frame, Orbit,
    Origin, PropagationConfig, TimeScale,
};

/// 2020 CD3 at MJD 61000 TDB, ICRF Cartesian (au, au/day), from the MPC
/// elements (a = 1.0290321, e = 0.0123739, i = 0.63395, node = 82.23884,
/// argument = 49.97029, M = 204.06955, ecliptic J2000).
const CD3: [f64; 6] = [
    0.9484852994303666,
    -0.3883908170330511,
    -0.1804193510458721,
    0.006820874476606639,
    0.01407332109606487,
    0.006044969561437419,
];

fn context() -> Context {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    Context::from_data_dir(Some(&dir)).expect("the registered kernel set loads")
}

fn events() -> Vec<Event> {
    let ctx = context();
    let orbit = Orbit::new(CoordinateState::cartesian(
        Epoch::from_mjd_tdb(61000.0),
        CD3,
        Frame::ICRF,
        Origin::SUN,
    ))
    .with_orbit_id("cd3")
    .with_object_id("cd3");
    let config = PropagationConfig {
        force_model: ForceModelTier::Approximate,
        advanced: AdvancedIntegratorConfig::default(),
        ..PropagationConfig::default()
    };
    let targets: Vec<Epoch> = (0..41)
        .map(|i| Epoch::new(57000.0 + 50.0 * i as f64, TimeScale::TDB))
        .collect();
    ctx.propagate(&[orbit], &targets, &config)
        .expect("the propagation runs")
        .events
}

#[test]
fn the_capture_episode_arrives_with_its_periapsis_records() {
    let events = events();
    let episodes: Vec<&Event> = events
        .iter()
        .filter(|e| e.event_type == "capture_episode")
        .collect();
    assert!(!episodes.is_empty(), "the CD3 capture produced no episode");
    for ep in &episodes {
        let start = ep.episode_start.expect("an episode names its start");
        let nested = events
            .iter()
            .filter(|e| {
                e.event_type == "capture_periapsis"
                    && e.orbit_id == ep.orbit_id
                    && e.body == ep.body
                    && e.episode_start == Some(start)
            })
            .count();
        assert_eq!(
            Some(nested as u32),
            ep.n_periapses,
            "the episode's periapsis count disagrees with its rows"
        );
        assert!(ep.starts_captured.is_some());
        assert!(ep.episode_method.is_some());
        assert!(ep.episode_status.is_some());
    }
    assert!(
        events
            .iter()
            .any(|e| e.event_type == "capture_periapsis" && e.validity_kind.is_some()),
        "a periapsis row carries its expansion-validity verdict"
    );
}

#[test]
fn the_events_file_keeps_every_event_and_its_new_columns() {
    let events = events();
    let dir = std::env::temp_dir().join(format!("empyrean_capture_events_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let path = dir.join("events.json");
    empyrean::write_events_json(&path, &events).expect("write the events");
    let rows: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read back")).expect("json");
    let rows = rows.as_array().expect("an array of rows");
    assert_eq!(
        rows.len(),
        events.len(),
        "an event vanished on the way to the file"
    );
    let ep = rows
        .iter()
        .find(|r| r["event_type"] == "capture_episode")
        .expect("the episode row is in the file");
    for key in [
        "starts_captured",
        "episode_status",
        "n_periapses",
        "drawn",
        "tally_impactors",
    ] {
        assert!(ep.get(key).is_some(), "the file lacks the {key} column");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
