//! A row the fit leaves out says why, by its own name.
//!
//! The weights arc gets three rows the fit cannot place: station `247` and
//! station `275` (each carries its position with the observation, and these
//! rows state none) and spacecraft `C51` (no kernel loaded). Each comes back
//! as an unselected row naming its own reason, in the rows and in the JSON
//! residual file; none reads as "not evaluated", which means only that no
//! rejection pass ran. The reasons that cannot be provoked from a file are
//! decoded from their codes.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`); fails, loudly,
//! without it.

use std::path::PathBuf;

use empyrean::{Context, ODConfig, RejectionReason};

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

/// The weights arc with one extra row per `(obsID, station)` pair: a copy of
/// the fifth data row, restated under that observation id and station.
fn arc_with_unplaceable_rows(extra: &[(&str, &str)]) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures/weights_arc.psv");
    let text = std::fs::read_to_string(path).expect("read the weights arc");
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let template: Vec<String> = lines[6].split('|').map(str::to_string).collect();
    for (obs_id, station) in extra {
        let mut cells = template.clone();
        cells[3] = (*obs_id).to_string();
        cells[6] = (*station).to_string();
        lines.push(cells.join("|"));
    }
    lines.join("\n") + "\n"
}

#[test]
fn a_row_the_fit_leaves_out_names_its_own_reason() {
    let ctx = context();
    let dir = std::env::temp_dir().join(format!("empyrean_reasons_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let psv = dir.join("arc.psv");
    std::fs::write(
        &psv,
        arc_with_unplaceable_rows(&[("XR247", "247"), ("XRC51", "C51"), ("XR275", "275")]),
    )
    .expect("write the arc");
    let obs = ctx.read_ades(psv.to_str().unwrap()).expect("read the arc");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine");
    let fit = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the arc fits: {}", f.message));

    let reason = |id: &str| {
        let row = fit
            .residuals
            .iter()
            .find(|r| r.obs_id == id)
            .unwrap_or_else(|| panic!("row {id} is delivered"));
        assert!(!row.selected, "{id} is never selected");
        row.rejection_reason
    };
    assert_eq!(reason("XR247"), RejectionReason::PerObservationSiteRequired);
    assert_eq!(reason("XR275"), RejectionReason::PerObservationSiteRequired);
    assert_eq!(reason("XRC51"), RejectionReason::SpacecraftKernelMissing);
    assert!(
        fit.residuals
            .iter()
            .all(|r| r.rejection_reason != RejectionReason::NotEvaluated),
        "a fit ran rejection: no row reads as not evaluated"
    );

    let json = dir.join("residuals.json");
    empyrean::write_residuals_json(&json, &fit.residuals).expect("write json");
    let rows: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json).unwrap()).expect("json");
    let written = |id: &str| -> String {
        rows.as_array()
            .unwrap()
            .iter()
            .find(|r| r["obs_id"] == id)
            .unwrap_or_else(|| panic!("row {id} is written"))["rejection_reason"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(written("XR247"), "per_observation_site_required");
    assert_eq!(written("XR275"), "per_observation_site_required");
    assert_eq!(written("XRC51"), "spacecraft_kernel_missing");
}
