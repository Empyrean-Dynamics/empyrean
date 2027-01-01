//! `empyrean determine` writes the reason a row was left out by its own name.
//!
//! The weights arc gets three rows the fit cannot place: stations `247` and
//! `275` (each carries its position with the observation, and these rows
//! state none) and spacecraft `C51` (no kernel loaded). The residual file
//! names each reason; none reads as `not_evaluated`, which means only that no
//! rejection pass ran.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;

fn arc() -> String {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures/weights_arc.psv");
    let text = std::fs::read_to_string(path).expect("read the weights arc");
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let template: Vec<String> = lines[6].split('|').map(str::to_string).collect();
    for (obs_id, station) in [("XR247", "247"), ("XRC51", "C51"), ("XR275", "275")] {
        let mut cells = template.clone();
        cells[3] = obs_id.to_string();
        cells[6] = station.to_string();
        lines.push(cells.join("|"));
    }
    lines.join("\n") + "\n"
}

#[test]
fn the_residual_file_names_each_reason_a_row_was_left_out() {
    let dir = tmp_dir("rejection_reasons");
    let psv = dir.join("arc.psv");
    std::fs::write(&psv, arc()).expect("write the arc");
    let out = dir.join("out");
    let o = run_cli(&[
        "determine",
        &s(&psv),
        "--out-dir",
        &s(&out),
        "--format",
        "json",
    ]);
    ok(&o);
    let rows: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("residuals.json")).unwrap())
            .expect("residuals.json");
    let rows = rows.as_array().expect("an array of rows");
    let reason = |id: &str| -> String {
        rows.iter()
            .find(|r| r["obs_id"] == id)
            .unwrap_or_else(|| panic!("row {id} is written"))["rejection_reason"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(reason("XR247"), "per_observation_site_required");
    assert_eq!(reason("XR275"), "per_observation_site_required");
    assert_eq!(reason("XRC51"), "spacecraft_kernel_missing");
    assert!(
        rows.iter()
            .all(|r| r["rejection_reason"] != "not_evaluated"),
        "a fit ran rejection: no row reads as not evaluated"
    );
}
