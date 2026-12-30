//! A command that reads an orbit file refuses one whose stored covariance
//! quality contradicts its matrix, by name, in every format, and exits
//! nonzero; the same file untouched is read.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;

fn propagate(input: &std::path::Path, out: &std::path::Path) -> std::process::Output {
    run_cli(&[
        "propagate",
        "--input",
        &s(input),
        "--epoch",
        "60100.0",
        "--scale",
        "tdb",
        "--out-dir",
        &s(out),
        "--format",
        "json",
    ])
}

#[test]
fn a_false_quality_tag_is_refused_by_name_and_exits_nonzero() {
    let dir = tmp_dir("quality_refused");
    let batch = {
        let o = orbit("QUAL1", 0.0);
        let ids = vec!["QUAL1".to_string()];
        empyrean::OrbitBatch::new(vec![o], ids.clone(), ids.into_iter().map(Some).collect())
            .expect("batch")
    };
    for fmt in FORMATS {
        let path = dir.join(format!("orbit.{fmt}"));
        match fmt {
            "parquet" => empyrean::write_orbits_parquet(&path, &batch),
            "json" => empyrean::write_orbits_json(&path, &batch),
            _ => empyrean::write_orbits_csv(&path, &batch),
        }
        .expect("write the orbit file");
        ok(&propagate(&path, &dir.join(format!("out_{fmt}_ok"))));
        tamper_quality(fmt, &path);
        let o = propagate(&path, &dir.join(format!("out_{fmt}")));
        assert!(
            !o.status.success(),
            "{fmt}: a false quality tag was accepted"
        );
        let e = stderr(&o);
        assert!(
            e.contains("QualityMismatch") && e.contains("QUAL1"),
            "{fmt}: the refusal names the cause and the orbit:\n{e}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
