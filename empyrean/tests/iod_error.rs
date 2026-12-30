//! An initial-orbit failure reaches the Rust wrapper typed.
//!
//! A two-row object cannot be fitted: initial orbit determination needs three
//! observations. The failure must arrive as `IodError::InsufficientObservations`
//! with the row count, beside the engine's message, and as no other kind.
//! The test needs the registered kernel set and fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{Context, DetermineFailureKind, IodError, ODConfig};

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

const TWO_ROWS: &str = "# version=2022\npermID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n\
    |SYNTH01||CCD|703|2024-01-10T08:00:00.000Z|120.000000|15.000000|0.5|0.5|Gaia2\n\
    |SYNTH01||CCD|703|2024-01-10T09:00:00.000Z|120.010000|15.004000|0.5|0.5|Gaia2\n";

#[test]
fn two_rows_fail_as_insufficient_observations_with_the_count() {
    let ctx = context();
    let path = std::env::temp_dir().join(format!("empyrean-iod-error-{}.psv", std::process::id()));
    std::fs::write(&path, TWO_ROWS).expect("write the fixture");
    let obs = ctx
        .read_ades(path.to_str().expect("UTF-8 path"))
        .expect("read");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine call");
    let failure = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect_err("two rows cannot be fitted");
    let _ = std::fs::remove_file(path);
    assert_eq!(failure.kind, DetermineFailureKind::IOD, "{failure}");
    assert_eq!(
        failure.iod_error,
        Some(IodError::InsufficientObservations { n_obs: 2 }),
        "the typed cause must carry the row count: {failure}"
    );
    assert!(failure.od_error.is_none(), "an IOD failure has no OD code");
}
