//! Error text states its message once.
//!
//! A message that arrives twice in one rendering (`failed:code_9(<msg>)
//! <msg>`, a context that quotes its cause and then the cause again) is
//! noise on a terminal and in a log. These tests render real failures from the
//! engine through the Rust wrapper's `Display` and alternate `Display`, and
//! fail when any 24-character run of the text occurs twice. The same check
//! runs over the Python exception text and the CLI's stderr and summary in
//! their own suites.
//!
//! The tests need the registered kernel set and fail, loudly, without it.

use std::path::PathBuf;

use empyrean::{Context, ODConfig};

/// The first run of `window` characters that occurs at two different
/// positions of `text`, if any.
fn repeated_run(text: &str, window: usize) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 2 * window {
        return None;
    }
    for i in 0..=chars.len() - window {
        let probe: String = chars[i..i + window].iter().collect();
        if probe.trim().is_empty() {
            continue;
        }
        let rest: String = chars[i + 1..].iter().collect();
        if rest.contains(&probe) {
            return Some(probe);
        }
    }
    None
}

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

#[test]
fn the_detector_sees_a_repeated_message_and_passes_a_single_one() {
    let msg = "the arc is too short to fit";
    assert!(repeated_run(&format!("failed:code_9({msg}) {msg}"), 24).is_some());
    assert!(repeated_run(&format!("determine failed: {msg} (code 9)"), 24).is_none());
    assert!(repeated_run("a short text", 24).is_none());
    // Long but not repeating.
    assert!(
        repeated_run(
            "one two three four five six seven eight nine ten eleven",
            24
        )
        .is_none()
    );
}

#[test]
fn a_failed_object_renders_its_message_once() {
    let ctx = context();
    // Two rows: below the three that IOD needs, so the object fails by name.
    let psv = "# version=2022\npermID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n\
               |SYNTH01||CCD|703|2024-01-10T08:00:00.000Z|120.000000|15.000000|0.5|0.5|Gaia2\n\
               |SYNTH01||CCD|703|2024-01-10T09:00:00.000Z|120.010000|15.004000|0.5|0.5|Gaia2\n";
    let path = std::env::temp_dir().join(format!("empyrean-error-text-{}.psv", std::process::id()));
    std::fs::write(&path, psv).expect("write the fixture");
    let obs = ctx
        .read_ades(path.to_str().expect("UTF-8 path"))
        .expect("read");
    let results = ctx
        .determine(&obs, None, &ODConfig::default())
        .expect("determine call");
    let entry = results.iter().next().expect("one object");
    let failure = entry
        .outcome
        .clone()
        .expect_err("two rows cannot be fitted");
    assert!(!failure.message.is_empty());
    for rendered in [
        failure.to_string(),
        failure.message.clone(),
        format!("{failure:?}"),
    ] {
        // Shown under `--nocapture`, so a reader sees the text that is checked.
        eprintln!("rendered: {rendered}");
        assert_eq!(
            repeated_run(&rendered, 24),
            None,
            "repeats itself: {rendered}"
        );
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn an_engine_error_renders_its_message_once() {
    let ctx = context();
    let err = match ctx.read_ades("/nonexistent/empyrean-error-text.psv") {
        Ok(_) => panic!("a missing file is an error"),
        Err(e) => e,
    };
    for rendered in [err.to_string(), format!("{err:#}"), err.message.clone()] {
        assert!(!rendered.is_empty());
        assert_eq!(
            repeated_run(&rendered, 24),
            None,
            "repeats itself: {rendered}"
        );
    }
}
