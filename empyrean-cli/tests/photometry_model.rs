//! `empyrean determine --photometry-model hg1g2` fits the three-parameter
//! phase function the library fits when asked for it.

mod common;

use common::*;
use empyrean::{Context, ODConfig, PhotometryConfig, PhotometryModel};

fn library_fit(
    ctx: &Context,
    obs: &empyrean::Observations,
    model: PhotometryModel,
) -> empyrean::DetermineResult {
    let config = ODConfig {
        photometry: Some(PhotometryConfig {
            model,
            ..PhotometryConfig::default()
        }),
        ..ODConfig::default()
    };
    let lib = ctx.determine(obs, None, &config).expect("the library fits");
    lib.iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect("it delivered")
}

#[test]
fn a_pinned_model_is_fitted_as_the_library_fits_it() {
    let dir = tmp_dir("pm_fit");
    let ades = fixture("99942_apophis_multiapp.psv");
    let ctx = Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads");
    let obs = ctx.read_ades(&s(&ades)).expect("the fixture reads");
    let fit = library_fit(&ctx, &obs, PhotometryModel::HG12);
    let phot = fit
        .photometry
        .as_ref()
        .expect("the library fitted photometry");
    assert_eq!(
        phot.model_used,
        PhotometryModel::HG12,
        "the library ran the model it was asked for"
    );
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        let r = run_cli(&[
            "determine",
            &s(&ades),
            "--photometry",
            "--photometry-model",
            "hg12",
            "--out-dir",
            &s(&out),
            "--format",
            fmt,
        ]);
        ok(&r);
        let e = stderr(&r);
        assert!(
            e.contains("model HG12"),
            "the CLI reports the model it fitted:\n{e}"
        );
        assert!(
            e.contains("G12 = ") && !e.contains("G1 = ") && !e.contains("G2 = "),
            "{fmt}: an HG12 fit names its slope G12, not G1 or G2:\n{e}"
        );
        let t = read_table(&out.join(format!("fitted_orbits.{fmt}")));
        assert_eq!(t.rows, 1);
        let want = format!("Photometry: H = {:.3}", phot.h);
        assert!(
            e.contains(&want),
            "{fmt}: the reported H is the library's ({want}):\n{e}"
        );
        let got: Vec<f64> = if t.columns.contains_key("elements") {
            t.list_f64s("elements").remove(0)
        } else {
            ["x", "y", "z", "vx", "vy", "vz"]
                .iter()
                .map(|n| t.f64s(n)[0])
                .collect()
        };
        let diff = largest_difference(&got, &fit.orbit.state.elements);
        parity_line("determine photometry-model hg12", fmt, t.rows, diff);
        assert!(
            diff == 0.0,
            "{fmt}: the CLI fit differs from the library fit by {diff:e}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hg1g2_is_pinned_and_a_failed_gate_is_said_as_the_library_says_it() {
    let dir = tmp_dir("pm_hg1g2");
    let ades = fixture("99942_apophis_multiapp.psv");
    let ctx = Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads");
    let obs = ctx.read_ades(&s(&ades)).expect("the fixture reads");
    // The arc has no point within 5 degrees of opposition, which the
    // three-parameter phase function needs: the pinned model is not
    // quietly swapped for a smaller one, the fit is skipped and says why.
    let fit = library_fit(&ctx, &obs, PhotometryModel::HG1G2);
    assert!(fit.photometry.is_none(), "the arc cannot support HG1G2");
    let skipped: Vec<&String> = fit
        .warnings
        .iter()
        .filter(|w| w.contains("hg1g2 was explicitly requested"))
        .collect();
    assert_eq!(skipped.len(), 1, "the library says it: {:?}", fit.warnings);
    let out = dir.join("out");
    let r = run_cli(&[
        "determine",
        &s(&ades),
        "--photometry",
        "--photometry-model",
        "hg1g2",
        "--out-dir",
        &s(&out),
        "--format",
        "json",
    ]);
    ok(&r);
    let e = stderr(&r);
    assert!(
        e.contains(skipped[0].as_str()),
        "the CLI says what the library says:\n{e}"
    );
    assert!(!e.contains("Photometry: H ="), "no fit is reported:\n{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_photometry_option_without_photometry_is_refused_by_name() {
    let dir = tmp_dir("pm_refuse");
    let r = run_cli(&[
        "determine",
        &s(&fixture("2014_AA.psv")),
        "--photometry-model",
        "hg1g2",
        "--out-dir",
        &s(&dir),
    ]);
    assert!(!r.status.success());
    assert!(stderr(&r).contains("--photometry-model"), "{}", stderr(&r));
    let _ = std::fs::remove_dir_all(&dir);
}
