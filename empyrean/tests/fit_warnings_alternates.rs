//! A fit that warns, or whose initial-orbit window held more than one
//! solution, says so in the result: typed warnings beside their messages,
//! and the other solutions beside the delivered one.
//!
//! The double-solution arc (`double_solution.psv`) is the engine's own
//! ambiguous case: three single rows on three nights fit the true orbit and
//! a second root equally well, and four later rows let the whole arc settle
//! it, so the second candidate is flown and published as the same solution.
//!
//! The tests need the registered kernel set: they fail, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    AlternateOutcome, Context, DetermineResult, FitSummaryRow, IODConfig, ODConfig, ODWarningKind,
    Origin, OriginPolicy, UncertaintyMethod,
};

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

fn fixture(name: &str) -> String {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-c/tests/fixtures")
        .join(name)
        .to_str()
        .expect("UTF-8 path")
        .to_string()
}

fn fit_of(ctx: &Context, file: &str, cfg: &ODConfig) -> DetermineResult {
    let obs = ctx.read_ades(&fixture(file)).expect("read the fixture");
    let results = ctx.determine(&obs, None, cfg).expect("determine");
    results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the fit did not deliver: {}", f.message))
}

fn double_solution_config() -> ODConfig {
    ODConfig {
        uncertainty_method: UncertaintyMethod::Auto,
        origin: OriginPolicy::Explicit(Origin::SUN),
        iod: IODConfig {
            max_iod_arc_days: 2.5,
            ..IODConfig::default()
        },
        ..ODConfig::default()
    }
}

#[test]
fn an_auto_request_reports_its_resolution_as_a_typed_warning() {
    let ctx = context();
    let cfg = ODConfig {
        uncertainty_method: UncertaintyMethod::Auto,
        ..ODConfig::default()
    };
    let fit = fit_of(&ctx, "433_eros.psv", &cfg);
    assert_eq!(fit.warnings.len(), 1, "{:?}", fit.warnings);
    assert_eq!(fit.od_warnings.len(), fit.warnings.len());
    assert_eq!(
        fit.od_warnings[0].kind,
        ODWarningKind::AutoUncertaintyResolvedToFirstOrder
    );
    // The typed record carries the same message the string view does.
    assert_eq!(fit.od_warnings[0].message, fit.warnings[0]);
}

#[test]
fn a_fit_with_nothing_to_say_has_no_warnings_and_looked_for_alternates() {
    let ctx = context();
    let fit = fit_of(&ctx, "433_eros.psv", &ODConfig::default());
    assert!(fit.warnings.is_empty());
    assert!(fit.od_warnings.is_empty());
    // `Some(empty)` is "looked, found none"; absence would be `None`.
    assert_eq!(fit.alternate_solutions, Some(Vec::new()));
}

#[test]
fn the_other_solution_of_a_double_solution_arc_is_published() {
    let ctx = context();
    let fit = fit_of(&ctx, "double_solution.psv", &double_solution_config());
    let alternates = fit
        .alternate_solutions
        .as_ref()
        .expect("a batch determine looks for alternates");
    assert_eq!(alternates.len(), 1, "{alternates:?}");
    assert_eq!(alternates[0].candidate, 1);
    let AlternateOutcome::SameSolution { distance2 } = alternates[0].outcome else {
        panic!(
            "the second start reaches the same orbit: {:?}",
            alternates[0]
        );
    };
    assert!(
        distance2 > 0.0 && distance2 <= 1.0e-4,
        "squared distance {distance2:e}"
    );
}

#[test]
fn refine_does_not_look_for_alternates_and_says_so() {
    let ctx = context();
    let fit = fit_of(&ctx, "433_eros.psv", &ODConfig::default());
    let obs = ctx
        .read_ades(&fixture("433_eros.psv"))
        .expect("read the fixture");
    let refined = ctx
        .refine(&fit.orbit, &obs, &ODConfig::default())
        .expect("refine");
    assert_eq!(refined.alternate_solutions, None);
}

#[test]
fn the_fit_summary_row_counts_what_the_fit_said() {
    let ctx = context();
    let obs = ctx
        .read_ades(&fixture("double_solution.psv"))
        .expect("read the fixture");
    let results = ctx
        .determine(&obs, None, &double_solution_config())
        .expect("determine");
    let rows = FitSummaryRow::from_results(&results);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].n_warnings, Some(1));
    assert!(
        rows[0]
            .warnings
            .as_deref()
            .is_some_and(|w| w.contains("Auto resolved to the first-order fit")),
        "{:?}",
        rows[0].warnings
    );
    assert_eq!(rows[0].n_alternate_solutions, Some(1));
}
