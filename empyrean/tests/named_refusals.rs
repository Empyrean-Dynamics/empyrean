//! The names the Rust wrapper owes: a refused Gaussian split names its
//! refusal, an ephemeris failure code names its variant, an ADES refusal
//! carries the engine's category and the line.

use std::path::PathBuf;

use empyrean::{AdesErrorKind, Context, EphemerisFailure, GaussianSplitRefusal, split_gaussian};

fn context() -> Context {
    let candidates = [
        std::env::var("EMPYREAN_DATA_DIR").ok().map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join(".empyrean/data")),
    ];
    for dir in candidates.into_iter().flatten() {
        if let Ok(ctx) = Context::from_data_dir(Some(&dir)) {
            return ctx;
        }
    }
    panic!("cannot run: no registered data directory (set EMPYREAN_DATA_DIR)");
}

fn cov() -> [[f64; 6]; 6] {
    let mut c = [[0.0; 6]; 6];
    for (i, v) in [1e-6, 2e-6, 3e-6, 1e-12, 2e-12, 3e-12]
        .into_iter()
        .enumerate()
    {
        c[i][i] = v;
    }
    c
}

#[test]
fn a_refused_split_names_its_refusal() {
    let _ctx = context();
    let ok = split_gaussian(&[0.0; 6], &cov(), 3).expect("a k of 3 splits");
    assert_eq!(ok.len(), 3);
    let w: f64 = ok.iter().map(|c| c.weight).sum();
    assert!((w - 1.0).abs() < 1e-12);

    let zero = split_gaussian(&[0.0; 6], &cov(), 0).expect_err("k = 0 is refused");
    assert_eq!(zero.split_refusal(), Some(GaussianSplitRefusal::InvalidK));

    let wide = split_gaussian(&[0.0; 6], &cov(), 10_000_000).expect_err("k above the library");
    match wide.split_refusal() {
        Some(GaussianSplitRefusal::KAboveLibrary { k, max }) => {
            assert_eq!(k, 10_000_000);
            assert!(max > 0 && max < k);
        }
        other => panic!("expected KAboveLibrary, got {other:?}"),
    }

    let mut nan = [0.0; 6];
    nan[0] = f64::NAN;
    let e = split_gaussian(&nan, &cov(), 3).expect_err("a NaN mean is refused");
    assert_eq!(
        e.split_refusal(),
        Some(GaussianSplitRefusal::NonFiniteInput)
    );

    // A refusal does not outlive the call that raised it.
    split_gaussian(&[0.0; 6], &cov(), 3).expect("a later split succeeds");
}

#[test]
fn an_ephemeris_failure_code_names_its_variant() {
    assert_eq!(
        EphemerisFailure::from_code(1),
        EphemerisFailure::Propagation
    );
    assert_eq!(EphemerisFailure::from_code(5), EphemerisFailure::LightTime);
    assert_eq!(
        EphemerisFailure::from_code(10),
        EphemerisFailure::NoFiniteLightTimePad
    );
    assert_eq!(EphemerisFailure::from_code(99), EphemerisFailure::Other(99));
    assert_eq!(
        EphemerisFailure::from_code(1234),
        EphemerisFailure::Other(1234)
    );
}

#[test]
fn an_ades_refusal_is_the_engines_category_and_names_the_line() {
    let ctx = context();
    let err = ctx
        .read_ades("# version=2022\nnot|an|ades|row\n")
        .err()
        .expect("a data row with no header is refused");
    assert_eq!(err.code, -1, "caller input is refused with the category -1");
    assert!(err.to_string().contains("line"), "{err}");
}

const HEADER: &str = "permID|mode|stn|obsTime|ra|dec|astCat";
const ROW: &str = "433|CCD|F51|2020-01-01T00:00:00.000Z|10.0|10.0|Gaia2016";

/// What an observation file's refusal reads as: its kind, line, column and
/// value. Mutations that must fail it: swap two kinds, drop the line, read
/// the value as the column, leave a stale record after a successful read.
#[test]
fn an_ades_refusal_carries_its_kind_line_column_and_value() {
    let ctx = context();
    let refused = |text: String| {
        ctx.read_ades(&text)
            .err()
            .expect("the file is refused")
            .ades
            .expect("the refusal is typed")
    };
    let a = refused(format!("# version=2017\n{HEADER}|fooBar\n{ROW}|1\n"));
    assert_eq!(a.kind(), AdesErrorKind::UnknownColumn);
    assert_eq!(
        (a.line(), a.column(), a.value()),
        (Some(2), Some("fooBar"), None)
    );

    let a = refused(format!("# version=2017\n{ROW}\n"));
    assert_eq!(a.kind(), AdesErrorKind::DataRowWithoutHeader);
    assert_eq!((a.line(), a.column(), a.value()), (Some(2), None, None));

    let a = refused(format!("# version=2017\n{HEADER}|deprecated\n{ROW}|Y\n"));
    assert_eq!(a.kind(), AdesErrorKind::InvalidDeprecatedMark);
    assert_eq!(
        (a.line(), a.column(), a.value()),
        (Some(3), None, Some("Y"))
    );

    let bad = ROW.replace("|10.0|10.0|", "|abc|10.0|");
    let a = refused(format!("# version=2017\n{HEADER}\n{bad}\n"));
    assert_eq!(a.kind(), AdesErrorKind::ParseFloat);
    assert_eq!(
        (a.line(), a.column(), a.value()),
        (Some(3), Some("ra"), Some("abc"))
    );
    assert_eq!(a.kind().name(), "parse_float");
    assert!(a.message().contains("line 3"), "{}", a.message());

    // The 80-column twin.
    let a = refused("this is not an observation line\n".to_string());
    assert_eq!(a.kind(), AdesErrorKind::Mpc80ParseError);
    assert_eq!((a.line(), a.column()), (Some(1), None));

    // The error's own accessors read the same record.
    let e = ctx
        .read_ades(&format!("# version=2017\n{HEADER}|fooBar\n{ROW}|1\n"))
        .err()
        .unwrap();
    assert_eq!((e.line(), e.column()), (Some(2), Some("fooBar")));
    assert_eq!(e.code, -1, "the category is unchanged");

    // A later success leaves nothing behind, and a failure that is not a
    // refusal of the file's contents carries no typed cause.
    assert!(
        ctx.read_ades(&format!("# version=2017\n{HEADER}\n{ROW}\n"))
            .is_ok()
    );
    let e = ctx.read_ades("a\0b").err().unwrap();
    assert!(e.ades_error().is_none() && e.line().is_none());
}
