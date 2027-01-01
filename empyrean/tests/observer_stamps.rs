//! Observers built from UTC and UT stamps through the Rust wrapper.
//!
//! The rows of one request (two codes, a UTC stamp, a UT stamp and a TDB
//! epoch) are compared with the recorded ones, taken where the C ABI test
//! `a_stamped_epoch_is_the_observer_core_builds_from_the_stamp` proves them
//! equal to core's observers, computed live there. The Python test holds the
//! same numbers.

use std::path::PathBuf;

use empyrean::{Context, Frame, ObservationStamp, ObserverEpoch, Origin};

/// An observer row: its TDB epoch, its position in au and velocity in au/day,
/// and its observing night (-1 for none).
type Row = (f64, [f64; 3], [f64; 3], i32);

/// The rows, where the C ABI test proves them equal to core's.
const ROWS: [Row; 6] = [
    (
        60000.500800755704,
        [-0.9152945633437611, 0.3646560724294418, 0.15831172118448186],
        [
            -0.007190189286948115,
            -0.014526013479596641,
            -0.006297510036051347,
        ],
        -1,
    ),
    (
        35000.25035868326,
        [
            1.0020820285676262,
            -0.12313047052717459,
            -0.053586163375907055,
        ],
        [
            0.001975824618138014,
            0.015586901257447376,
            0.00675966503436229,
        ],
        -1,
    ),
    (
        60001.0,
        [-0.918849261150356, 0.35739104578257935, 0.15516209479405108],
        [
            -0.007051340419033184,
            -0.014580513040921932,
            -0.006321118676136755,
        ],
        -1,
    ),
    (
        60000.500800755704,
        [-0.9152984737574575, 0.3646193706085406, 0.1582904222877536],
        [
            -0.0069589584250087655,
            -0.014550351077151247,
            -0.006298025282595389,
        ],
        20230224,
    ),
    (
        35000.25035868326,
        [1.00211801480649, -0.1231218940549995, -0.05360731503617387],
        [
            0.0019217913712256752,
            0.01581304406194645,
            0.0067594312059280764,
        ],
        19540914,
    ),
    (
        60001.0,
        [-0.9188455763768612, 0.3574277597600575, 0.1551407766258226],
        [
            -0.007282656374267883,
            -0.014556997848365763,
            -0.006320603183951775,
        ],
        20230225,
    ),
];

/// How far a coordinate may sit from the recorded one, relative: another
/// processor or math library rounds the last digits differently.
const BAND: f64 = 1e-9;

/// The same for an epoch, in days (about ten microseconds).
const EPOCH_BAND: f64 = 1e-10;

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

#[test]
fn a_stamp_reaches_the_observer_and_is_kept() {
    let ctx = context();
    let epochs = [
        ObserverEpoch::Utc(60000.5),
        ObserverEpoch::Ut(35000.25),
        ObserverEpoch::Tdb(60001.0),
    ];
    let rows = ctx
        .get_observers_at(&["500", "W84"], &epochs, Frame::ICRF, Origin::SSB)
        .expect("observers at stamps");
    assert_eq!(rows.len(), 6);
    for (i, (r, (epoch, position, velocity, night))) in rows.iter().zip(&ROWS).enumerate() {
        let got = r.epoch.mjd_tdb().expect("a TDB epoch");
        assert!(
            (got - epoch).abs() <= EPOCH_BAND,
            "row {i}: epoch {got}, recorded {epoch}"
        );
        let got = r.position.iter().chain(&r.velocity);
        for (k, (g, w)) in got.zip(position.iter().chain(velocity)).enumerate() {
            assert!(
                (g - w).abs() <= BAND * w.abs(),
                "row {i}: coordinate {k} is {g}, recorded {w}"
            );
        }
        assert_eq!(r.observing_night, *night, "row {i}");
    }
    // The stamp is the stamp stated, per row, and only the stamped rows keep one.
    for (j, want) in [
        Some(ObservationStamp::Utc(60000.5)),
        Some(ObservationStamp::Ut(35000.25)),
        None,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(rows[j].stamp, want);
        assert_eq!(rows[3 + j].stamp, want);
    }
}

#[test]
fn an_unfit_stamp_is_refused_by_name() {
    let ctx = context();
    for (at, needle) in [
        (ObserverEpoch::Utc(35000.0), "UTC stamp"),
        (ObserverEpoch::Ut(60000.0), "UT stamp"),
        (ObserverEpoch::Utc(f64::NAN), "UTC stamp"),
    ] {
        let err = ctx
            .get_observers_at(&["500"], &[at], Frame::ICRF, Origin::SSB)
            .expect_err("the stamp is refused");
        assert_eq!(err.code, -1, "{at:?}");
        assert!(err.to_string().contains(needle), "{err}");
    }
}

/// The TDB request of `get_observers_at` is `get_observers`, bit for bit.
#[test]
fn a_tdb_epoch_through_the_stamped_call_is_the_unstamped_call() {
    let ctx = context();
    let a = ctx
        .get_observers(
            &["500", "W84"],
            &[empyrean::Epoch::from_mjd_tdb(60001.0)],
            Frame::ICRF,
            Origin::SSB,
        )
        .expect("get_observers");
    let b = ctx
        .get_observers_at(
            &["500", "W84"],
            &[ObserverEpoch::Tdb(60001.0)],
            Frame::ICRF,
            Origin::SSB,
        )
        .expect("get_observers_at");
    assert_eq!(a, b);
}
