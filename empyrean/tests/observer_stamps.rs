//! Observers built from UTC and UT stamps through the Rust wrapper.
//!
//! The rows of one request (two codes, a UTC stamp, a UT stamp and a TDB
//! epoch) are digested field by field, stamp included, and compared with the
//! digest the C ABI test `a_stamped_epoch_is_the_observer_core_builds_from_the_stamp`
//! proves equal to core's observers, computed live there. The Python test pins
//! the same digest.

use std::path::PathBuf;

use empyrean::{Context, Frame, ObservationStamp, ObserverEpoch, Origin};

/// The digest proven equal to core's by the C ABI test.
const PINNED: u64 = 0x5f36ab5117674671;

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
    let mut h: u64 = 0xcbf29ce484222325;
    let mut eat = |v: u64| {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for r in &rows {
        let (scale, mjd) = match r.stamp {
            None => (0u64, 0.0),
            Some(ObservationStamp::Utc(m)) => (1, m),
            Some(ObservationStamp::Ut(m)) => (2, m),
        };
        for v in [
            r.epoch.mjd_tdb().expect("a TDB epoch"),
            r.position[0],
            r.position[1],
            r.position[2],
            r.velocity[0],
            r.velocity[1],
            r.velocity[2],
            mjd,
        ] {
            eat(v.to_bits());
        }
        eat(r.observing_night as i64 as u64);
        eat(scale);
    }
    if std::env::var("EMPYREAN_PRINT_DIGESTS").is_ok() {
        println!("OBSERVER_STAMP_DIGEST {h:#018x}");
    }
    assert_eq!(h, PINNED, "the wrapper's observers are not core's");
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
