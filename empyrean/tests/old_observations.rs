//! Observations from before 1960 through the Rust wrapper.
//!
//! UTC does not exist before 1960-01-01, so an old observation time is read as
//! Universal Time. A fit returns every time in TDB, and each row keeps the time
//! as the record stated it (`ObservationResidual::obs_time`).
//!
//! The observations are synthetic and noise-free: a distant made-up orbit seen
//! on three UT stamps before 1960 and on UTC stamps from 1987 on. The fit, the
//! refine and the evaluation of the same rows are all checked, and the residual
//! file carries the stated time. `empyrean-py/tests/test_old_observations.py`
//! fits a like arc through Python and the command line.
//!
//! Needs the registered kernel set; fails, loudly, without it.

use std::path::PathBuf;

use empyrean::{
    Context, CoordinateState, EphemerisConfig, Epoch, Frame, ODConfig, ObservationResidual,
    ObservationStamp, Observations, ObserverEpoch, Orbit, Origin, TimeScale,
};

/// Stamps before 1960, MJD UT, whole seconds.
const OLD: [f64; 3] = [28897.03125, 34835.25, 34835.3125];
/// 1960-01-01, MJD.
const START_OF_UTC: f64 = 36934.0;

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

/// Seven stamps a year from 1987 to 2023, MJD UTC, whole seconds.
fn recent() -> Vec<f64> {
    (0..37)
        .flat_map(|y| {
            [0.0, 0.0625, 3.0, 3.0625, 9.0, 9.0625, 30.0].map(|d| 47000.0 + 370.0 * y as f64 + d)
        })
        .collect()
}

/// `MJD` as the ADES text of its calendar instant, whole seconds.
fn iso(mjd: f64) -> String {
    let secs = ((mjd - mjd.floor()) * 86400.0).round() as i64;
    // Civil date from a day count (Hinnant's algorithm), day 0 = 1970-01-01.
    let z = mjd.floor() as i64 - 40587 + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.000Z",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

fn truth() -> Orbit {
    Orbit::new(CoordinateState::keplerian(
        Epoch::from_mjd_tdb(45000.0),
        [40.0, 0.1, 10.0, 50.0, 20.0, 30.0],
        Frame::EclipticJ2000,
        Origin::SUN,
    ))
}

/// What station 568 sees of `truth`, as a PSV file read back.
fn observations(ctx: &Context) -> Observations {
    let epochs: Vec<ObserverEpoch> = OLD
        .iter()
        .map(|&t| ObserverEpoch::Ut(t))
        .chain(recent().into_iter().map(ObserverEpoch::Utc))
        .collect();
    let observers = ctx
        .get_observers_at(&["568"], &epochs, Frame::ICRF, Origin::SSB)
        .expect("observers at the stamps");
    let seen = ctx
        .generate_ephemeris(&[truth()], &observers, &EphemerisConfig::default())
        .expect("ephemeris");
    assert_eq!(seen.entries.len(), epochs.len());
    let mut psv =
        String::from("# version=2022\ntrkSub|obsID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n");
    for (k, (e, t)) in seen
        .entries
        .iter()
        .zip(OLD.into_iter().chain(recent()))
        .enumerate()
    {
        psv += &format!(
            "OLD|OLD{k:021}|CCD|568|{}|{:.10}|{:.10}|0.5|0.5|Gaia2\n",
            iso(t),
            e.ra_deg.rem_euclid(360.0),
            e.dec_deg
        );
    }
    let dir =
        std::env::temp_dir().join(format!("empyrean-old-observations-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temporary directory");
    let path = dir.join("arc.psv");
    std::fs::write(&path, psv).expect("write the arc");
    let obs = ctx
        .read_ades(path.to_str().expect("UTF-8 path"))
        .expect("read the arc");
    std::fs::remove_dir_all(&dir).expect("remove the temporary directory");
    obs
}

/// Every row is fitted to its place, in TDB, with the time as it was stated.
fn check(what: &str, rows: &[ObservationResidual]) {
    let mut stamps = Vec::new();
    for r in rows {
        assert_eq!(r.epoch.scale(), TimeScale::TDB, "{what}");
        let (stated, ahead) = match r.obs_time.expect("every row states a time") {
            ObservationStamp::Ut(t) => {
                assert!(t < START_OF_UTC, "{what}: a UT stamp at {t}");
                (t, 23.0..32.0)
            }
            ObservationStamp::Utc(t) => {
                assert!(t >= START_OF_UTC, "{what}: a UTC stamp at {t}");
                (t, 55.0..70.0)
            }
        };
        let gap = (r.epoch.mjd() - stated) * 86400.0;
        assert!(
            ahead.contains(&gap),
            "{what}: TDB is {gap} s ahead at {stated}"
        );
        assert!(
            r.ra_residual_arcsec.abs() < 1e-3 && r.dec_residual_arcsec.abs() < 1e-3,
            "{what}: residual ({}, {}) arcsec at {stated}",
            r.ra_residual_arcsec,
            r.dec_residual_arcsec
        );
        stamps.push(stated);
    }
    stamps.sort_by(f64::total_cmp);
    let want: Vec<f64> = OLD.into_iter().chain(recent()).collect();
    assert_eq!(stamps.len(), want.len(), "{what}");
    for (a, b) in stamps.iter().zip(&want) {
        assert!((a - b).abs() < 1e-8, "{what}: stated {a}, written {b}");
    }
}

#[test]
fn rows_from_before_1960_are_fitted_refined_and_evaluated() {
    let ctx = context();
    let obs = observations(&ctx);
    let config = ODConfig::default();

    let results = ctx.determine(&obs, None, &config).expect("determine");
    let entry = results.iter().next().expect("one object");
    let fit = entry
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the fit did not deliver: {}", f.message));
    check("determine", &fit.residuals);
    assert_eq!(fit.orbit.state.epoch.scale(), TimeScale::TDB);
    assert_eq!(fit.fit_epoch.scale(), TimeScale::TDB);

    let refined = ctx.refine(&fit.orbit, &obs, &config).expect("refine");
    check("refine", &refined.residuals);
    let evaluated = ctx.evaluate(&truth(), &obs, &config).expect("evaluate");
    check("evaluate", &evaluated.residuals);

    let path = std::env::temp_dir().join(format!("empyrean-old-rows-{}.csv", std::process::id()));
    empyrean::write_residuals_csv(&path, &fit.residuals).expect("write csv");
    let text = std::fs::read_to_string(&path).expect("read csv");
    std::fs::remove_file(&path).expect("remove the file");
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().expect("a header").split(',').collect();
    let at = |name: &str| head.iter().position(|h| *h == name).expect("the column");
    let (scale, stated) = (at("time_scale"), at("obs_time_mjd"));
    for (line, r) in lines.zip(&fit.residuals) {
        let cells: Vec<&str> = line.split(',').collect();
        let (name, mjd) = match r.obs_time.expect("a stated time") {
            ObservationStamp::Ut(t) => ("ut", t),
            ObservationStamp::Utc(t) => ("utc", t),
        };
        assert_eq!(cells[scale], name);
        assert_eq!(cells[stated].parse::<f64>().expect("an MJD"), mjd);
    }
}
