//! A fit transported past a real possible destruction (an encounter that may
//! have destroyed the object), through the Rust wrapper: a captured object (a
//! geocentre ellipse, perigee 100 km above the surface, apogee 100,000 km)
//! observed six times over 2.4 hours about its apogee from three stations in
//! turn, fitted state only at first order and asked for 2.5 days on, past two
//! perigees (one capture, one encounter).
//!
//! The delivery lists the capture once, named at its first perigee, with the
//! best estimate below the bound. The C ABI test
//! `possible_destruction_fit_parity` proves the record equal to core's to the
//! bit; the Python test holds the same numbers, and the command line, which
//! takes no seed, is compared with the library. `EMPYREAN_PRINT_PLAN_FACTS=1`
//! prints them.

use empyrean::{
    Context, CoordinateState, Delivery, Epoch, Frame, ODConfig, Orbit, Origin, OutputEpoch,
    SolveForParams,
};

const T_CA: f64 = 61000.0;
const KM_PER_AU: f64 = 149_597_870.7;
const S_PER_DAY: f64 = 86_400.0;
const EARTH_AT_CA: [f64; 6] = [
    0.5119093340356751,
    0.7683264521306622,
    0.3332051931452285,
    -0.014957728442476571,
    0.008175290807707482,
    0.0035438714321431065,
];

/// The six observations, read off the truth orbit's own ephemeris.
const ARC: &str = concat!(
    "# version=2022\n",
    "permID|mode|stn|obsTime|ra|dec|rmsRA|rmsDec\n",
    "captured|CCD|F51|2025-11-20T22:46:50.817134078Z|175.041846597|-1.322432365|0.3|0.3\n",
    "captured|CCD|G96|2025-11-20T23:15:38.817133801Z|176.335297183|-1.897498394|0.3|0.3\n",
    "captured|CCD|I41|2025-11-20T23:44:26.817133524Z|177.067446486|-1.942468774|0.3|0.3\n",
    "captured|CCD|F51|2025-11-21T00:13:14.817133248Z|176.923426341|-1.288625664|0.3|0.3\n",
    "captured|CCD|G96|2025-11-21T00:42:02.817132343Z|179.074672904|-1.870111263|0.3|0.3\n",
    "captured|CCD|I41|2025-11-21T01:10:50.817132695Z|179.801044610|-1.920810640|0.3|0.3\n",
);

/// The destruction probability the fit states, pinned: the first perigee's
/// epoch (MJD TDB), the best estimate and the bound.
const PINNED: [f64; 3] = [61000.707502322206, 0.1186232411208149, 0.1219261150721459];

fn seed() -> Orbit {
    let e = EARTH_AT_CA;
    let mu = 398_600.441_8_f64;
    let (r_p, r_a) = (6378.137 + 100.0, 100_000.0_f64);
    let a = 0.5 * (r_p + r_a);
    let v_a = (mu * (2.0 / r_a - 1.0 / a)).sqrt() * S_PER_DAY / KM_PER_AU;
    let mut cov = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        cov[i][i] = (1000.0 / KM_PER_AU).powi(2);
        cov[i + 3][i + 3] = (1.0e-3 * S_PER_DAY / KM_PER_AU).powi(2);
    }
    Orbit::new(
        CoordinateState::cartesian(
            Epoch::from_mjd_tdb(T_CA),
            [e[0] - r_a / KM_PER_AU, e[1], e[2], e[3], e[4] - v_a, e[5]],
            Frame::ICRF,
            Origin::SSB,
        )
        .with_covariance(cov),
    )
    .with_orbit_id("captured")
    .with_object_id("captured")
}

#[test]
fn a_fit_past_a_captured_objects_perigees_states_both_probabilities() {
    let ctx = Context::from_data_dir(None).expect("the registered data directory");
    let obs = ctx.read_ades(ARC).expect("the arc reads");
    let cfg = ODConfig {
        solve_for: SolveForParams::StateOnly,
        output_epoch: OutputEpoch::Epoch(Epoch::from_mjd_tdb(T_CA + 2.5)),
        ..ODConfig::default()
    };
    let results = ctx
        .determine(&obs, Some(&[seed()]), &cfg)
        .expect("determine");
    let fit = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the fit did not deliver: {}", f.message));
    let Delivery::Transported {
        possible_destructions,
        ..
    } = &fit.delivery
    else {
        panic!("a transported delivery, got {:?}", fit.delivery);
    };
    assert_eq!(
        possible_destructions.len(),
        1,
        "one capture: {possible_destructions:?}"
    );
    let l = possible_destructions[0];
    assert_eq!(l.body, Origin::EARTH);
    let epoch = l.encounter_epoch.mjd_tdb().unwrap();
    if std::env::var("EMPYREAN_PRINT_PLAN_FACTS").is_ok() {
        println!(
            "FACTS destruction [{epoch:?}, {:?}, {:?}]",
            l.destruction_probability, l.destruction_probability_upper
        );
    }
    assert!((epoch - (T_CA + 0.7076)).abs() < 1e-3, "{epoch}");
    assert!(
        l.destruction_probability > 0.0176
            && l.destruction_probability < l.destruction_probability_upper
    );
    for (got, want) in [
        epoch,
        l.destruction_probability,
        l.destruction_probability_upper,
    ]
    .iter()
    .zip(PINNED)
    {
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{got} against {want}"
        );
    }
}

/// The same arc under `Auto`: the transported row is Monte Carlo, the gate was
/// closed, and the climb names the capture's perigee with the best estimate
/// below the bound.
#[test]
fn an_auto_fit_past_a_capture_climbs_with_the_estimate_below_the_bound() {
    use empyrean::AutoClimbTrigger;
    let ctx = Context::from_data_dir(None).expect("the registered data directory");
    let obs = ctx.read_ades(ARC).expect("the arc reads");
    let cfg = ODConfig {
        solve_for: SolveForParams::StateOnly,
        output_epoch: OutputEpoch::Epoch(Epoch::from_mjd_tdb(T_CA + 2.5)),
        uncertainty_method: empyrean::UncertaintyMethod::auto(),
        ..ODConfig::default()
    };
    let results = ctx
        .determine(&obs, Some(&[seed()]), &cfg)
        .expect("determine");
    let fit = results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the fit did not deliver: {}", f.message));
    let Delivery::Transported {
        auto_basis,
        possible_destructions,
        ..
    } = &fit.delivery
    else {
        panic!("a transported delivery, got {:?}", fit.delivery);
    };
    let basis = auto_basis.as_ref().expect("an Auto fit states its basis");
    let Some(AutoClimbTrigger::RowsPastPossibleDestruction {
        destruction_probability,
        destruction_probability_upper,
        ..
    }) = basis.climb.as_ref()
    else {
        panic!("the row climbs: {basis:?}");
    };
    assert!(destruction_probability < destruction_probability_upper);
    for (got, want) in [*destruction_probability, *destruction_probability_upper]
        .iter()
        .zip([PINNED[1], PINNED[2]])
    {
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{got} {want}"
        );
    }
    assert_eq!(possible_destructions.len(), 1);
}
