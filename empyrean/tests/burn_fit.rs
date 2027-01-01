//! A burn is fitted from a seed orbit and its record: solved, considered and
//! held, in either frame; the orbit that comes back flies as it was fitted
//! only with its record.
//!
//! The craft is synthetic (`burn_scenario`): one zero-thrust arc whose
//! \\(\Delta v\\) correction is the burn, seen before and after it. The tests
//! need the registered kernel set and fail, loudly, without it.

mod burn_scenario;

use burn_scenario::*;
use empyrean::{DetermineResult, Frame, ParamDisposition, PropagationConfig, ThrustParams};

fn fit(frame: Frame, burn: ParamDisposition) -> DetermineResult {
    let ctx = context();
    let obs = observations(&ctx);
    ctx.refine(&seed(frame, true, true), &obs, &config(burn))
        .unwrap_or_else(|e| panic!("the burn fits in {frame:?}: {}", e.message))
}

/// The solved burn and its sigma per component, as the fit states them.
fn solved(f: &DetermineResult) -> ([f64; 3], [f64; 3]) {
    let record = f.orbit.thrust.as_ref().expect("the delivered record");
    let block = f.thrust_correction_covariances[0].expect("a solved burn's posterior");
    (
        record.dv_corrections[0],
        std::array::from_fn(|k| block[k][k].sqrt()),
    )
}

/// A solved burn is recovered within 3 sigma of the truth, excludes zero, and
/// comes back in the frame the record named, in the record, in the result and
/// beside its covariance. The two frames give one burn in space.
#[test]
fn a_solved_burn_comes_back_in_the_frame_of_its_record() {
    let mut in_icrf = Vec::new();
    for frame in [Frame::ICRF, Frame::EclipticJ2000] {
        let f = fit(frame, ParamDisposition::Solved);
        assert_eq!(f.dv_frame, Some(frame), "the result's frame");
        let record = f.orbit.thrust.as_ref().expect("the delivered record");
        assert_eq!(record.dv_frame, Some(frame), "the record's own frame");
        assert_eq!(record.arcs.len(), 1);
        assert_eq!(f.orbit_dv_corrections, record.dv_corrections);
        assert_eq!(f.dispositions.thrust[0], ParamDisposition::Solved);
        let (v, sigma) = solved(&f);
        let truth = match frame {
            Frame::ICRF => TRUTH_BURN_ICRF,
            _ => icrf_to_ecliptic(TRUTH_BURN_ICRF),
        };
        for k in 0..3 {
            let pull = (v[k] - truth[k]) / sigma[k];
            assert!(pull.abs() <= 3.0, "{frame:?} axis {k}: pull {pull}");
            assert!(
                v[k].abs() > 3.0 * sigma[k],
                "{frame:?} axis {k} excludes zero"
            );
        }
        // The result's m/s array is the same burn.
        let dv = f.thrust_delta_m_per_s[0].expect("the solved burn in m/s");
        let au_day_to_m_s = 149_597_870_700.0 / 86_400.0;
        for k in 0..3 {
            assert!(
                (dv[k] - v[k] * au_day_to_m_s).abs() <= 1e-9 * dv[k].abs().max(1.0),
                "axis {k}: {} against {}",
                dv[k],
                v[k] * au_day_to_m_s
            );
        }
        let icrf = match frame {
            Frame::ICRF => v,
            _ => ecliptic_to_icrf(v),
        };
        in_icrf.push((icrf, sigma));
    }
    let ((a, sigma), (b, _)) = (in_icrf[0], in_icrf[1]);
    for k in 0..3 {
        let apart = (a[k] - b[k]).abs() / sigma[k];
        assert!(
            apart <= 1e-3,
            "axis {k}: the frames' burns are {apart} sigma apart"
        );
    }
}

/// The delivered orbit, flown with its record, passes through the
/// observations the fit used; flown without the burn it does not.
#[test]
fn the_fitted_orbit_flies_through_the_observations_with_its_record() {
    let ctx = context();
    let obs = observations(&ctx);
    let cfg = config(ParamDisposition::Solved);
    let f = fit(Frame::ICRF, ParamDisposition::Solved);
    let again = ctx
        .evaluate(&f.orbit, &obs, &cfg)
        .expect("the fitted orbit evaluates");
    assert_eq!(again.residuals.len(), f.residuals.len());
    let gap = again
        .residuals
        .iter()
        .zip(&f.residuals)
        .map(|(a, b)| {
            (a.ra_residual_arcsec - b.ra_residual_arcsec)
                .abs()
                .max((a.dec_residual_arcsec - b.dec_residual_arcsec).abs())
        })
        .fold(0.0, f64::max);
    assert!(
        gap <= 1e-6,
        "the evaluated residuals are the fit's ({gap} arcsec)"
    );
    assert!(
        f.summary.rms_ra_arcsec < 0.45 && f.summary.rms_dec_arcsec < 0.45,
        "the fit passes through 0.3 arcsec astrometry: {} {}",
        f.summary.rms_ra_arcsec,
        f.summary.rms_dec_arcsec
    );
    // The same state with its burn dropped (record and axes) is ballistic.
    let mut ballistic = f.orbit.clone();
    ballistic.thrust = None;
    ballistic.covariance = None;
    let flown = ctx
        .evaluate(&ballistic, &obs, &config(ParamDisposition::Fixed))
        .expect("the ballistic orbit evaluates");
    assert!(
        flown.summary.rms_ra_arcsec > 3.0 * f.summary.rms_ra_arcsec,
        "without its burn the orbit misses the tracking after it ({} against {})",
        flown.summary.rms_ra_arcsec,
        f.summary.rms_ra_arcsec
    );
}

/// A considered burn is held where it was given, not estimated, and its prior
/// reaches the state's posterior: wider than the same fit holding the burn
/// fixed.
#[test]
fn a_considered_burn_is_held_and_widens_the_state() {
    let ctx = context();
    let obs = observations(&ctx);
    let considered = fit(Frame::ICRF, ParamDisposition::Considered);
    assert_eq!(
        considered.dispositions.thrust[0],
        ParamDisposition::Considered
    );
    assert!(considered.thrust_delta_m_per_s.iter().all(Option::is_none));
    assert!(
        considered
            .thrust_correction_covariances
            .iter()
            .all(Option::is_none)
    );
    let held = considered
        .orbit
        .thrust
        .as_ref()
        .expect("the record as given");
    assert_eq!(held.dv_corrections, vec![[0.0; 3]]);
    let fixed = ctx
        .refine(
            &seed(Frame::ICRF, false, true),
            &obs,
            &config(ParamDisposition::Fixed),
        )
        .expect("the same fit holding the burn fixed");
    let trace = |c: &[[f64; 6]; 6]| (0..3).map(|i| c[i][i]).sum::<f64>();
    assert!(
        trace(&considered.covariance) > 1.5 * trace(&fixed.covariance),
        "the burn's prior widens the position posterior: {:e} against {:e}",
        trace(&considered.covariance),
        trace(&fixed.covariance)
    );
}

/// An orbit that solved a burn is flown with its record. Without it the
/// engine refuses the joint's burn axes by name; with it, the orbit flies
/// the burn, and a ballistic flight of the same state does not.
/// A seeded determination whose burn variance rides the seed, under the
/// default seed prior, is refused with the prior it needs named; under
/// `SeedPrior::Parameters` it is solved with that variance.
#[test]
fn a_declared_burn_variance_under_the_default_seed_prior_is_refused_by_name() {
    let ctx = context();
    let obs = observations(&ctx);
    let seeds = [seed(Frame::ICRF, true, true)];
    let default_prior = config(ParamDisposition::Solved);
    assert_eq!(default_prior.seed_prior, empyrean::SeedPrior::StartingPoint);
    let refused = ctx
        .determine(&obs, Some(&seeds), &default_prior)
        .expect("the batch runs; the object's failure is its row");
    assert_eq!(
        refused.delivered_count(),
        0,
        "nothing is solved with the variance dropped"
    );
    let message = refused
        .failures()
        .next()
        .expect("the object failed")
        .message
        .clone();
    assert!(message.contains("seed_prior = parameters"), "{message}");

    let mut parameters = config(ParamDisposition::Solved);
    parameters.seed_prior = empyrean::SeedPrior::Parameters;
    let solved = ctx
        .determine(&obs, Some(&seeds), &parameters)
        .expect("determine under parameters");
    assert_eq!(solved.delivered_count(), 1);
}

#[test]
fn a_fitted_orbit_is_flown_with_its_record_or_refused() {
    let ctx = context();
    let f = fit(Frame::ICRF, ParamDisposition::Solved);
    // The fit is delivered at its last observation, after the burn: flown back
    // to a date before the burn, the orbit crosses it.
    let epochs = [empyrean::Epoch::from_mjd_tdb(T0 + 10.0)];
    let cfg = PropagationConfig::default();

    let mut bare = f.orbit.clone();
    bare.thrust = None;
    let refused = ctx
        .propagate(&[bare], &epochs, &cfg)
        .expect("the batch returns, the orbit fails");
    assert!(refused.states.is_empty(), "no row is delivered for it");
    let msg = match &refused.outcomes[0] {
        empyrean::OrbitOutcome::Failed { message, .. } => message.clone(),
        other => panic!("the orbit flew without its record: {other:?}"),
    };
    assert!(
        msg.contains("thrust[0]") && msg.contains("no ThrustParams"),
        "the joint's burn axes with no record are named: {msg}"
    );

    let with_record = ctx
        .propagate(std::slice::from_ref(&f.orbit), &epochs, &cfg)
        .expect("the fitted orbit flies with its record");
    assert_eq!(with_record.states.len(), 1);
    let record: &ThrustParams = f.orbit.thrust.as_ref().unwrap();
    let mut ballistic = f.orbit.clone();
    ballistic.covariance = None;
    ballistic.thrust = Some(ThrustParams::new(record.arcs.clone()));
    let flown = ctx
        .propagate(&[ballistic], &epochs, &cfg)
        .expect("the burn-free flight");
    let (p, q) = (with_record.states[0].position, flown.states[0].position);
    let gap = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
    assert!(gap > 1e-5, "the solved burn moves the orbit by {gap} au");
}

// ----- the C ABI ---------------------------------------------------------------

/// The C client's lines (`key v v ...`, `%.17g`) as the f64 bit patterns they
/// read back to.
fn c_lines(out: &str) -> std::collections::BTreeMap<String, Vec<f64>> {
    out.lines()
        .map(|l| {
            let mut it = l.split_whitespace();
            let key = it.next().expect("a key").to_string();
            (
                key,
                it.map(|v| v.parse::<f64>().expect("a number")).collect(),
            )
        })
        .collect()
}

/// The directory of the library the wrapper itself loads, so the two clients
/// run one engine.
fn lib_dir() -> std::path::PathBuf {
    let lib = std::env::var("EMPYREAN_LIB").expect("EMPYREAN_LIB must name the built libempyrean");
    let lib = std::path::PathBuf::from(lib);
    assert!(
        lib.is_file(),
        "EMPYREAN_LIB={} is not a file",
        lib.display()
    );
    lib.parent().expect("a directory").to_path_buf()
}

/// Run the raw C client on the craft: the same seed, record and settings as
/// the wrapper's, through `empyrean_refine` alone.
fn run_c(frame: &str, burn: &str) -> std::collections::BTreeMap<String, Vec<f64>> {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let source = manifest.join("../empyrean-c/tests/c/burn_fit.c");
    let include = manifest.join("../include");
    let lib = lib_dir();
    let exe = std::env::temp_dir().join(format!("empyrean_burn_fit_c_{}", std::process::id()));
    let compile = std::process::Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()))
        .args(["-std=c11", "-Wall", "-Werror", "-I"])
        .arg(&include)
        .arg(&source)
        .arg("-L")
        .arg(&lib)
        .arg("-lempyrean")
        .arg(format!("-Wl,-rpath,{}", lib.display()))
        .arg("-lm")
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("run the C compiler");
    assert!(
        compile.status.success(),
        "the C client did not compile:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let data = std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR");
    let run = std::process::Command::new(&exe)
        .arg(data)
        .arg(fixture_path())
        .arg(frame)
        .arg(burn)
        .env("EMPYREAN_OFFLINE", "1")
        .output()
        .expect("run the C client");
    let _ = std::fs::remove_file(&exe);
    assert!(
        run.status.success(),
        "the C client failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
    c_lines(&String::from_utf8_lossy(&run.stdout))
}

fn assert_bits(what: &str, c: &[f64], rust: &[f64]) {
    assert_eq!(c.len(), rust.len(), "{what}: length");
    for (k, (a, b)) in c.iter().zip(rust).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}[{k}]: C {a:e} against Rust {b:e}"
        );
    }
}

/// The C ABI and the wrapper solve the same burn to the last bit: the
/// corrections, their frame, their covariance and the fitted state, solved
/// and considered, in either frame.
#[test]
fn the_c_abi_and_the_wrapper_fit_the_same_burn_bit_for_bit() {
    for (frame, name) in [
        (Frame::ICRF, "icrf"),
        (Frame::EclipticJ2000, "ecliptic_j2000"),
    ] {
        for (burn, label) in [
            (ParamDisposition::Solved, "solved"),
            (ParamDisposition::Considered, "considered"),
        ] {
            let f = fit(frame, burn);
            let c = run_c(name, label);
            let what = format!("{name} {label}");
            let record = f.orbit.thrust.as_ref().expect("the record");
            assert_bits(
                &format!("{what} corrections"),
                &c["corrections"],
                &record.dv_corrections[0],
            );
            // The C result names the frame of a burn it solved; a fit that only
            // considered its burn names none, and the record keeps the caller's.
            let want_frame = match (burn, name) {
                (ParamDisposition::Solved, "icrf") => 1.0,
                (ParamDisposition::Solved, _) => 2.0,
                _ => 0.0,
            };
            assert_eq!(c["dv_frame"], vec![want_frame], "{what}: the frame code");
            assert_eq!(record.dv_frame, Some(frame), "{what}: the record's frame");
            let s = f.orbit.state.elements;
            assert_bits(&format!("{what} state"), &c["state"], &s);
            if burn == ParamDisposition::Solved {
                let block = f.thrust_correction_covariances[0].expect("the posterior block");
                let flat: Vec<f64> = block.iter().flatten().copied().collect();
                assert_bits(
                    &format!("{what} burn covariance"),
                    &c["burn_covariance"],
                    &flat,
                );
                assert_bits(
                    &format!("{what} m/s"),
                    &c["delta_m_per_s"],
                    &f.thrust_delta_m_per_s[0].expect("m/s"),
                );
            }
            assert_bits(
                &format!("{what} rms"),
                &c["rms"],
                &[f.summary.rms_ra_arcsec, f.summary.rms_dec_arcsec],
            );
        }
    }
}
