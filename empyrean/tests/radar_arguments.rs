//! Radar rows through the wrapper's `refine`, `evaluate` and `Session`: one
//! object with optical and radar rows, the one-shot and the built-system
//! calls equal to the last bit, a radar row moved by ten sigma seen, and no
//! radar giving the optical-only bits. The C ABI test proves the same calls
//! equal to core's own.

use std::path::PathBuf;

use empyrean::{BuiltSystem, Context, ForceModelTier, ODConfig, Observations, Session};

const DELAYS: [f64; 4] = [97.414680, 96.916238, 96.602469, 96.508365];
const SIGMA_SECONDS: f64 = 1.0e-6;

fn context() -> Context {
    let dir = PathBuf::from(
        std::env::var("EMPYREAN_DATA_DIR").expect("EMPYREAN_DATA_DIR must name the kernel set"),
    );
    Context::from_data_dir(Some(&dir)).expect("the registered kernel set loads")
}

fn apophis_with_radar(delays: [f64; 4]) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../empyrean-py/tests/fixtures/99942_apophis_multiapp.psv");
    let text = std::fs::read_to_string(path).expect("read the fixture");
    let mut out: Vec<String> = text
        .lines()
        .enumerate()
        .filter(|(i, l)| {
            *i < 2
                || ["|2012-12", "|2013-01", "|2013-02"]
                    .iter()
                    .any(|m| l.contains(m))
        })
        .map(|(_, l)| l.to_string())
        .collect();
    out.push("# radar".into());
    out.push("permID |trx |rcv |obsTime                |delay       |rmsDelay|com|frq".into());
    let times = [
        "2013-01-03T16:00:00Z",
        "2013-01-05T16:10:00Z",
        "2013-01-07T16:20:00Z",
        "2013-01-09T16:30:00Z",
    ];
    for (t, d) in times.iter().zip(delays) {
        out.push(format!(
            "99942|251 |251 |{t:<22}|{d:>12.9}|1.000   |  1|2380."
        ));
    }
    out.join("\n") + "\n"
}

fn bits(o: &empyrean::Orbit) -> Vec<u64> {
    o.state.elements.iter().map(|v| v.to_bits()).collect()
}

fn radar_residuals(rows: &[empyrean::ObservationResidual]) -> Vec<(f64, f64)> {
    rows.iter()
        .filter_map(|r| r.radar.as_ref().map(|x| (x.residual, x.chi2)))
        .collect()
}

#[test]
fn refine_and_evaluate_take_radar_rows_and_see_a_ten_sigma_row() {
    // Fit results are large; the debug build of this test needs a roomy stack.
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

fn body() {
    let ctx = context();
    let obs = ctx.read_ades(&apophis_with_radar(DELAYS)).expect("reads");
    assert_eq!(obs.radar_len(), 4);
    let cfg = ODConfig::default();
    let seed = ctx
        .determine(&obs, None, &cfg)
        .expect("determine")
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .expect("delivered")
        .orbit
        .with_object_id("99942");

    // refine: one-shot equals the built-system call to the last bit.
    let one = ctx.refine(&seed, &obs, &cfg).expect("refine");
    let handle = BuiltSystem::new_for_od(&ctx, ForceModelTier::Standard).expect("handle");
    let via = handle
        .refine(&ctx, &seed, &obs, &cfg)
        .expect("handle refine");
    assert_eq!(bits(&one.orbit), bits(&via.orbit));
    assert_eq!(
        one.summary.num_radar_selected + one.summary.num_radar_rejected,
        4
    );
    assert_eq!(
        radar_residuals(&one.residuals).len(),
        4,
        "radar rows are delivered"
    );

    // No radar: the optical-only bits, and the radar moves the fit.
    let optical_only = Observations::from_arrays(&obs.iter().collect::<Vec<_>>(), &[]).unwrap();
    let none = ctx
        .refine(&seed, &optical_only, &cfg)
        .expect("refine optical");
    assert_ne!(
        bits(&none.orbit),
        bits(&one.orbit),
        "the radar rows reach the fit"
    );
    assert_eq!(
        none.summary.num_radar_selected + none.summary.num_radar_rejected,
        0
    );

    // evaluate: a row moved by ten sigma is seen, on both entry points.
    let base = ctx.evaluate(&seed, &obs, &cfg).expect("evaluate");
    let moved_obs = {
        let mut d = DELAYS;
        d[0] += 10.0 * SIGMA_SECONDS;
        ctx.read_ades(&apophis_with_radar(d)).expect("reads")
    };
    let moved = ctx
        .evaluate(&seed, &moved_obs, &cfg)
        .expect("evaluate moved");
    let via_moved = handle
        .evaluate(&ctx, &seed, &moved_obs, &cfg)
        .expect("handle evaluate");
    let (b, m, v) = (
        radar_residuals(&base.residuals),
        radar_residuals(&moved.residuals),
        radar_residuals(&via_moved.residuals),
    );
    assert_eq!(b.len(), 4);
    assert_eq!(
        m.iter().map(|x| x.0.to_bits()).collect::<Vec<_>>(),
        v.iter().map(|x| x.0.to_bits()).collect::<Vec<_>>(),
        "the built system equals the one-shot"
    );
    assert!((m[0].0 - b[0].0 - 10.0 * SIGMA_SECONDS).abs() < 1.0e-9);
    assert!(m[0].1 > b[0].1 + 20.0);
    assert!(moved.summary.radar_chi2 > base.summary.radar_chi2 + 20.0);

    // Refusals, by name.
    let radar_only = Observations::from_arrays(&[], &obs.radar()).unwrap();
    let e = ctx.refine(&seed, &radar_only, &cfg).unwrap_err();
    assert!(e.message.to_lowercase().contains("radar"), "{}", e.message);
    let foreign = seed.clone().with_object_id("433");
    let e = ctx.refine(&foreign, &obs, &cfg).unwrap_err();
    assert!(e.message.contains("radar row 0"), "{}", e.message);
    let e = ctx.evaluate(&foreign, &obs, &cfg).unwrap_err();
    assert!(e.message.contains("radar row 0"), "{}", e.message);

    // A session counts the optical rows, then the radar rows.
    let mut session = Session::new(obs, cfg.clone()).expect("session");
    assert_eq!(session.n_observations(), moved_obs.len() + 4);
    session.mask(moved_obs.len()).expect("a radar row masks");
    assert_eq!(session.n_masked(), 1);
    let refit = session.refine(&ctx).expect("the session refits");
    assert_eq!(
        refit.summary.num_radar_selected + refit.summary.num_radar_rejected,
        3,
        "the masked radar row is out of the fit"
    );
}
