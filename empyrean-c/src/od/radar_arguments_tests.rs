//! Radar rows through `empyrean_refine`, `empyrean_evaluate` and their
//! built-system twins: one object with optical and radar rows is refined and
//! evaluated, the results equal core's own to the last bit, a radar row moved
//! by ten sigma is seen, and a call with no radar gives the bits it gave
//! before the arguments existed.

use super::tests::{refeed_orbit, standard_od_config};
use super::*;
use crate::testing::context_or_skip;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../empyrean-py/tests/fixtures/99942_apophis_multiapp.psv"
);

/// What the 2012-2013 optical arc of the fixture predicts for four Arecibo
/// delays (seconds), each with a stated sigma of one microsecond.
pub(crate) const DELAYS: [f64; 4] = [97.414680, 96.916238, 96.602469, 96.508365];
const SIGMA_SECONDS: f64 = 1.0e-6;

/// The fixture's optical rows of Dec 2012 to Feb 2013 plus four radar delays.
pub(crate) fn apophis_with_radar(delays: [f64; 4]) -> String {
    let text = std::fs::read_to_string(FIXTURE).expect("read the Apophis fixture");
    let mut out: Vec<String> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let keep = i < 2
            || ["|2012-12", "|2013-01", "|2013-02"]
                .iter()
                .any(|m| line.contains(m));
        if keep {
            out.push(line.to_string());
        }
    }
    out.push("# radar".to_string());
    out.push("permID |trx |rcv |obsTime                |delay       |rmsDelay|com|frq".to_string());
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

struct Rows {
    obs: *mut EmpyreanObservation,
    n: usize,
    radar: *mut EmpyreanRadarObservation,
    n_radar: usize,
}

fn read(text: &str) -> Rows {
    let c = CString::new(text).unwrap();
    let mut r = Rows {
        obs: std::ptr::null_mut(),
        n: 0,
        radar: std::ptr::null_mut(),
        n_radar: 0,
    };
    let code = unsafe {
        empyrean_read_ades(
            c.as_ptr(),
            &mut r.obs,
            &mut r.n,
            &mut r.radar,
            &mut r.n_radar,
        )
    };
    assert_eq!(code, 0, "read: {}", unsafe {
        CStr::from_ptr(crate::empyrean_last_error()).to_string_lossy()
    });
    r
}

fn err() -> String {
    unsafe { CStr::from_ptr(crate::empyrean_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn bits(p: &EmpyreanPropagatedState) -> Vec<u64> {
    let mut b: Vec<u64> = [p.x, p.y, p.z, p.vx, p.vy, p.vz, p.epoch_mjd_tdb]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    for row in &p.covariance {
        b.extend(row.iter().map(|v| v.to_bits()));
    }
    b
}

fn row_bits(r: &EmpyreanODResult) -> Vec<u64> {
    let rows = unsafe { std::slice::from_raw_parts(r.observations, r.num_observations) };
    rows.iter()
        .flat_map(|o| {
            [
                o.chi2.to_bits(),
                o.radar_residual.to_bits(),
                o.radar_chi2.to_bits(),
            ]
        })
        .collect()
}

fn eval_rows(r: &EmpyreanEvaluateResult) -> Vec<(f64, f64)> {
    let rows = unsafe { std::slice::from_raw_parts(r.observations, r.num_observations) };
    rows.iter()
        .filter(|o| o.has_radar == 1)
        .map(|o| (o.radar_residual, o.radar_chi2))
        .collect()
}

fn evaluate(
    ctx: *const EmpyreanContext,
    orbit: &EmpyreanOrbit,
    rows: &Rows,
    radar_n: usize,
    cfg: &EmpyreanODConfig,
) -> Result<EmpyreanEvaluateResult, String> {
    let mut out: EmpyreanEvaluateResult = unsafe { std::mem::zeroed() };
    let radar = if radar_n == 0 {
        std::ptr::null()
    } else {
        rows.radar
    };
    let rc =
        unsafe { empyrean_evaluate(ctx, orbit, rows.obs, rows.n, radar, radar_n, cfg, &mut out) };
    if rc == 0 { Ok(out) } else { Err(err()) }
}

#[test]
fn radar_rows_cross_refine_and_evaluate_equal_to_core_and_a_ten_sigma_row_is_seen() {
    let Some(ctx) = context_or_skip("radar_arguments") else {
        return;
    };
    let ctx_ptr: *const EmpyreanContext = &ctx;
    let rows = read(&apophis_with_radar(DELAYS));
    assert_eq!(rows.n_radar, 4, "the four radar rows read");
    let cfg = standard_od_config();

    // The seed: a joint fit of the optical and radar rows.
    let mut seeds: EmpyreanDetermineResults = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        empyrean_determine(
            ctx_ptr,
            rows.obs,
            rows.n,
            rows.radar,
            rows.n_radar,
            std::ptr::null(),
            0,
            &cfg,
            &mut seeds,
        )
    };
    assert_eq!(rc, 0, "determine: {}", err());
    let mut orbit = refeed_orbit(unsafe { &(*seeds.objects).result.orbit });
    let own = CString::new("99942").unwrap();
    orbit.object_id = own.as_ptr();

    // refine through the one-shot, the built system, and core.
    let mut one: EmpyreanODResult = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        empyrean_refine(
            ctx_ptr,
            &orbit,
            rows.obs,
            rows.n,
            rows.radar,
            rows.n_radar,
            &cfg,
            &mut one,
        )
    };
    assert_eq!(rc, 0, "refine: {}", err());
    let mut handle: *mut crate::built_system::EmpyreanBuiltSystem = std::ptr::null_mut();
    let rc =
        unsafe { crate::built_system::empyrean_builtsystem_new_for_od(ctx_ptr, 2, &mut handle) };
    assert_eq!(rc, 0, "{}", err());
    let mut via: EmpyreanODResult = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        crate::built_system::empyrean_builtsystem_refine(
            handle,
            ctx_ptr,
            &orbit,
            rows.obs,
            rows.n,
            rows.radar,
            rows.n_radar,
            &cfg,
            &mut via,
        )
    };
    assert_eq!(rc, 0, "handle refine: {}", err());

    let optical =
        c_observations_to_optical(unsafe { std::slice::from_raw_parts(rows.obs, rows.n) }).unwrap();
    let radar =
        c_radar_to_scott(unsafe { std::slice::from_raw_parts(rows.radar, rows.n_radar) }).unwrap();
    let orbits = empyrean_orbit_to_orbits(&orbit, "orbit_0").unwrap();
    let core_cfg = build_od_config_from_c(&cfg).unwrap();
    let core_fit = refine_single(
        &ctx,
        &orbits,
        Observations::new(optical.clone(), radar.clone()),
        &core_cfg,
    )
    .unwrap();
    let basis = deliver_basis(Some(&ctx), &core_fit, cfg.frame).unwrap();
    let mut core_out: EmpyreanODResult = unsafe { std::mem::zeroed() };
    unsafe { write_od_result_fields(&mut core_out, &core_fit, &basis, None) }.unwrap();
    assert_eq!(
        bits(&one.orbit),
        bits(&via.orbit),
        "built system equals the one-shot"
    );
    assert_eq!(
        bits(&one.orbit),
        bits(&core_out.orbit),
        "the one-shot equals core"
    );
    assert_eq!(row_bits(&one), row_bits(&core_out), "the rows equal core's");
    assert_eq!(
        one.summary.num_radar_selected + one.summary.num_radar_rejected,
        4
    );
    assert_eq!(
        one.num_observations,
        rows.n + rows.n_radar,
        "radar rows are delivered"
    );

    // No radar: the optical-only call is what it was, and the radar moves the fit.
    let mut none: EmpyreanODResult = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        empyrean_refine(
            ctx_ptr,
            &orbit,
            rows.obs,
            rows.n,
            std::ptr::null(),
            0,
            &cfg,
            &mut none,
        )
    };
    assert_eq!(rc, 0, "{}", err());
    let before = refine_single(
        &ctx,
        &orbits,
        Observations::new(optical, Vec::new()),
        &core_cfg,
    )
    .unwrap();
    let mut before_out: EmpyreanODResult = unsafe { std::mem::zeroed() };
    unsafe {
        write_od_result_fields(
            &mut before_out,
            &before,
            &deliver_basis(Some(&ctx), &before, cfg.frame).unwrap(),
            None,
        )
    }
    .unwrap();
    assert_eq!(
        bits(&none.orbit),
        bits(&before_out.orbit),
        "no radar gives the optical-only bits"
    );
    assert_ne!(
        bits(&none.orbit),
        bits(&one.orbit),
        "the radar rows reach the fit"
    );

    // evaluate: radar rows delivered; a row moved by ten sigma is seen.
    let base = evaluate(ctx_ptr, &orbit, &rows, rows.n_radar, &cfg).expect("evaluate");
    assert_eq!(
        base.summary.num_radar_selected + base.summary.num_radar_rejected,
        4
    );
    let base_rows = eval_rows(&base);
    assert_eq!(base_rows.len(), 4);
    let mut moved = DELAYS;
    moved[0] += 10.0 * SIGMA_SECONDS;
    let rows10 = read(&apophis_with_radar(moved));
    let shifted = evaluate(ctx_ptr, &orbit, &rows10, rows10.n_radar, &cfg).expect("evaluate moved");
    let shifted_rows = eval_rows(&shifted);
    let d = shifted_rows[0].0 - base_rows[0].0;
    assert!(
        (d - 10.0 * SIGMA_SECONDS).abs() < 1.0e-9,
        "the residual moved by {d}"
    );
    assert!(
        shifted_rows[0].1 > base_rows[0].1 + 20.0,
        "chi2 {} to {}",
        base_rows[0].1,
        shifted_rows[0].1
    );
    assert!(shifted.summary.radar_chi2 > base.summary.radar_chi2 + 20.0);
    // The other three rows are untouched.
    for i in 1..4 {
        assert!((shifted_rows[i].0 - base_rows[i].0).abs() < 1.0e-9);
    }

    // The refusals, each by name.
    let e = evaluate(ctx_ptr, &orbit, &rows, rows.n_radar, &cfg);
    assert!(e.is_ok());
    let mut out: EmpyreanODResult = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        empyrean_refine(
            ctx_ptr,
            &orbit,
            rows.obs,
            rows.n,
            std::ptr::null(),
            4,
            &cfg,
            &mut out,
        )
    };
    assert_eq!(rc, -1);
    assert!(
        err().contains("radar pointer is null but num_radar > 0"),
        "{}",
        err()
    );
    let rc = unsafe {
        empyrean_refine(
            ctx_ptr,
            &orbit,
            rows.obs,
            0,
            rows.radar,
            rows.n_radar,
            &cfg,
            &mut out,
        )
    };
    assert_ne!(rc, 0, "radar with no optical row is refused");
    assert!(err().to_lowercase().contains("radar"), "{}", err());
    let other = CString::new("433").unwrap();
    let mut foreign = orbit;
    foreign.object_id = other.as_ptr();
    let rc = unsafe {
        empyrean_refine(
            ctx_ptr,
            &foreign,
            rows.obs,
            rows.n,
            rows.radar,
            rows.n_radar,
            &cfg,
            &mut out,
        )
    };
    assert_eq!(rc, -1);
    assert!(
        err().contains("radar row 0 is of object \"99942\""),
        "{}",
        err()
    );
    match evaluate(ctx_ptr, &foreign, &rows, rows.n_radar, &cfg) {
        Ok(_) => panic!("a foreign radar row is refused by evaluate"),
        Err(m) => assert!(m.contains("radar row 0"), "{m}"),
    }

    // A session over the same rows counts optical then radar.
    let session = unsafe {
        crate::session::empyrean_session_new(rows.obs, rows.n, rows.radar, rows.n_radar, &cfg)
    };
    assert!(!session.is_null(), "{}", err());
    let total = unsafe { crate::session::empyrean_session_n_observations(session) };
    assert_eq!(total, rows.n + rows.n_radar);
    let radar_index = rows.n;
    assert_eq!(
        unsafe { crate::session::empyrean_session_mask(session, radar_index) },
        0
    );
    assert_eq!(
        unsafe { crate::session::empyrean_session_n_masked(session) },
        1
    );
    unsafe { crate::session::empyrean_session_free(session) };
    let none_obs = unsafe {
        crate::session::empyrean_session_new(rows.obs, 0, rows.radar, rows.n_radar, &cfg)
    };
    assert!(none_obs.is_null());
    assert!(err().contains("radar"), "{}", err());
}
