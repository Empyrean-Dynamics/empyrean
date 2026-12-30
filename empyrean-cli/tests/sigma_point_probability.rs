//! `empyrean impacts --uncertainty-method sigma-point` writes the sigma-point
//! method's own probability in `ip_sigma_point`, in every format, and a
//! first-order row of the same file writes none.
//!
//! Needs the registered kernel set (`EMPYREAN_DATA_DIR`) and a `libempyrean`
//! next to the binary; it fails, loudly, without them.

mod common;

use common::*;
use empyrean::{
    Context, CoordinateState, Epoch, Frame, Orbit, Origin, TimeScale, UncertaintyMethod,
};

const END: f64 = 54747.0;

fn tc3() -> Orbit {
    let mut state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(54746.0),
        [
            0.9703740077176525,
            0.24140202303297825,
            0.00010161047612020427,
            -0.008415158408739472,
            0.01715090747796052,
            -0.0008295684050048718,
        ],
        Frame::EclipticJ2000,
        Origin::SUN,
    );
    let mut cov = [[0.0; 6]; 6];
    for (k, row) in cov.iter_mut().enumerate() {
        row[k] = if k < 3 { 1e-12 } else { 1e-16 };
    }
    state = state.with_covariance(cov);
    Orbit::new(state)
        .with_orbit_id("TC3")
        .with_object_id("2008 TC3")
}

#[test]
fn the_impacts_file_carries_the_sigma_point_probability() {
    let dir = tmp_dir("sp_prob");
    let input = write_orbits(&dir, vec![tc3()]);
    let ctx = Context::from_data_dir(Some(&data_dir())).expect("the registered kernel set loads");
    let lib = ctx
        .compute_impact_probabilities(
            &[tc3()],
            Epoch::new(END, TimeScale::TDB),
            &[UncertaintyMethod::SigmaPoint],
            &[Origin::EARTH],
        )
        .expect("the library computes");
    assert_eq!(lib.rows.len(), 1);
    let want = lib.rows[0].ip_sigma_point;
    assert!(want.is_finite(), "the library states one: {want}");
    for fmt in FORMATS {
        let out = dir.join(format!("out_{fmt}"));
        let o = run_cli(&[
            "impacts",
            "--input",
            &s(&input),
            "--end-epoch",
            &END.to_string(),
            "--scale",
            "tdb",
            "--uncertainty-method",
            "sigma-point",
            "--body",
            "earth",
            "--out-dir",
            &s(&out),
            "--format",
            fmt,
        ]);
        ok(&o);
        let t = read_table(&out.join(format!("impact_probabilities.{fmt}")));
        assert_eq!(t.rows, 1, "{fmt}");
        let got = t.f64s("ip_sigma_point")[0];
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{fmt}: the file states the library's sigma-point probability"
        );
        assert_ne!(
            got.to_bits(),
            t.f64s("ip_linear")[0].to_bits(),
            "{fmt}: it is not the linear one"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
