//! The basis a fit is delivered in: `ODConfig::frame` and
//! `ODConfig::output_representation` move the orbit AND its full joint
//! covariance together, through the engine's transform.
//!
//! Each assertion compares the WHOLE 6x6 against an independent computation
//! written in this file (a rotation by the IAU 1976 obliquity; a numerical
//! Jacobian of a hand-written Cartesian-to-Keplerian conversion), never
//! against the engine's own transform. A fit of 433 Eros (the C-ABI
//! fixture) is run three times: ICRF Cartesian (the reference), ecliptic
//! Cartesian, and ICRF Keplerian.
//!
//! The tests need the registered kernel set: they fail, loudly, without it.

#![allow(clippy::needless_range_loop)]

use std::path::PathBuf;

use empyrean::{Context, DetermineResult, Frame, ODConfig, Representation};

const OBLIQUITY_RAD: f64 = 84381.448 * std::f64::consts::PI / 648000.0;
/// The Sun's GM in au^3/day^2 (DE440), for the independent element conversion.
const GM_SUN: f64 = 2.959_122_082_855_911_5e-4;

fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

fn fit(ctx: &Context, frame: Frame, rep: Representation) -> DetermineResult {
    let fixture =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../empyrean-c/tests/fixtures/433_eros.psv");
    let obs = ctx
        .read_ades(fixture.to_str().expect("UTF-8 path"))
        .expect("read the fixture");
    let cfg = ODConfig {
        frame,
        output_representation: rep,
        ..ODConfig::default()
    };
    let results = ctx.determine(&obs, None, &cfg).expect("determine");
    results
        .iter()
        .next()
        .expect("one object")
        .outcome
        .clone()
        .unwrap_or_else(|f| panic!("the fit did not deliver: {}", f.message))
}

type M6 = [[f64; 6]; 6];

fn matmul(a: &M6, b: &M6) -> M6 {
    let mut o = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            o[i][j] = (0..6).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

fn transpose(a: &M6) -> M6 {
    let mut o = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            o[i][j] = a[j][i];
        }
    }
    o
}

/// \( J P J^T \).
fn congruence(j: &M6, p: &M6) -> M6 {
    matmul(&matmul(j, p), &transpose(j))
}

/// Every entry of `got` within `tol` of `want`, relative to the pair's
/// own scale \( \sqrt{P_{ii} P_{jj}} \): the whole matrix, off-diagonals included.
fn assert_matrix_close(got: &M6, want: &M6, tol: f64, what: &str) {
    for i in 0..6 {
        for j in 0..6 {
            let scale = (want[i][i] * want[j][j]).sqrt();
            let d = (got[i][j] - want[i][j]).abs();
            assert!(
                d <= tol * scale,
                "{what}: entry ({i},{j}) differs by {d:e} (scale {scale:e}): got {} want {}",
                got[i][j],
                want[i][j]
            );
        }
    }
}

/// ICRF to ecliptic: rotation about x by the obliquity, on position and
/// velocity alike.
fn rotation_state_jacobian() -> M6 {
    let (s, c) = OBLIQUITY_RAD.sin_cos();
    let r = [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]];
    let mut j = [[0.0; 6]; 6];
    for a in 0..3 {
        for b in 0..3 {
            j[a][b] = r[a][b];
            j[a + 3][b + 3] = r[a][b];
        }
    }
    j
}

fn rotate(v: [f64; 3]) -> [f64; 3] {
    let (s, c) = OBLIQUITY_RAD.sin_cos();
    [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]]
}

/// Cartesian state to Keplerian elements `(a, e, i, raan, argp, M)`, angles
/// in degrees, written out here from the two-body relations.
fn keplerian(x: &[f64; 6]) -> [f64; 6] {
    let r = [x[0], x[1], x[2]];
    let v = [x[3], x[4], x[5]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let rn = dot(r, r).sqrt();
    let h = cross(r, v);
    let hn = dot(h, h).sqrt();
    let k = cross(v, h);
    let e_vec = [
        k[0] / GM_SUN - r[0] / rn,
        k[1] / GM_SUN - r[1] / rn,
        k[2] / GM_SUN - r[2] / rn,
    ];
    let e = dot(e_vec, e_vec).sqrt();
    let a = 1.0 / (2.0 / rn - dot(v, v) / GM_SUN);
    let inc = (h[2] / hn).acos();
    let n = [-h[1], h[0], 0.0];
    let nn = dot(n, n).sqrt();
    let mut raan = (n[0] / nn).acos();
    if n[1] < 0.0 {
        raan = 2.0 * std::f64::consts::PI - raan;
    }
    let mut argp = (dot(n, e_vec) / (nn * e)).acos();
    if e_vec[2] < 0.0 {
        argp = 2.0 * std::f64::consts::PI - argp;
    }
    let mut nu = (dot(e_vec, r) / (e * rn)).acos();
    if dot(r, v) < 0.0 {
        nu = 2.0 * std::f64::consts::PI - nu;
    }
    let ecc_anom = 2.0 * (((1.0 - e) / (1.0 + e)).sqrt() * (nu / 2.0).tan()).atan();
    let m = ecc_anom - e * ecc_anom.sin();
    let d = 180.0 / std::f64::consts::PI;
    [
        a,
        e,
        inc * d,
        raan * d,
        argp * d,
        m.rem_euclid(2.0 * std::f64::consts::PI) * d,
    ]
}

fn wrap_deg(d: f64) -> f64 {
    (d + 180.0).rem_euclid(360.0) - 180.0
}

/// Central-difference Jacobian of [`keplerian`] at `x`, angle differences
/// wrapped.
fn keplerian_jacobian(x: &[f64; 6]) -> M6 {
    let mut j = [[0.0; 6]; 6];
    for c in 0..6 {
        let h = 1e-6 * x[c].abs().max(1e-3);
        let (mut xp, mut xm) = (*x, *x);
        xp[c] += h;
        xm[c] -= h;
        let (kp, km) = (keplerian(&xp), keplerian(&xm));
        for r in 0..6 {
            let mut d = kp[r] - km[r];
            if r >= 3 {
                d = wrap_deg(d);
            }
            j[r][c] = d / (2.0 * h);
        }
    }
    j
}

#[test]
fn the_ecliptic_frame_rotates_the_orbit_and_its_whole_covariance() {
    let ctx = context();
    let icrf = fit(&ctx, Frame::ICRF, Representation::Cartesian);
    let ecl = fit(&ctx, Frame::EclipticJ2000, Representation::Cartesian);

    assert_eq!(icrf.orbit.state.frame, Frame::ICRF);
    assert_eq!(ecl.orbit.state.frame, Frame::EclipticJ2000);

    // The state: position and velocity each rotated.
    let e = icrf.cartesian;
    let (rp, rv) = (rotate([e[0], e[1], e[2]]), rotate([e[3], e[4], e[5]]));
    let want = [rp[0], rp[1], rp[2], rv[0], rv[1], rv[2]];
    for k in 0..6 {
        assert!(
            (ecl.cartesian[k] - want[k]).abs() <= 1e-9 * want[k].abs().max(1e-6),
            "state component {k}: got {} want {}",
            ecl.cartesian[k],
            want[k]
        );
    }

    // The whole covariance: the 6x6 on the result, and the one on the
    // delivered orbit's packed joint, against J P J^T.
    let j = rotation_state_jacobian();
    let want_cov = congruence(&j, &icrf.covariance);
    assert_matrix_close(&ecl.covariance, &want_cov, 1e-8, "result covariance");
    let joint = ecl
        .orbit
        .covariance
        .as_ref()
        .expect("the orbit carries its joint");
    assert_matrix_close(
        &joint.state_block(),
        &want_cov,
        1e-8,
        "orbit joint state block",
    );
    // A rotation leaves the trace of the position and velocity blocks alone.
    let tr = |m: &M6, lo: usize| (lo..lo + 3).map(|i| m[i][i]).sum::<f64>();
    assert!(
        (tr(&ecl.covariance, 0) - tr(&icrf.covariance, 0)).abs() <= 1e-9 * tr(&icrf.covariance, 0)
    );
    assert!(
        (tr(&ecl.covariance, 3) - tr(&icrf.covariance, 3)).abs() <= 1e-9 * tr(&icrf.covariance, 3)
    );
}

#[test]
fn a_keplerian_output_is_delivered_with_the_engines_jacobian_applied_to_the_whole_covariance() {
    let ctx = context();
    let cart = fit(&ctx, Frame::ICRF, Representation::Cartesian);
    let kep = fit(&ctx, Frame::ICRF, Representation::Keplerian);

    assert_eq!(kep.orbit.state.representation, Representation::Keplerian);
    // Elements against the independent conversion of the Cartesian fit.
    let want_el = keplerian(&cart.cartesian);
    for k in 0..6 {
        let d = if k >= 3 {
            wrap_deg(kep.orbit.state.elements[k] - want_el[k])
        } else {
            kep.orbit.state.elements[k] - want_el[k]
        };
        assert!(
            d.abs() <= 1e-6 * want_el[k].abs().max(1.0),
            "element {k}: got {} want {}",
            kep.orbit.state.elements[k],
            want_el[k]
        );
    }
    // The Cartesian state rides beside, unchanged.
    for k in 0..6 {
        assert!(
            (kep.cartesian[k] - cart.cartesian[k]).abs()
                <= 1e-9 * cart.cartesian[k].abs().max(1e-6)
        );
    }

    // The whole covariance against J P J^T with an independent Jacobian.
    let j = keplerian_jacobian(&cart.cartesian);
    let want_cov = congruence(&j, &cart.covariance);
    assert_matrix_close(
        &kep.covariance,
        &want_cov,
        1e-4,
        "result covariance (degrees)",
    );
    let joint = kep
        .orbit
        .covariance
        .as_ref()
        .expect("the orbit carries its joint");
    assert_matrix_close(
        &joint.state_block(),
        &want_cov,
        1e-4,
        "orbit joint state block",
    );
}
