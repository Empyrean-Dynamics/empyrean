//! The synthetic craft of the burn-fit tests, stated once in Rust (the Python
//! test and the C client state the same numbers).
//!
//! A made-up heliocentric ICRF state at 60200.0 TDB, a few hundredths of an au
//! from the Earth, carrying one zero-thrust one-day arc whose \\(\Delta v\\)
//! correction is the burn, seen from F51 twice a night for sixty days at 0.3
//! arcsec (`synburn.psv`: 117 rows, the tracking before the burn at 60220 and
//! the tracking after it, none inside it). The truth flew a burn of
//! [`TRUTH_BURN_ICRF`] (about 5 m/s); the seed is the truth displaced by a few
//! kilometres, with a wide state prior and an isotropic prior on the burn. No
//! real object's astrometry is in it.
#![allow(dead_code)]

use std::path::PathBuf;

use empyrean::{
    AxisLayout, Context, CoordinateState, CovarianceKind, DebiasingConfig, Epoch, Frame,
    JointFunctional, JointProvenance, JointQuality, ODConfig, Observations, Orbit, Origin,
    PackedJoint, ParamDisposition, RejectionConfig, SolveFor, SolveForParams, SteeringLaw,
    ThrustArc, ThrustParams,
};

/// The epoch of the fitted state, MJD TDB.
pub const T0: f64 = 60200.0;
/// The burn the truth flew, stated in ICRF, au/day.
pub const TRUTH_BURN_ICRF: [f64; 3] = [3.0e-6, -2.0e-6, 1.5e-6];
/// The seed state: the truth's, displaced by 2e-8, -3e-8, 1e-8 au and
/// 1e-9, 0, -1e-9 au/day. ICRF, Sun-centred.
pub const SEED_STATE: [f64; 6] = [
    1.030032012,
    -0.136074755,
    -0.062001435,
    0.004817447,
    0.012473324,
    0.007707839,
];
/// The seed's state prior: sigma 1e-5 au and 1e-6 au/day, hundreds of times
/// what the astrometry fixes.
pub const STATE_VARIANCES: [f64; 6] = [1e-10, 1e-10, 1e-10, 1e-12, 1e-12, 1e-12];
/// The prior on each component of the burn, (au/day)^2: sigma 1e-5 au/day,
/// several times what the astrometry fixes.
pub const BURN_VARIANCE: f64 = 1e-10;

/// The registered kernel set, which the tests need and fail loudly without.
pub fn context() -> Context {
    let dir = std::env::var("EMPYREAN_DATA_DIR")
        .expect("EMPYREAN_DATA_DIR must name the registered kernel set");
    Context::from_data_dir(Some(&PathBuf::from(dir))).expect("the registered kernel set loads")
}

/// The fixture's path.
pub fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../empyrean-c/tests/fixtures/synburn.psv")
}

/// The craft's astrometry.
pub fn observations(ctx: &Context) -> Observations {
    ctx.read_ades(fixture_path().to_str().expect("UTF-8 path"))
        .expect("read the fixture")
}

/// The craft's burn record: one zero-thrust arc over [60220, 60221] TDB, its
/// correction starting at zero, stated in `frame`.
pub fn record(frame: Frame) -> ThrustParams {
    let arc = ThrustArc::new(
        Epoch::from_mjd_tdb(60220.0),
        Epoch::from_mjd_tdb(60221.0),
        0.0,
        1000.0,
        100.0,
        SteeringLaw::VelocityTangent,
        Origin::SUN,
    );
    ThrustParams::new(vec![arc])
        .with_dv_corrections(vec![[0.0; 3]])
        .with_dv_frame(frame)
}

/// The packed lower triangle of the diagonal joint over the state and, when
/// `burn`, the three components of burn 0 (axis bits 5, 6 and 7).
fn joint(burn: bool) -> PackedJoint {
    let mut diag = STATE_VARIANCES.to_vec();
    let mut present = 0u32;
    if burn {
        diag.extend([BURN_VARIANCE; 3]);
        present = 0b111 << 5;
    }
    let width = diag.len();
    let mut tri = vec![0.0; width * (width + 1) / 2];
    for (i, v) in diag.iter().enumerate() {
        tri[i * (i + 1) / 2 + i] = *v;
    }
    PackedJoint {
        layout: AxisLayout {
            present,
            considered: 0,
            marginalized: 0,
        },
        width: width as u8,
        tri,
        kind: CovarianceKind::Linear,
        quality: JointQuality::PositiveDefinite,
        functional: JointFunctional::State,
        provenance: JointProvenance::Derived,
        asserted_source: None,
        expansion_index: None,
    }
}

/// The seed orbit: its state, the prior on the state and (when `burn`) on the
/// burn, and (when `with_record`) the burn record stated in `frame`.
pub fn seed(frame: Frame, burn: bool, with_record: bool) -> Orbit {
    let state = CoordinateState::cartesian(
        Epoch::from_mjd_tdb(T0),
        SEED_STATE,
        Frame::ICRF,
        Origin::SUN,
    );
    let orbit = Orbit::new(state)
        .with_orbit_id("BURN")
        .with_object_id("BURN")
        .with_covariance(joint(burn));
    if with_record {
        orbit.with_thrust(Some(record(frame)))
    } else {
        orbit
    }
}

/// A fit that solves, considers or holds burn 0, no rejection and no
/// catalogue debiasing: one fit of the rows as they are.
pub fn config(burn: ParamDisposition) -> ODConfig {
    let mut thrust = [ParamDisposition::Fixed; empyrean::MAX_THRUST_SEGMENTS];
    thrust[0] = burn;
    ODConfig {
        solve_for: SolveForParams::Explicit(SolveFor {
            thrust,
            ..SolveFor::default()
        }),
        rejection: RejectionConfig {
            enabled: Some(false),
            ..RejectionConfig::default()
        },
        debiasing: DebiasingConfig {
            enabled: false,
            ..DebiasingConfig::default()
        },
        ..ODConfig::default()
    }
}

/// `v`, stated in ICRF, stated in the ecliptic of J2000: \\(R_1(\varepsilon)\\).
pub fn icrf_to_ecliptic(v: [f64; 3]) -> [f64; 3] {
    let eps = 84381.448 * std::f64::consts::PI / 648_000.0;
    let (s, c) = eps.sin_cos();
    [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]]
}

/// `v`, stated in the ecliptic of J2000, stated in ICRF.
pub fn ecliptic_to_icrf(v: [f64; 3]) -> [f64; 3] {
    let eps = 84381.448 * std::f64::consts::PI / 648_000.0;
    let (s, c) = eps.sin_cos();
    [v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]]
}

/// The burn record as the file `--thrust-arcs` reads, the craft's one arc
/// with its correction at zero, stated in `frame`.
pub fn burns_json(frame: &str) -> String {
    format!(
        "{{\"arcs\":[{{\"start_mjd\":60220.0,\"end_mjd\":60221.0,\"scale\":\"tdb\",\
         \"thrust_n\":0.0,\"mass_kg\":1000.0,\"steering\":{{\"type\":\"velocity_tangent\"}},\
         \"sharpness\":100.0,\"central_body\":10}}],\"dv_corrections\":[[0.0,0.0,0.0]],\
         \"dv_frame\":\"{frame}\"}}"
    )
}
