"""Each defect 0.11.0 listed as known and fixed in 0.12.0, as a case that runs in seconds.

Every case was run on the published 0.11.0 wheel, where it fails as the
changelog says, and passes here. States are hardcoded or built from the
registered kernels; the observation fixtures are the ones the other tests use.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from empyrean import (
    ADESRadarObservations,
    CartesianCoordinates,
    CartesianOrbits,
    EphemerisConfig,
    Epochs,
    Frame,
    MonteCarlo,
    ODConfig,
    Origin,
    PropagationConfig,
    SolveForParams,
    determine,
    generate_ephemeris,
    get_states,
    propagate,
    read_ades,
    refine,
)
from empyrean.coordinates.transform import transform_orbits
from empyrean.observers.observers import Observers
from empyrean.orbits.joint import (
    CovarianceKind,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
)
from empyrean.orbits.nongrav import NonGravParams
from empyrean.propagation.config import AdvancedIntegratorConfig, IntegratorChoice

_FIXTURE = Path(__file__).parent / "fixtures" / "99942_apophis_multiapp.psv"
_AU_KM = 149597870.7


def _joint(width: int, var: tuple[float, ...] = (1e-16,) * 3 + (1e-20,) * 3) -> PackedJoint:
    full = np.zeros((width, width))
    for i in range(6):
        full[i, i] = var[i]
    for k in range(6, width):
        full[k, k] = 1e-24
    tri = [full[i, j] for i in range(width) for j in range(i + 1)]
    return PackedJoint(
        layout_present=(1 << (width - 6)) - 1,
        layout_considered=0,
        layout_marginalized=0,
        width=width,
        tri=np.asarray(tri),
        kind=CovarianceKind.LINEAR,
        quality=JointQuality.POSITIVE_DEFINITE,
        cov_rank=0,
        cov_null_axes=0,
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.DERIVED,
        asserted_source=None,
    )


def _orbit(state, mjd=60000.0, width=None, a2=None, origin=Origin.SUN, frame="ecliptic_j2000"):
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[mjd], scale="tdb"),
        x=[state[0]],
        y=[state[1]],
        z=[state[2]],
        vx=[state[3]],
        vy=[state[4]],
        vz=[state[5]],
        frame=frame,
        origin=[str(origin)],
    )
    kw = {"orbit_id": ["o"], "coordinates": coords}
    if a2 is not None:
        kw["non_grav"] = NonGravParams.from_kwargs(
            a1=[0.0], a2=[a2], a3=[0.0], model=["inverse_square"]
        )
    if width is not None:
        kw["covariance"] = PackedJoints.from_joints([_joint(width)])
    return CartesianOrbits.from_kwargs(**kw)


# Apophis at MJD 61000 TDB, heliocentric ecliptic J2000 (au, au/day).
_APOPHIS = (
    -7.85264914906904643e-02,
    -8.19748051902064567e-01,
    4.18939515323390882e-02,
    1.98751024968884596e-02,
    1.32208844536140196e-03,
    3.99496044422352188e-04,
)
# A near-Earth orbit at MJD 60000 TDB, heliocentric ecliptic J2000.
_NEAR_EARTH = (
    -1.0461003948425,
    0.5002686373274212,
    -0.1113894364571532,
    -0.0086931481467713,
    -0.0148561735141832,
    -0.0029753792142988,
)


def test_a_propagated_state_keeps_the_whole_joint_of_an_orbit_with_solved_parameters() -> None:
    orbit = _orbit(_APOPHIS, mjd=61000.0, width=9, a2=-2.9e-14)
    states = propagate(orbit, Epochs.from_mjd(np.array([61030.0]), scale="tdb")).states
    assert states.covariance.joint(0).width == 9


# ── Impact latitude and longitude, against an independent reference ──────────


def _rot3(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def _rot2(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, -s], [0, 1.0, 0], [s, 0, c]])


def _surface_point(u: np.ndarray, mjd_tt: float, mjd_ut1: float) -> tuple[float, float]:
    """Geodetic latitude and east longitude (degrees) of the point of the WGS84
    ellipsoid under the ICRF direction ``u``: IAU 2006 mean precession to the
    equator and equinox of date, then the Greenwich mean sidereal time. Nutation
    and polar motion (about 0.003 degrees) are not modelled."""
    t = (mjd_tt - 51544.5) / 36525.0
    zeta = math.radians((2.650545 + 2306.083227 * t + 0.2988499 * t**2 + 0.01801828 * t**3) / 3600)
    z = math.radians((-2.650545 + 2306.077181 * t + 1.0927348 * t**2 + 0.01826837 * t**3) / 3600)
    theta = math.radians((2004.191903 * t - 0.4294934 * t**2 - 0.04182264 * t**3) / 3600)
    w = _rot3(-z) @ _rot2(theta) @ _rot3(-zeta) @ u
    lat = math.degrees(math.atan(math.tan(math.asin(w[2])) / (1 - 0.00669437999014)))
    ra = math.degrees(math.atan2(w[1], w[0]))
    era = (360.0 * (0.7790572732640 + 1.00273781191135448 * (mjd_ut1 - 51544.5))) % 360.0
    gmst = era + (0.014506 + 4612.156534 * t + 1.3915817 * t**2) / 3600.0
    return lat, (ra - gmst + 180.0) % 360.0 - 180.0


@pytest.mark.parametrize("in_frame", ["icrf", "ecliptic_j2000"])
@pytest.mark.parametrize("out_frame", [Frame.ICRF, Frame.ECLIPTICJ2000])
def test_the_impact_point_of_a_radial_fall_is_the_point_under_its_direction(
    in_frame: str, out_frame: Frame
) -> None:
    """An orbit falling straight onto the Earth from 30,000 km lands under the
    direction it came from (the Moon and the Earth's J2 bend the path by about
    0.02 degrees). The point is checked in both output frames, for an orbit
    handed in in either, against the precession-and-sidereal-time reference."""
    t0 = 61000.0
    ep = Epochs.from_mjd(np.array([t0]), scale="tdb")
    earth = get_states("Earth", "SSB", ep, frame="icrf")
    e = np.array([earth.x[0].as_py(), earth.y[0].as_py(), earth.z[0].as_py()])
    ev = np.array([earth.vx[0].as_py(), earth.vy[0].as_py(), earth.vz[0].as_py()])
    ra, dec = math.radians(310.0), math.radians(60.0)
    u = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
    pos = e + (30000.0 / _AU_KM) * u
    vel = ev - (12.0 * 86400.0 / _AU_KM) * u
    coords = CartesianCoordinates.from_kwargs(
        epochs=ep,
        x=[pos[0]],
        y=[pos[1]],
        z=[pos[2]],
        vx=[vel[0]],
        vy=[vel[1]],
        vz=[vel[2]],
        frame="icrf",
        origin=["SSB"],
    )
    ssb = CartesianOrbits.from_kwargs(orbit_id=["radial"], coordinates=coords)
    orbit = transform_orbits(ssb, "cartesian", frame=in_frame, origin=Origin.SUN).orbits
    result = propagate(
        orbit,
        Epochs.from_mjd(np.array([t0 + 1.0]), scale="tdb"),
        PropagationConfig(frame=out_frame),
    )
    impacts = result.events.impacts
    assert len(impacts) == 1
    t_impact = impacts.epochs.mjd_tdb()[0]
    lat, lon = _surface_point(u, t_impact, t_impact - 69.184 / 86400.0)
    d_lon = (impacts.longitude_deg[0].as_py() - lon + 180.0) % 360.0 - 180.0
    assert abs(impacts.latitude_deg[0].as_py() - lat) < 0.02
    assert abs(d_lon) < 0.02


# ── One-way light time, against the geometry ─────────────────────────────────


def test_the_light_time_of_an_ephemeris_row_is_the_distance_at_emission_over_c() -> None:
    """The target's position at the emission epoch (from the engine's own
    propagation) and the geocentre at reception give a distance; the reported
    light time is that distance over the speed of light."""
    c_au_day = 299792.458 * 86400.0 / _AU_KM
    orbit = _orbit(_NEAR_EARTH)
    times = [60030.0, 60150.0, 60250.0]
    eph = generate_ephemeris(orbit, Observers.from_code("500", Epochs.from_mjd(times, scale="tdb")))
    for t, light_time in zip(times, eph.ephemeris.light_time.to_pylist(), strict=True):
        emitted = Epochs.from_mjd(np.array([t - light_time]), scale="tdb")
        state = propagate(orbit, emitted).states.coordinates
        moved = transform_orbits(
            CartesianOrbits.from_kwargs(orbit_id=["o"], coordinates=state),
            "cartesian",
            frame="icrf",
            origin=Origin.SSB,
        ).orbits.coordinates
        target = np.array([moved.x[0].as_py(), moved.y[0].as_py(), moved.z[0].as_py()])
        earth = get_states(
            "Earth", "SSB", Epochs.from_mjd(np.array([t]), scale="tdb"), frame="icrf"
        )
        geocentre = np.array([earth.x[0].as_py(), earth.y[0].as_py(), earth.z[0].as_py()])
        expected = float(np.linalg.norm(target - geocentre)) / c_au_day
        assert abs(light_time - expected) * 86400.0 < 1e-6, (
            f"light time off by {(light_time - expected) * 86400e3:+.4f} ms at {t}"
        )


def test_the_direction_at_the_2029_encounter_is_the_geometry_to_a_tenth_of_a_milliarcsecond() -> (
    None
):
    """Apophis seen from the geocentre 0.1 days after its closest approach
    (0.0004 au): the light time is solved from the geometry, and the sky
    direction the ephemeris reports is the direction from the geocentre to the
    target where it was at emission."""
    c_au_day = 299792.458 * 86400.0 / _AU_KM
    orbit = _orbit(_APOPHIS, mjd=61000.0)
    config = PropagationConfig(advanced=AdvancedIntegratorConfig(epsilon=1e-12))
    t = 62240.0
    ephemeris = generate_ephemeris(
        orbit,
        Observers.from_code("500", Epochs.from_mjd([t], scale="tdb")),
        config=EphemerisConfig(propagation=config),
    ).ephemeris
    earth = get_states("Earth", "SSB", Epochs.from_mjd(np.array([t]), scale="tdb"), frame="icrf")
    geocentre = np.array([earth.x[0].as_py(), earth.y[0].as_py(), earth.z[0].as_py()])
    tau = 0.0
    for _ in range(6):
        state = propagate(orbit, Epochs.from_mjd(np.array([t - tau]), scale="tdb"), config)
        moved = transform_orbits(
            CartesianOrbits.from_kwargs(orbit_id=["o"], coordinates=state.states.coordinates),
            "cartesian",
            frame="icrf",
            origin=Origin.SSB,
        ).orbits.coordinates
        target = np.array([moved.x[0].as_py(), moved.y[0].as_py(), moved.z[0].as_py()])
        tau = float(np.linalg.norm(target - geocentre)) / c_au_day
    direction = target - geocentre
    lat = math.degrees(math.asin(direction[2] / np.linalg.norm(direction)))
    lon = math.degrees(math.atan2(direction[1], direction[0])) % 360.0
    coords = ephemeris.coordinates
    d_lon = ((coords.lon[0].as_py() - lon + 180.0) % 360.0 - 180.0) * math.cos(math.radians(lat))
    d_lat = coords.lat[0].as_py() - lat
    assert math.hypot(d_lon, d_lat) * 3.6e6 < 0.1, f"{math.hypot(d_lon, d_lat) * 3.6e6:.3f} mas"


# ── A propagation that carries a covariance flies the same trajectory ───────


@pytest.mark.parametrize("integrator", [IntegratorChoice.GR15, IntegratorChoice.DOP853])
def test_a_covariance_does_not_change_the_nominal_trajectory(integrator: IntegratorChoice) -> None:
    config = PropagationConfig(
        advanced=AdvancedIntegratorConfig(integrator=integrator, epsilon=1e-7)
    )
    target = Epochs.from_mjd(np.array([60000.0 + 3650.0]), scale="tdb")
    plain = propagate(_orbit(_NEAR_EARTH), target, config).states.coordinates
    carried = propagate(_orbit(_NEAR_EARTH, width=6), target, config).states.coordinates
    for axis in ("x", "y", "z", "vx", "vy", "vz"):
        assert getattr(plain, axis)[0].as_py() == getattr(carried, axis)[0].as_py(), axis


# ── An orbit that strikes a body in a cloud: said, not flown through ────────


def test_a_cloud_with_members_that_strike_the_body_says_so() -> None:
    """The nominal misses the Earth by 9,000 km; a 3,000 km cloud has members
    that strike it. Sigma points report the cloud as incomplete, and Monte
    Carlo reports that it is conditioned on the members that survived."""
    t0 = 61000.0
    ep = Epochs.from_mjd(np.array([t0]), scale="tdb")
    earth = get_states("Earth", "SSB", ep, frame="icrf")
    e = np.array([earth.x[0].as_py(), earth.y[0].as_py(), earth.z[0].as_py()])
    ev = np.array([earth.vx[0].as_py(), earth.vy[0].as_py(), earth.vz[0].as_py()])
    ra, dec = math.radians(40.0), math.radians(25.0)
    u = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
    side = np.cross(u, [0, 0, 1.0])
    side /= np.linalg.norm(side)
    pos = e + (30000.0 / _AU_KM) * u + (9000.0 / _AU_KM) * side
    vel = ev - (12.0 * 86400.0 / _AU_KM) * u
    sigma = 3000.0 / _AU_KM
    coords = CartesianCoordinates.from_kwargs(
        epochs=ep,
        x=[pos[0]],
        y=[pos[1]],
        z=[pos[2]],
        vx=[vel[0]],
        vy=[vel[1]],
        vz=[vel[2]],
        frame="icrf",
        origin=["SSB"],
    )
    cloud = CartesianOrbits.from_kwargs(
        orbit_id=["near-miss"],
        coordinates=coords,
        covariance=PackedJoints.from_joints(
            [_joint(6, (sigma**2,) * 3 + ((sigma * 1e-6) ** 2,) * 3)]
        ),
    )
    later = Epochs.from_mjd(np.array([t0 + 0.5]), scale="tdb")
    sigma_point = propagate(cloud, later, PropagationConfig(uncertainty_method="sigma_point"))
    assert "sigma_point_cloud_incomplete" in sigma_point.warnings.kind.to_pylist()
    monte_carlo = propagate(
        cloud, later, PropagationConfig(uncertainty_method=MonteCarlo(n_samples=400))
    )
    assert "monte_carlo_conditioned_on_survival" in monte_carlo.warnings.kind.to_pylist()


# ── A fit the observations cannot determine is refused ───────────────────────


@pytest.fixture(scope="module")
def apophis_optical():
    optical, _radar = read_ades(_FIXTURE)
    return optical


@pytest.mark.parametrize("n_observations", [1, 2])
def test_a_refine_on_fewer_observations_than_it_needs_is_refused(
    apophis_optical, n_observations: int
) -> None:
    seed = determine(apophis_optical[:120]).single().orbit
    with pytest.raises(RuntimeError):
        refine(seed, apophis_optical[:n_observations])


# ── A fit that combines optical and radar publishes the radar's covariance ──


def _radar(delays: list[float]) -> ADESRadarObservations:
    n = len(delays)
    return ADESRadarObservations.from_kwargs(
        perm_id=["99942"] * n,
        prov_id=[None] * n,
        trk_sub=[None] * n,
        trx=["251"] * n,
        rcv=["251"] * n,
        obs_time=[
            "2013-01-03T16:00:00.000Z",
            "2013-01-05T16:10:00.000Z",
            "2013-01-07T16:20:00.000Z",
            "2013-01-09T16:30:00.000Z",
        ],
        observable=["delay"] * n,
        delay=delays,
        rms_delay=[1.0] * n,
        doppler=[None] * n,
        rms_doppler=[None] * n,
        frq=[2380.0] * n,
        com=[True] * n,
        log_snr=[None] * n,
        remarks=[None] * n,
    )


@pytest.mark.parametrize(
    ("solve_for", "delays"),
    [
        (SolveForParams.STATE_ONLY, [97.414680, 96.916238, 96.602469, 96.508365]),
        (SolveForParams.STATE_AND_NONGRAV, [97.418043, 96.919519, 96.605677, 96.511511]),
    ],
)
def test_optical_and_radar_publish_a_tighter_covariance_than_optical_alone(
    apophis_optical, solve_for: SolveForParams, delays: list[float]
) -> None:
    """Four Arecibo delays (round-trip seconds, 1 microsecond each, set to what
    the optical-only orbit predicts) over the 2012-2013 optical arc pin the
    range: the published position sigma falls by well over half. A covariance
    that ignores the radar equals the optical-only one."""
    months = [t[:7] for t in apophis_optical.table.column("obs_time").to_pylist()]
    keep = np.array(
        [i for i, m in enumerate(months) if "2012-12" <= m <= "2013-02"], dtype=np.int64
    )
    arc = apophis_optical.take(keep)
    config = ODConfig(solve_for=solve_for)
    alone = determine(arc, config=config).single()
    both = determine(arc, radar=_radar(delays), config=config).single()

    def sigmas(fit) -> np.ndarray:
        block = fit.orbit.covariance.joint(0).state_block()
        return np.sqrt(np.diag(block)[:3])

    ratio = sigmas(both) / sigmas(alone)
    assert np.all(ratio < 0.5), f"radar left the position sigma at {ratio} of optical-only"


# ── Output representation of a fit without an initial orbit ─────────────────


@pytest.mark.parametrize(
    ("representation", "type_name"),
    [("keplerian", "KeplerianOrbits"), ("cometary", "CometaryOrbits")],
)
def test_an_unseeded_fit_delivers_the_representation_asked_for(
    apophis_optical, representation: str, type_name: str
) -> None:
    fit = determine(
        apophis_optical[:60], config=ODConfig(output_representation=representation)
    ).single()
    assert type(fit.orbit).__name__ == type_name


# ── A seed in another frame or about another origin is converted ────────────


@pytest.mark.parametrize("frame", [Frame.ICRF, Frame.ECLIPTICJ2000])
@pytest.mark.parametrize("origin", [Origin.SSB, Origin.EARTH])
def test_a_seed_in_another_frame_or_origin_is_used_as_given(
    apophis_optical, frame: Frame, origin: Origin
) -> None:
    months = [t[:7] for t in apophis_optical.table.column("obs_time").to_pylist()]
    keep = np.array(
        [i for i, m in enumerate(months) if "2012-12" <= m <= "2013-02"], dtype=np.int64
    )
    arc = apophis_optical.take(keep)
    seed = determine(arc).single().orbit
    key = str(seed.object_id[0].as_py())
    moved = transform_orbits(seed, "cartesian", frame=frame, origin=origin).orbits
    fit = determine(arc, initial_orbits={key: moved}).single()
    assert fit.converged


# ── The MPC 80-column reader and a space-based observation ──────────────────


def _mpc_line(columns: list[tuple[int, str]]) -> str:
    """An 80-column line with each text placed at its 1-indexed start column."""
    line = [" "] * 80
    for start, text in columns:
        line[start - 1 : start - 1 + len(text)] = text
    return "".join(line)


def test_a_two_line_space_based_mpc_record_loads() -> None:
    """A satellite observation is two 80-column lines: the observation and the
    observer's position. The text is made up for this test (not an MPC
    record): an object number, a date, a sky position and the station 245."""
    ground = _mpc_line(
        [
            (1, "99942"),
            (16, "2012 12 23.12345"),
            (33, "04 12 34.56"),
            (45, "+12 34 56.7"),
            (66, "19.5"),
            (71, "V"),
            (78, "F51"),
        ]
    )
    space_1 = _mpc_line(
        [
            (1, "99942"),
            (15, "S"),
            (16, "2013 01 09.41667"),
            (33, "05 13 14.20"),
            (45, "+11 02 01.5"),
            (66, "19.5"),
            (71, "V"),
            (78, "245"),
        ]
    )
    space_2 = _mpc_line(
        [
            (1, "99942"),
            (15, "s"),
            (16, "2013 01 09.41667"),
            (33, "1"),
            (35, "+" + "123456.7890".rjust(10)),
            (47, "-" + "234567.8910".rjust(10)),
            (59, "+" + "34567.1230".rjust(10)),
            (78, "245"),
        ]
    )
    optical, radar = read_ades(f"{ground}\n{space_1}\n{space_2}")
    assert len(radar) == 0
    assert optical.stn.to_pylist() == ["F51", "245"]
