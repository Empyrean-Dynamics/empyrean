"""A burn is fitted from Python: ``thrust_arcs=`` on ``determine``, ``refine``
and ``evaluate``, the solved record on ``DetermineResult.thrust``, and the
refusals by name.

The craft is synthetic (``empyrean-c/tests/fixtures/synburn.psv``, 117 rows from
F51 at 0.3 arcsec): one zero-thrust arc over [60220, 60221] TDB whose
correction is the burn, between two tracking arcs. The truth flew
(3.0e-6, -2.0e-6, 1.5e-6) au/day in ICRF. The same craft is fitted from Rust,
the command line and C in ``empyrean/tests/burn_fit.rs`` and
``empyrean-cli/tests/burn_fit.rs``; the Python and command-line results are
compared bit for bit below.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    CovarianceKind,
    DebiasingConfig,
    Epochs,
    JointFunctional,
    JointProvenance,
    JointQuality,
    ODConfig,
    Origin,
    PackedJoint,
    PackedJoints,
    RejectionConfig,
    SolveFor,
    ThrustArc,
    ThrustParams,
    VelocityTangent,
    read_ades,
)
from empyrean.io.orbits import read_orbits_json, write_orbits_json

FIXTURE = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures" / "synburn.psv"
T0 = 60200.0
SEED = (1.030032012, -0.136074755, -0.062001435, 0.004817447, 0.012473324, 0.007707839)
TRUTH_ICRF = np.array([3.0e-6, -2.0e-6, 1.5e-6])
BURN_VARIANCE = 1e-10


def _joint(burn: bool) -> PackedJoint:
    diag = [1e-10] * 3 + [1e-12] * 3 + ([BURN_VARIANCE] * 3 if burn else [])
    n = len(diag)
    tri = [diag[i] if i == j else 0.0 for i in range(n) for j in range(i + 1)]
    return PackedJoint(
        layout_present=0b111 << 5 if burn else 0,
        layout_considered=0,
        layout_marginalized=0,
        width=n,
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


def _seed(burn: bool = True, orbit_id: str = "BURN") -> CartesianOrbits:
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[T0], scale="tdb"),
        x=[SEED[0]],
        y=[SEED[1]],
        z=[SEED[2]],
        vx=[SEED[3]],
        vy=[SEED[4]],
        vz=[SEED[5]],
        frame="icrf",
        origin=[str(Origin.SUN)],
    )
    orbits = CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id], object_id=[orbit_id], coordinates=coords
    )
    return orbits.set_column("covariance", PackedJoints.from_joints([_joint(burn)]))


def _record(frame: str = "icrf") -> ThrustParams:
    arc = ThrustArc(
        start_mjd=T0 + 20,
        end_mjd=T0 + 21,
        scale="tdb",
        thrust_n=0.0,
        mass_kg=1000.0,
        steering=VelocityTangent(),
        sharpness=100.0,
        central_body=Origin.SUN,
    )
    return ThrustParams(arcs=[arc], dv_corrections=[(0.0, 0.0, 0.0)], dv_frame=frame)


def _plain() -> ODConfig:
    """One fit of the rows as they are, solving only the state."""
    return ODConfig(
        rejection=RejectionConfig(enabled=False), debiasing=DebiasingConfig(enabled=False)
    )


def _config(burn: str = "solved", seed_prior: str = "starting_point") -> ODConfig:
    return ODConfig(
        seed_prior=seed_prior,
        solve_for_flags=SolveFor(thrust=[burn]),
        rejection=RejectionConfig(enabled=False),
        debiasing=DebiasingConfig(enabled=False),
    )


@pytest.fixture(scope="module")
def obs():
    optical, _radar = read_ades(FIXTURE)
    return optical


@pytest.fixture(scope="module")
def solved(obs):
    return empyrean.refine(_seed(), obs, config=_config(), thrust_arcs=_record())


def _ecliptic(v):
    eps = np.radians(84381.448 / 3600.0)
    s, c = np.sin(eps), np.cos(eps)
    return np.array([v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]])


def _tri(fit) -> np.ndarray:
    return np.asarray(fit.orbit.covariance.joint(0).tri)


def _bare(orbit: CartesianOrbits) -> CartesianOrbits:
    """The same state with no covariance and no burn axes."""
    c = orbit.coordinates
    coords = CartesianCoordinates.from_kwargs(
        epochs=c.epochs,
        x=c.x,
        y=c.y,
        z=c.z,
        vx=c.vx,
        vy=c.vy,
        vz=c.vz,
        frame=c.frame,
        origin=c.origin,
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=orbit.orbit_id, object_id=orbit.object_id, coordinates=coords
    )


def test_a_solved_burn_comes_back_on_the_result_in_the_frame_of_its_record(solved):
    assert solved.thrust is not None
    assert solved.thrust.dv_frame == "icrf"
    assert solved.dv_frame == "icrf"
    assert len(solved.thrust.arcs) == 1
    v = np.asarray(solved.thrust.dv_corrections[0])
    assert np.array_equal(v, np.asarray(solved.orbit_dv_corrections[0]))
    joint = solved.orbit.covariance.joint(0)
    assert joint.width == 9 and joint.layout_present == 0b111 << 5
    sigma = np.sqrt(np.diag(_tri_matrix(joint))[6:9])
    assert np.all(np.abs(v - TRUTH_ICRF) / sigma <= 3.0), (v, TRUTH_ICRF, sigma)
    assert np.all(np.abs(v) > 3.0 * sigma)


def _tri_matrix(joint) -> np.ndarray:
    n = joint.width
    m = np.zeros((n, n))
    k = 0
    for i in range(n):
        for j in range(i + 1):
            m[i, j] = m[j, i] = joint.tri[k]
            k += 1
    return m


def test_the_two_frames_give_one_burn_in_space(obs, solved):
    ecl = empyrean.refine(_seed(), obs, config=_config(), thrust_arcs=_record("ecliptic_j2000"))
    assert ecl.thrust.dv_frame == "ecliptic_j2000"
    sigma = np.sqrt(np.diag(_tri_matrix(solved.orbit.covariance.joint(0)))[6:9])
    gap = np.abs(_ecliptic(solved.thrust.dv_corrections[0]) - ecl.thrust.dv_corrections[0])
    assert np.all(gap / sigma <= 1e-3), gap / sigma


def test_the_solved_record_flies_the_fitted_orbit_through_the_observations(obs, solved):
    again = empyrean.evaluate(solved.orbit, obs, config=_plain(), thrust_arcs=solved.thrust)
    assert again.summary.rms_ra_arcsec < 0.45 and again.summary.rms_dec_arcsec < 0.45
    # Delivered at its last observation, after the burn: flown back to a date
    # before it, the orbit crosses the burn.
    epochs = Epochs.from_kwargs(mjd=[T0 + 10.0], scale="tdb")
    flown = empyrean.propagate(solved.orbit, epochs, thrust_arcs=[solved.thrust])
    assert len(flown.states) == 1
    plain = ThrustParams(arcs=solved.thrust.arcs, dv_corrections=[(0.0, 0.0, 0.0)], dv_frame="icrf")
    state_only = _bare(solved.orbit)
    bare = empyrean.propagate(state_only, epochs, thrust_arcs=[plain])
    fc, bc = flown.states.coordinates, bare.states.coordinates
    dx = np.linalg.norm(
        [float(np.asarray(getattr(fc, k))[0] - np.asarray(getattr(bc, k))[0]) for k in "xyz"]
    )
    assert dx > 1e-5, f"the solved burn moves the orbit by {dx} au"


def test_a_considered_burn_is_held_and_widens_the_state(obs):
    considered = empyrean.refine(_seed(), obs, config=_config("considered"), thrust_arcs=_record())
    fixed = empyrean.refine(_seed(burn=False), obs, config=_plain(), thrust_arcs=_record())
    assert np.asarray(considered.thrust.dv_corrections[0]).tolist() == [0.0, 0.0, 0.0]
    assert considered.thrust_delta_m_per_s is None, "nothing was solved"
    wide = np.trace(_tri_matrix(considered.orbit.covariance.joint(0))[:3, :3])
    narrow = np.trace(_tri_matrix(fixed.orbit.covariance.joint(0))[:3, :3])
    assert wide > 1.5 * narrow


def test_determine_takes_the_record_keyed_as_the_seeds(obs):
    fits = empyrean.determine(
        obs,
        {"BURN": _seed()},
        config=_config(seed_prior="parameters"),
        thrust_arcs={"BURN": _record()},
    )
    fit = fits.single()
    assert fit.thrust is not None and fit.thrust.dv_frame == "icrf"
    v = np.asarray(fit.thrust.dv_corrections[0])
    sigma = np.sqrt(np.diag(_tri_matrix(fit.orbit.covariance.joint(0)))[6:9])
    assert np.all(np.abs(v - TRUTH_ICRF) / sigma <= 3.0), (v, TRUTH_ICRF, sigma)
    assert np.array_equal(v, np.asarray(fit.orbit_dv_corrections[0]))


def test_a_declared_burn_variance_under_the_default_seed_prior_is_refused_by_name(obs):
    """The default `seed_prior` reads nothing the seed declares; a burn whose
    variance rides the seed is refused and the text names the prior it needs,
    never solved with the variance dropped."""
    cfg = ODConfig(
        solve_for_flags=SolveFor(thrust=["solved"]),
        rejection=RejectionConfig(enabled=False),
        debiasing=DebiasingConfig(enabled=False),
    )
    assert cfg.seed_prior == "starting_point"
    with pytest.raises(Exception, match=r"seed_prior = parameters") as caught:
        empyrean.determine(
            obs, {"BURN": _seed()}, config=cfg, thrust_arcs={"BURN": _record()}
        ).single()
    assert "thrust" in str(caught.value) and "starting_point" in str(caught.value)


def test_the_refusals_name_the_mistake(obs):
    seeds = {"BURN": _seed()}
    cfg = _config()
    with pytest.raises(ValueError, match="OTHER"):
        empyrean.determine(obs, seeds, config=cfg, thrust_arcs={"OTHER": _record()})
    ghost = {"BURN": _seed(), "GHOST": _seed(orbit_id="GHOST")}
    with pytest.raises(ValueError, match="GHOST"):
        empyrean.determine(obs, ghost, config=cfg, thrust_arcs={"GHOST": _record()})
    with pytest.raises(TypeError, match="ThrustParams"):
        empyrean.determine(obs, seeds, config=cfg, thrust_arcs={"BURN": [1, 2, 3]})
    with pytest.raises(TypeError, match="ThrustParams"):
        empyrean.refine(_seed(), obs, config=cfg, thrust_arcs=[_record()])
    with pytest.raises(TypeError, match="ThrustParams"):
        empyrean.evaluate(_seed(), obs, config=cfg, thrust_arcs="burns")
    with pytest.raises(TypeError, match="dict"):
        empyrean.determine(obs, seeds, config=cfg, thrust_arcs=_record())


# ----- the command line -------------------------------------------------------


def _cli() -> Path:
    env = os.environ.get("EMPYREAN_CLI")
    assert env and Path(env).exists(), "EMPYREAN_CLI must name the built empyrean binary"
    return Path(env)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    cli = _cli()
    env = dict(os.environ)
    env["DYLD_LIBRARY_PATH"] = str(cli.parent)
    env["LD_LIBRARY_PATH"] = str(cli.parent)
    env["EMPYREAN_OFFLINE"] = "1"
    data = os.environ["EMPYREAN_DATA_DIR"]
    return subprocess.run(
        [str(cli), "--data-dir", data, *args], env=env, capture_output=True, text=True, check=False
    )


def _burns_file(tmp_path: Path) -> Path:
    path = tmp_path / "burns.json"
    path.write_text(
        json.dumps(
            {
                "arcs": [
                    {
                        "start_mjd": T0 + 20,
                        "end_mjd": T0 + 21,
                        "scale": "tdb",
                        "thrust_n": 0.0,
                        "mass_kg": 1000.0,
                        "steering": {"type": "velocity_tangent"},
                        "sharpness": 100.0,
                        "central_body": 10,
                    }
                ],
                "dv_corrections": [[0.0, 0.0, 0.0]],
                "dv_frame": "icrf",
            }
        )
    )
    return path


def _bits(values) -> list[int]:
    return [int(v) for v in np.asarray(values, dtype=np.float64).ravel().view(np.uint64)]


@pytest.mark.parametrize("frame", ["icrf", "ecliptic_j2000"])
def test_the_command_line_and_python_solve_the_same_burn_bit_for_bit(tmp_path, obs, frame):
    """`empyrean refine --thrust-arcs` against `refine(thrust_arcs=)`: the
    corrections (the file `--thrust-output` writes, which `propagate
    --thrust-arcs` reads back), their frame, the joint with the burn's
    covariance and the fitted state agree to the last bit. The command line
    is in turn compared with the Rust library (`empyrean-cli/tests/burn_fit.rs`),
    and the Rust library with C (`empyrean/tests/burn_fit.rs`)."""
    seed_file = tmp_path / "seed.json"
    write_orbits_json(str(seed_file), _seed(burn=False))
    burns = tmp_path / "burns.json"
    burns.write_text(_burns_json(frame))
    out = tmp_path / "out"
    solved_file = tmp_path / "solved.json"
    proc = _run_cli(
        "refine", str(seed_file), str(FIXTURE), "--thrust-arcs", str(burns),
        "--thrust-segments", "1", "--thrust-variance", str(BURN_VARIANCE),
        "--thrust-output", str(solved_file), "--out-dir", str(out), "--format", "json",
        "--rejection", "off", "--no-debiasing",
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    py = empyrean.refine(_seed(), obs, config=_config(), thrust_arcs=_record(frame))
    cli = json.loads(solved_file.read_text())
    assert cli["dv_frame"] == frame == py.thrust.dv_frame
    assert _bits(cli["dv_corrections"][0]) == _bits(py.thrust.dv_corrections[0])
    back = read_orbits_json(str(out / "fitted_orbits.json"))
    cj, pj = back.covariance.joint(0), py.orbit.covariance.joint(0)
    assert cj.layout_present == pj.layout_present
    assert _bits(cj.tri) == _bits(pj.tri), "the joint, burn covariance included"
    for k in ("x", "y", "z", "vx", "vy", "vz"):
        assert _bits(getattr(back.coordinates, k)) == _bits(getattr(py.orbit.coordinates, k)), k


def _burns_json(frame: str) -> str:
    return json.dumps(
        {
            "arcs": [
                {
                    "start_mjd": T0 + 20,
                    "end_mjd": T0 + 21,
                    "scale": "tdb",
                    "thrust_n": 0.0,
                    "mass_kg": 1000.0,
                    "steering": {"type": "velocity_tangent"},
                    "sharpness": 100.0,
                    "central_body": 10,
                }
            ],
            "dv_corrections": [[0.0, 0.0, 0.0]],
            "dv_frame": frame,
        }
    )


def test_the_solved_record_the_command_line_writes_flies_in_python(tmp_path, obs):
    """The file `--thrust-output` writes is the file `propagate --thrust-arcs`
    reads, and the record in it is the one Python's `propagate` takes."""
    seed_file = tmp_path / "seed.json"
    write_orbits_json(str(seed_file), _seed(burn=False))
    burns = tmp_path / "burns.json"
    burns.write_text(_burns_json("icrf"))
    solved_file = tmp_path / "solved.json"
    proc = _run_cli(
        "refine", str(seed_file), str(FIXTURE), "--thrust-arcs", str(burns),
        "--thrust-segments", "1", "--thrust-variance", str(BURN_VARIANCE),
        "--thrust-output", str(solved_file), "--out-dir", str(tmp_path / "out"),
        "--format", "json", "--rejection", "off", "--no-debiasing",
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    flown = _run_cli(
        "propagate", "--input", str(tmp_path / "out" / "fitted_orbits.json"), "--epoch",
        "60250", "--scale", "tdb", "--thrust-arcs", str(solved_file), "--out-dir",
        str(tmp_path / "p"), "--format", "json",
    )  # fmt: skip
    assert flown.returncode == 0, flown.stderr
    rec = json.loads(solved_file.read_text())
    orbit = read_orbits_json(str(tmp_path / "out" / "fitted_orbits.json"))
    record = ThrustParams(
        arcs=[
            ThrustArc(
                start_mjd=T0 + 20, end_mjd=T0 + 21, scale="tdb", thrust_n=0.0, mass_kg=1000.0,
                steering=VelocityTangent(), sharpness=100.0, central_body=Origin.SUN,
            )
        ],
        dv_corrections=[tuple(rec["dv_corrections"][0])],
        dv_frame=rec["dv_frame"],
    )  # fmt: skip
    ep = Epochs.from_kwargs(mjd=[60250.0], scale="tdb")
    py = empyrean.propagate(orbit, ep, thrust_arcs=[record])
    states = json.loads((tmp_path / "p" / "states.json").read_text())
    assert len(states) == 1
    assert float(np.asarray(py.states.coordinates.x)[0]) == pytest.approx(
        states[0]["elements"][0], abs=1e-12
    )


def test_a_fit_with_no_record_has_no_thrust_on_its_result(obs):
    plain = empyrean.refine(
        _seed(burn=False),
        obs,
        config=ODConfig(
            rejection=RejectionConfig(enabled=False), debiasing=DebiasingConfig(enabled=False)
        ),
    )
    assert plain.thrust is None


def test_the_built_system_forms_take_the_record_too(obs, solved):
    system = empyrean.build_system()
    again = system.refine(_seed(), obs, config=_config(), thrust_arcs=_record())
    assert np.array_equal(again.thrust.dv_corrections, solved.thrust.dv_corrections)
    held = system.evaluate(solved.orbit, obs, config=_plain(), thrust_arcs=solved.thrust)
    assert held.summary.rms_ra_arcsec < 0.45
    fits = system.determine(
        obs,
        {"BURN": _seed()},
        config=_config(seed_prior="parameters"),
        thrust_arcs={"BURN": _record()},
    )
    assert fits.single().thrust is not None
    with pytest.raises(TypeError, match="ThrustParams"):
        system.refine(_seed(), obs, config=_config(), thrust_arcs="burns")
