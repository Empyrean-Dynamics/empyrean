"""The basis a fit is delivered in: ``ODConfig.frame`` and
``ODConfig.output_representation`` move the orbit AND its full joint
covariance together, through the engine's transform.

Each assertion compares the WHOLE 6x6 against an independent computation
written in this file (a rotation by the IAU 1976 obliquity; a numerical
Jacobian of a hand-written Cartesian-to-Keplerian conversion), never against
the engine's own transform. The same fit is run three times: ICRF Cartesian
(the reference), ecliptic Cartesian, and ICRF Keplerian. This is the Python
leg of the Rust test ``od_output_basis`` (same construction, same
tolerances), so the two channels are held to one independent oracle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from empyrean import Frame, determine, read_ades
from empyrean.od.result import CovarianceRepresentation, ODConfig

FIXTURE = Path(__file__).parent / "fixtures" / "99942_apophis_multiapp.psv"

OBLIQUITY_RAD = 84381.448 * np.pi / 648000.0
# The Sun's GM in au^3/day^2 (DE440), for the independent element conversion.
GM_SUN = 2.959_122_082_855_911_5e-4


@pytest.fixture(scope="module")
def observations():
    assert FIXTURE.exists(), f"missing fixture: {FIXTURE}"
    optical, _radar = read_ades(FIXTURE)
    return optical


def _fit(observations, frame: Frame, rep: CovarianceRepresentation):
    cfg = ODConfig(frame=frame, output_representation=rep)
    fit = determine(observations, config=cfg).single()
    assert fit.converged, f"the fit did not converge: {fit.termination!r}"
    return fit


def _cartesian_state(fit) -> np.ndarray:
    c = fit.orbit.coordinates
    return np.array(
        [
            c.x[0].as_py(),
            c.y[0].as_py(),
            c.z[0].as_py(),
            c.vx[0].as_py(),
            c.vy[0].as_py(),
            c.vz[0].as_py(),
        ]
    )


def _rotation_state_jacobian() -> np.ndarray:
    s, c = np.sin(OBLIQUITY_RAD), np.cos(OBLIQUITY_RAD)
    r = np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
    j = np.zeros((6, 6))
    j[:3, :3] = r
    j[3:, 3:] = r
    return j


def _keplerian(x: np.ndarray) -> np.ndarray:
    """Cartesian state to (a, e, i, raan, argp, M), angles in degrees, from
    the two-body relations."""
    r, v = x[:3], x[3:]
    rn = np.linalg.norm(r)
    h = np.cross(r, v)
    hn = np.linalg.norm(h)
    k = np.cross(v, h)
    e_vec = k / GM_SUN - r / rn
    e = np.linalg.norm(e_vec)
    a = 1.0 / (2.0 / rn - v @ v / GM_SUN)
    inc = np.arccos(h[2] / hn)
    n = np.array([-h[1], h[0], 0.0])
    nn = np.linalg.norm(n)
    raan = np.arccos(n[0] / nn)
    if n[1] < 0.0:
        raan = 2.0 * np.pi - raan
    argp = np.arccos(n @ e_vec / (nn * e))
    if e_vec[2] < 0.0:
        argp = 2.0 * np.pi - argp
    nu = np.arccos(e_vec @ r / (e * rn))
    if r @ v < 0.0:
        nu = 2.0 * np.pi - nu
    ecc_anom = 2.0 * np.arctan(np.sqrt((1.0 - e) / (1.0 + e)) * np.tan(nu / 2.0))
    m = ecc_anom - e * np.sin(ecc_anom)
    d = 180.0 / np.pi
    return np.array([a, e, inc * d, raan * d, argp * d, np.mod(m, 2.0 * np.pi) * d])


def _wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def _keplerian_jacobian(x: np.ndarray) -> np.ndarray:
    """Central-difference Jacobian of ``_keplerian`` at ``x``, angle
    differences wrapped."""
    j = np.zeros((6, 6))
    for c in range(6):
        h = 1e-6 * max(abs(x[c]), 1e-3)
        xp, xm = x.copy(), x.copy()
        xp[c] += h
        xm[c] -= h
        diff = _keplerian(xp) - _keplerian(xm)
        for r in range(3, 6):
            diff[r] = _wrap_deg(diff[r])
        j[:, c] = diff / (2.0 * h)
    return j


def _assert_matrix_close(got: np.ndarray, want: np.ndarray, tol: float, what: str) -> None:
    """Every entry within ``tol`` of the expected matrix, relative to its
    scale: the larger of the matching diagonals' geometric mean and a floor
    (a covariance entry is judged against the variances it correlates)."""
    assert got.shape == want.shape == (6, 6), what
    d = np.sqrt(np.abs(np.diag(want)))
    scale = np.maximum(np.outer(d, d), np.finfo(float).tiny)
    err = np.abs(got - want) / scale
    assert err.max() <= tol, (
        f"{what}: worst entry error {err.max():.3e} exceeds {tol:.1e}\n{got}\n{want}"
    )


def test_the_ecliptic_frame_rotates_the_orbit_and_its_whole_covariance(observations):
    icrf = _fit(observations, Frame.ICRF, CovarianceRepresentation.CARTESIAN)
    ecl = _fit(observations, Frame.ECLIPTICJ2000, CovarianceRepresentation.CARTESIAN)

    assert icrf.orbit.coordinates.frame == Frame.ICRF.value
    assert ecl.orbit.coordinates.frame == Frame.ECLIPTICJ2000.value

    # The state: position and velocity each rotated.
    s0 = _cartesian_state(icrf)
    j = _rotation_state_jacobian()
    want_state = j @ s0
    got_state = _cartesian_state(ecl)
    np.testing.assert_allclose(got_state, want_state, rtol=1e-9, atol=1e-15)

    # The whole covariance: the 6x6 on the result and the one on the delivered
    # orbit's packed joint, against J P J^T.
    want_cov = j @ np.asarray(icrf.covariance) @ j.T
    _assert_matrix_close(np.asarray(ecl.covariance), want_cov, 1e-8, "result covariance")
    joint = ecl.orbit.covariance.joint(0)
    assert joint is not None, "the delivered orbit carries its joint"
    _assert_matrix_close(
        np.asarray(joint.state_block(), dtype=float), want_cov, 1e-8, "orbit joint state block"
    )
    # A rotation leaves the trace of the position and velocity blocks alone.
    for lo in (0, 3):
        t_ecl = np.trace(np.asarray(ecl.covariance)[lo : lo + 3, lo : lo + 3])
        t_icrf = np.trace(np.asarray(icrf.covariance)[lo : lo + 3, lo : lo + 3])
        assert abs(t_ecl - t_icrf) <= 1e-9 * t_icrf


def test_a_keplerian_output_is_delivered_with_the_whole_covariance_transformed(observations):
    cart = _fit(observations, Frame.ICRF, CovarianceRepresentation.CARTESIAN)
    kep = _fit(observations, Frame.ICRF, CovarianceRepresentation.KEPLERIAN)

    assert kep.covariance_representation == CovarianceRepresentation.KEPLERIAN
    c = kep.orbit.coordinates
    got_el = np.array(
        [
            c.a[0].as_py(),
            c.e[0].as_py(),
            c.i[0].as_py(),
            c.raan[0].as_py(),
            c.ap[0].as_py(),
            c.ma[0].as_py(),
        ]
    )
    x = _cartesian_state(cart)
    want_el = _keplerian(x)
    for k in range(6):
        d = _wrap_deg(got_el[k] - want_el[k]) if k >= 3 else got_el[k] - want_el[k]
        assert abs(d) <= 1e-6 * max(abs(want_el[k]), 1.0), (
            f"element {k}: got {got_el[k]} want {want_el[k]}"
        )

    # The whole covariance against J P J^T with an independent Jacobian.
    want_cov = _keplerian_jacobian(x) @ np.asarray(cart.covariance) @ _keplerian_jacobian(x).T
    _assert_matrix_close(np.asarray(kep.covariance), want_cov, 1e-4, "result covariance (degrees)")
    joint = kep.orbit.covariance.joint(0)
    assert joint is not None, "the delivered orbit carries its joint"
    _assert_matrix_close(
        np.asarray(joint.state_block(), dtype=float), want_cov, 1e-4, "orbit joint state block"
    )


def _cometary(x: np.ndarray, t0: float, ref_tp: float) -> np.ndarray:
    """Cartesian state at ``t0`` to (q, e, i, raan, argp, tp): the Keplerian
    set with the perihelion distance for ``a`` and the perihelion time for
    the mean anomaly, ``tp = t0 - M / n`` taken on the revolution nearest
    ``ref_tp`` (the period shift is removed so the map is smooth)."""
    a, e, inc, raan, argp, m_deg = _keplerian(x)
    n = np.sqrt(GM_SUN / a**3)
    period = 2.0 * np.pi / n
    tp = t0 - np.deg2rad(m_deg) / n
    tp -= period * np.round((tp - ref_tp) / period)
    return np.array([a * (1.0 - e), e, inc, raan, argp, tp])


def _cometary_jacobian(x: np.ndarray, t0: float, ref_tp: float) -> np.ndarray:
    j = np.zeros((6, 6))
    for c in range(6):
        h = 1e-6 * max(abs(x[c]), 1e-3)
        xp, xm = x.copy(), x.copy()
        xp[c] += h
        xm[c] -= h
        diff = _cometary(xp, t0, ref_tp) - _cometary(xm, t0, ref_tp)
        for r in range(3, 5):
            diff[r] = _wrap_deg(diff[r])
        j[:, c] = diff / (2.0 * h)
    return j


def test_a_cometary_output_is_delivered_with_the_whole_covariance_transformed(observations):
    cart = _fit(observations, Frame.ICRF, CovarianceRepresentation.CARTESIAN)
    com = _fit(observations, Frame.ICRF, CovarianceRepresentation.COMETARY)

    assert com.covariance_representation == CovarianceRepresentation.COMETARY
    c = com.orbit.coordinates
    got = np.array(
        [
            c.q[0].as_py(),
            c.e[0].as_py(),
            c.i[0].as_py(),
            c.raan[0].as_py(),
            c.ap[0].as_py(),
            float(c.perihelion_epochs.mjd_tdb()[0]),
        ]
    )
    x = _cartesian_state(cart)
    t0 = float(c.epochs.mjd_tdb()[0])
    want = _cometary(x, t0, ref_tp=got[5])
    for k in range(6):
        d = _wrap_deg(got[k] - want[k]) if k in (3, 4) else got[k] - want[k]
        assert abs(d) <= 1e-6 * max(abs(want[k]), 1.0), f"element {k}: got {got[k]} want {want[k]}"

    # The whole covariance (angles in degrees, tp in days) against J P J^T
    # with an independent numerical Jacobian.
    jac = _cometary_jacobian(x, t0, ref_tp=got[5])
    want_cov = jac @ np.asarray(cart.covariance) @ jac.T
    _assert_matrix_close(np.asarray(com.covariance), want_cov, 1e-4, "result covariance")
    joint = com.orbit.covariance.joint(0)
    assert joint is not None, "the delivered orbit carries its joint"
    _assert_matrix_close(
        np.asarray(joint.state_block(), dtype=float), want_cov, 1e-4, "orbit joint state block"
    )
