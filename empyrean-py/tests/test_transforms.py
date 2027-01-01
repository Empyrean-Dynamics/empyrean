"""Coordinate transformations against states and rotations stated in the test.

Each state is hardcoded: a two-body orbit at an epoch, Sun-centred, in the
ecliptic frame of J2000 (units au and au/day), made from the elements in its
name. The frame rotation is checked against the rotation the J2000 mean
obliquity defines, written out here; the origin translation by what a pure
translation must satisfy (it is the same vector for every body at one epoch,
and undoing it returns the state); the element conversions by the round trip.
"""

import math

import empyrean
import numpy as np
import pytest
from empyrean import (
    CartesianCoordinates,
    CometaryCoordinates,
    Frame,
    KeplerianCoordinates,
    Origin,
)
from empyrean.coordinates.epoch import Epochs

# The mean obliquity of the ecliptic at J2000, 84381.448 arcsec (IAU 1976).
OBLIQUITY = math.radians(84381.448 / 3600.0)

# (x, y, z, vx, vy, vz) in the ecliptic of J2000, Sun-centred, au and au/day.
STATES = {
    # a = 2.7679 au, e = 0.0758, i = 10.59 deg: a main-belt asteroid.
    "main_belt": (
        -1.9684606851029676,
        -1.786104343353446,
        0.306300427800626,
        0.0064249754241983,
        -0.0084203238562022,
        -0.0014500264139451,
    ),
    # a = 1.4583 au, e = 0.2229, i = 10.83 deg: a near-Earth asteroid.
    "near_earth": (
        -1.0461003948425,
        0.5002686373274212,
        -0.1113894364571532,
        -0.0086931481467713,
        -0.0148561735141832,
        -0.0029753792142988,
    ),
    # a = 17.8 au, e = 0.967, i = 162.3 deg: a Halley-like, near-parabolic orbit.
    "halley_like": (
        -4.670916833986862,
        1.2610208264130025,
        -1.4842492106661132,
        -0.0075694002751035,
        0.0058139566701224,
        -0.0030369543548688,
    ),
}
EPOCH_MJD_TDB = 60000.0

# Tolerances (au and au/day).
FRAME_TOL = 1e-14
TRANSLATION_TOL = 1e-13
ELEMENT_ROUNDTRIP_TOL = 1e-11


def cartesian(state, frame=Frame.ECLIPTICJ2000, origin=Origin.SUN):
    """A one-row table of the state."""
    x, y, z, vx, vy, vz = state
    return CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[EPOCH_MJD_TDB], scale="tdb"),
        x=[x],
        y=[y],
        z=[z],
        vx=[vx],
        vy=[vy],
        vz=[vz],
        frame=frame.value,
        origin=[str(origin)],
    )


def values(table):
    """The six state values of the first row."""
    return np.array(
        [
            table.x.to_numpy()[0],
            table.y.to_numpy()[0],
            table.z.to_numpy()[0],
            table.vx.to_numpy()[0],
            table.vy.to_numpy()[0],
            table.vz.to_numpy()[0],
        ]
    )


def rotate_x(v, angle):
    """A vector pair (position, velocity) turned about the x axis by `angle`."""
    c, s = math.cos(angle), math.sin(angle)
    out = np.array(v, dtype=float)
    for k in (0, 3):
        y, z = v[k + 1], v[k + 2]
        out[k + 1] = c * y + s * z
        out[k + 2] = -s * y + c * z
    return out


def transform(table, **kwargs):
    return empyrean.transform_coordinates(table, CartesianCoordinates, **kwargs).coordinates


# ── Frame rotation ──────────────────────────────────────────


@pytest.mark.parametrize("name", sorted(STATES))
def test_ecliptic_to_icrf_is_the_rotation_the_obliquity_defines(name):
    """Ecliptic to ICRF turns the state about x by minus the obliquity."""
    state = STATES[name]
    got = values(transform(cartesian(state), frame=Frame.ICRF))
    expected = rotate_x(state, -OBLIQUITY)
    assert np.max(np.abs(got - expected)) < FRAME_TOL, got - expected


@pytest.mark.parametrize("name", sorted(STATES))
def test_icrf_to_ecliptic_is_the_rotation_the_obliquity_defines(name):
    """ICRF to ecliptic turns the state about x by the obliquity."""
    state = STATES[name]
    got = values(transform(cartesian(state, frame=Frame.ICRF), frame=Frame.ECLIPTICJ2000))
    expected = rotate_x(state, OBLIQUITY)
    assert np.max(np.abs(got - expected)) < FRAME_TOL, got - expected


# ── Origin translation ──────────────────────────────────────


def test_origin_translation_is_one_vector_for_every_body_and_undoes_itself():
    """Sun to SSB adds the Sun's own barycentric state, the same for every body.

    The offset is a few solar radii at most (the Sun moves about the
    barycentre within 0.01 au), and translating back returns the state.
    """
    offsets = []
    for name in sorted(STATES):
        state = np.array(STATES[name])
        to_ssb = transform(cartesian(state, frame=Frame.ICRF), origin=Origin.SSB)
        offset = values(to_ssb) - state
        offsets.append(offset)
        back = transform(to_ssb, origin=Origin.SUN)
        assert np.max(np.abs(values(back) - state)) < TRANSLATION_TOL, name
    for offset in offsets[1:]:
        assert np.max(np.abs(offset - offsets[0])) < TRANSLATION_TOL
    position, velocity = offsets[0][:3], offsets[0][3:]
    assert 1e-4 < np.linalg.norm(position) < 0.01  # au
    assert 1e-8 < np.linalg.norm(velocity) < 1e-4  # au/day


def test_frame_and_origin_together_are_the_two_steps_in_either_order():
    """Sun/ICRF to SSB/ecliptic is the translation then the rotation."""
    state = STATES["main_belt"]
    together = transform(
        cartesian(state, frame=Frame.ICRF), frame=Frame.ECLIPTICJ2000, origin=Origin.SSB
    )
    translated = transform(cartesian(state, frame=Frame.ICRF), origin=Origin.SSB)
    stepwise = transform(translated, frame=Frame.ECLIPTICJ2000)
    assert np.max(np.abs(values(together) - values(stepwise))) < TRANSLATION_TOL


# ── Element conversions ─────────────────────────────────────


@pytest.mark.parametrize("name", sorted(STATES))
def test_cartesian_to_cometary_roundtrip(name):
    """Cartesian to cometary to Cartesian preserves the state.

    A near-parabolic orbit (the Halley-like state, e = 0.967) loses the most
    digits in the universal-variable solver; 1e-11 au is about 1.5 mm.
    """
    coords = cartesian(STATES[name])
    cometary = empyrean.transform_coordinates(coords, CometaryCoordinates).coordinates
    back = transform(cometary)
    assert np.max(np.abs(values(back) - np.array(STATES[name]))) < ELEMENT_ROUNDTRIP_TOL


@pytest.mark.parametrize("name", sorted(STATES))
def test_cartesian_to_keplerian_roundtrip(name):
    """Cartesian to Keplerian to Cartesian preserves the state (1e-11 au)."""
    coords = cartesian(STATES[name])
    keplerian = empyrean.transform_coordinates(coords, KeplerianCoordinates).coordinates
    back = transform(keplerian)
    assert np.max(np.abs(values(back) - np.array(STATES[name]))) < ELEMENT_ROUNDTRIP_TOL
