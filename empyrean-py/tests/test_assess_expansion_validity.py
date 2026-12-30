"""The ``assess_expansion_validity`` switch on every configuration.

A row's expansion index says whether the first-order covariance still
describes the distribution. A method that propagates no curvature cannot form
it from its own flight, so forming it costs one extra second-order propagation
of each orbit. The switch is off by default: a default call does not pay for
that run, and such a row's index reads ``no_curvature_propagated``. Switched
on, the same call forms the index. The switch never changes a delivered value.
"""

from __future__ import annotations

import dataclasses

import empyrean
import numpy as np
import pytest
from empyrean import (
    EphemerisConfig,
    Epochs,
    ODConfig,
    PlanningConfig,
    PropagationConfig,
    UncertaintyMethod,
)
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.orbits.orbits import CartesianOrbits

_STATE = [
    -0.07852649149069046,
    -0.8197480519020646,
    0.04189395153233909,
    0.01987510249688846,
    0.001322088445361402,
    0.0003994960444223522,
]


def _orbit() -> CartesianOrbits:
    cov = np.zeros((1, 6, 6))
    for k, d in enumerate([1e-10] * 3 + [1e-16] * 3):
        cov[0, k, k] = d
    return CartesianOrbits.from_kwargs(
        orbit_id=["idx"],
        object_id=["99942"],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=np.array([61000.0]), scale="tdb"),
            x=[_STATE[0]],
            y=[_STATE[1]],
            z=[_STATE[2]],
            vx=[_STATE[3]],
            vy=[_STATE[4]],
            vz=[_STATE[5]],
            frame="ecliptic_j2000",
            origin=["Sun"],
            covariance=CartesianCovariance.from_matrix(cov),
        ),
    )


def _propagate(**kwargs):
    empyrean.initialize()
    return empyrean.propagate(
        _orbit(),
        Epochs.from_mjd(np.array([62100.0]), scale="tdb"),
        **kwargs,
    )


@pytest.mark.parametrize("config_class", [PropagationConfig, ODConfig, PlanningConfig])
def test_the_switch_is_off_by_default_and_keyword_only(config_class) -> None:
    assert config_class().assess_expansion_validity is False
    assert config_class(assess_expansion_validity=True).assess_expansion_validity is True
    field = {f.name: f for f in dataclasses.fields(config_class)}["assess_expansion_validity"]
    assert field.kw_only is True
    with pytest.raises(TypeError):
        # Positional use is refused: the switch is keyword-only.
        config_class(*([None] * 40), True)


@pytest.mark.parametrize("config_class", [PropagationConfig, ODConfig, PlanningConfig])
def test_the_switch_reaches_the_wire(config_class) -> None:
    assert config_class()._to_wire_dict()["assess_expansion_validity"] is False
    on = config_class(assess_expansion_validity=True)._to_wire_dict()
    assert on["assess_expansion_validity"] is True


def test_the_ephemeris_switch_is_the_propagation_switch() -> None:
    assert EphemerisConfig().propagation.assess_expansion_validity is False
    cfg = EphemerisConfig(propagation=PropagationConfig(assess_expansion_validity=True))
    assert cfg.propagation.assess_expansion_validity is True


@pytest.mark.parametrize(
    "method",
    [UncertaintyMethod.FIRST_ORDER, UncertaintyMethod.SIGMA_POINT, UncertaintyMethod.MONTE_CARLO],
)
def test_a_default_call_does_not_form_the_index_and_the_switch_does(method) -> None:
    default = _propagate(uncertainty_method=method)
    asked = _propagate(
        config=PropagationConfig(uncertainty_method=method, assess_expansion_validity=True)
    )
    off = default.states.covariance.joint(0).expansion_index
    on = asked.states.covariance.joint(0).expansion_index
    assert off is not None and off.verdict == "no_curvature_propagated"
    assert on is not None and on.verdict == "formed"
    # The switch never changes a delivered value.
    assert np.array_equal(
        default.states.coordinates.covariance.to_matrix(),
        asked.states.coordinates.covariance.to_matrix(),
        equal_nan=True,
    )


def test_second_order_and_auto_form_the_index_without_the_switch() -> None:
    for method in (UncertaintyMethod.SECOND_ORDER, UncertaintyMethod.AUTO):
        index = _propagate(uncertainty_method=method).states.covariance.joint(0).expansion_index
        assert index is not None and index.verdict == "formed", method
