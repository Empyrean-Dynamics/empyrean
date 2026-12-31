"""An orbit that declares no covariance has no impact probability, and what
``Auto`` decided reaches a caller of the impact and B-plane calls.

``compute_impact_probabilities`` refuses a batch holding an orbit that declares
no covariance, naming it, instead of returning the other orbits' rows beside an
absence that would read as "no impact risk" for it; ``compute_b_planes`` still
answers for it with its nominal plane. Under ``Auto`` both calls deliver each
orbit's decision and the basis of its row, the tables ``propagate`` delivers
for the same run, with the method on each row; under an explicit method the
tables are empty.

The grazer is an Earth flyby at 30 km/s with a 6803.5 km impact parameter,
seeded one day before closest approach with a 100 km isotropic position sigma
and 5 m/s along the velocity: about 31% of its first-order uncertainty lies
below the loss surface (the Earth plus its modelled atmosphere).
"""

from __future__ import annotations

import empyrean
import numpy as np
import pytest
import quivr as qv
from empyrean import (
    CartesianCoordinates,
    CartesianCovariance,
    CartesianOrbits,
    Epochs,
    EventConfig,
    MonteCarlo,
    Origin,
    UncertaintyMethod,
    compute_b_planes,
    compute_impact_probabilities,
)

KM_PER_AU = 149_597_870.7
S_PER_DAY = 86_400.0
T_CA = 60010.0
OBLIQUITY = np.radians(84381.448 / 3600.0)


def _ecl(v: list[float]) -> list[float]:
    s, c = np.sin(OBLIQUITY), np.cos(OBLIQUITY)
    return [v[0], c * v[1] + s * v[2], -s * v[1] + c * v[2]]


def _grazer(orbit_id: str, covered: bool) -> CartesianOrbits:
    v = 30.0 * S_PER_DAY / KM_PER_AU
    r = _ecl([-v, 6803.5 / KM_PER_AU, 0.0])
    w = _ecl([v, 0.0, 0.0])
    kwargs = {}
    if covered:
        cov = np.zeros((6, 6))
        s_pos = 100.0 / KM_PER_AU
        s_vel = 5.0e-3 * S_PER_DAY / KM_PER_AU
        u = np.array(w) / v
        for i in range(3):
            cov[i, i] = s_pos**2
            cov[i + 3, i + 3] = 1e-20
        cov[3:, 3:] += s_vel**2 * np.outer(u, u)
        kwargs["covariance"] = CartesianCovariance.from_matrix(cov[None, :, :])
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=[orbit_id],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=[T_CA - 1.0], scale="tdb"),
            x=[r[0]],
            y=[r[1]],
            z=[r[2]],
            vx=[w[0]],
            vy=[w[1]],
            vz=[w[2]],
            frame="ecliptic_j2000",
            origin=[str(Origin.EARTH)],
            **kwargs,
        ),
    )


END = Epochs.from_mjd([T_CA + 1.0], scale="tdb")


@pytest.fixture(scope="module", autouse=True)
def _engine() -> None:
    empyrean.initialize()


def test_a_bare_orbit_refuses_the_impact_call_by_name_and_the_b_plane_call_answers() -> None:
    orbits = qv.concatenate([_grazer("covered", True), _grazer("bare", False)])
    with pytest.raises(RuntimeError) as info:
        compute_impact_probabilities(orbits, end_epoch=END, methods=[UncertaintyMethod.FIRST_ORDER])
    text = str(info.value)
    assert type(info.value) is RuntimeError
    assert '"bare"' in text, text
    assert "covered" not in text, text
    assert "orbit_1" not in text, f"no positional id: {text}"
    assert info.value.orbit_index == 1
    assert info.value.orbit_id == "bare"

    planes = compute_b_planes(
        orbits,
        end_epoch=END,
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    ).b_planes
    bare = planes.select("orbit_id", "bare")
    assert len(bare) == 1
    assert set(bare.uncertainty_status.to_pylist()) == {"no_covariance_declared"}


def _propagated(method: UncertaintyMethod):
    config = empyrean.PropagationConfig(
        uncertainty_method=method, events=EventConfig(body_filter=[Origin.EARTH])
    )
    # The impact and B-plane calls fly the engine's own tolerance (1e-9);
    # propagate's default is 1e-7, so the two runs are matched here.
    config.epsilon = 1e-9
    return empyrean.propagate(_grazer("grazer", True), END, config)


def _same(a, b, drop: tuple[str, ...]) -> None:
    """Two tables agree on every column of ``a`` that is not in ``drop``."""
    assert len(a) == len(b)
    for name in a.schema.names:
        if name in drop:
            continue
        assert a.column(name).to_pylist() == b.column(name).to_pylist(), name


@pytest.mark.parametrize("entry", [compute_impact_probabilities, compute_b_planes])
def test_auto_delivers_what_propagate_delivers_and_an_explicit_method_nothing(entry) -> None:
    orbit = _grazer("grazer", True)
    for method in (UncertaintyMethod.FIRST_ORDER, UncertaintyMethod.AUTO):
        got = entry(orbit, end_epoch=END, methods=[method], body_filter=[Origin.EARTH])
        want = _propagated(method)
        if method == UncertaintyMethod.FIRST_ORDER:
            assert len(want.auto_decisions) == 0
            for t in (got.auto_decisions, got.auto_windows, got.auto_row_bases):
                assert len(t) == 0, "no decision under an explicit method"
            continue
        assert len(want.auto_decisions) == 1
        assert type(got.auto_decisions) is type(want.auto_decisions)
        assert type(got.auto_windows) is type(want.auto_windows)
        assert type(got.auto_row_bases) is type(want.auto_row_bases)
        # Field for field, the method on each row in place of a null.
        assert set(got.auto_decisions.method.to_pylist()) == {"auto"}
        assert set(got.auto_row_bases.method.to_pylist()) == {"auto"}
        assert got.auto_decisions.orbit_id.to_pylist() == ["grazer"]
        assert got.auto_decisions.orbit_index.to_pylist() == [0]
        _same(got.auto_decisions, want.auto_decisions, ("method",))
        _same(got.auto_windows, want.auto_windows, ("method",))
        # The row is the orbit's one row: no states table to index.
        assert got.auto_row_bases.row_index.null_count == 1
        _same(got.auto_row_bases, want.auto_row_bases, ("method", "row_index"))
        bases = got.auto_row_bases
        assert bases.climb.to_pylist() == ["rows_past_possible_destruction"]
        assert bases.climb_body.to_pylist() == [str(Origin.EARTH)]
        p = bases.climb_destruction_probability.to_pylist()[0]
        assert 0.28 < p < 0.34, p


def test_a_mixed_call_names_the_method_and_orders_rows_by_input_orbit() -> None:
    orbits = qv.concatenate([_grazer("a", True), _grazer("b", True)])
    result = compute_impact_probabilities(
        orbits,
        end_epoch=END,
        methods=[
            UncertaintyMethod.FIRST_ORDER,
            UncertaintyMethod.AUTO,
            UncertaintyMethod.SECOND_ORDER,
        ],
        body_filter=[Origin.EARTH],
    )
    d = result.auto_decisions
    assert d.method.to_pylist() == ["auto", "auto"]
    assert d.orbit_index.to_pylist() == [0, 1]
    assert d.orbit_id.to_pylist() == ["a", "b"]
    r = result.auto_row_bases
    assert r.method.to_pylist() == ["auto", "auto"]
    assert r.orbit_index.to_pylist() == [0, 1]
    assert r.orbit_id.to_pylist() == ["a", "b"]


def _impactor(orbit_id: str, flat: bool) -> CartesianOrbits:
    """The grazer's flyby with a 3000 km impact parameter, so it strikes the
    Earth, with a covariance that declares the z position exactly known when
    ``flat`` (a state coordinate Monte Carlo cannot draw from)."""
    v = 30.0 * S_PER_DAY / KM_PER_AU
    r = _ecl([-v, 3000.0 / KM_PER_AU, 0.0])
    w = _ecl([v, 0.0, 0.0])
    sigma = 1.0 / KM_PER_AU
    cov = np.zeros((6, 6))
    for i in range(3):
        cov[i, i] = 0.0 if (flat and i == 2) else sigma**2
        cov[i + 3, i + 3] = 1e-20
    return CartesianOrbits.from_kwargs(
        orbit_id=[orbit_id],
        object_id=[orbit_id],
        coordinates=CartesianCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=[T_CA - 1.0], scale="tdb"),
            x=[r[0]],
            y=[r[1]],
            z=[r[2]],
            vx=[w[0]],
            vy=[w[1]],
            vz=[w[2]],
            covariance=CartesianCovariance.from_matrix(cov[None, :, :]),
            frame="ecliptic_j2000",
            origin=[str(Origin.EARTH)],
        ),
    )


@pytest.mark.parametrize("entry", [compute_impact_probabilities, compute_b_planes])
def test_a_zero_variance_impactor_is_refused_under_monte_carlo_and_answers_first_order(
    entry,
) -> None:
    orbit = _impactor("flat impactor", True)
    with pytest.raises(RuntimeError) as info:
        entry(
            orbit,
            end_epoch=END,
            methods=[MonteCarlo(n_samples=64, seed=7)],
            body_filter=[Origin.EARTH],
        )
    text = str(info.value)
    assert type(info.value) is RuntimeError
    assert '"flat impactor"' in text, text
    assert "orbit_0" not in text, f"no positional id: {text}"
    assert "(code -1)" in text, text
    assert info.value.orbit_index == 0
    assert info.value.orbit_id == "flat impactor"

    answer = entry(
        orbit,
        end_epoch=END,
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    )
    rows = answer.probabilities if entry is compute_impact_probabilities else answer.b_planes
    assert len(rows) == 1
