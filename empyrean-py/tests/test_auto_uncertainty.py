"""AUTO reachable from empyrean-py, and parameter-free.

:class:`Auto` is the data-driven method: it picks the covariance
transport from the orbit and the encounter, so it carries no tunable
thresholds. It is a frozen dataclass with no fields, maps to tag 4, and
lowers to the same flat slots as the ``"auto"`` shorthand.
"""

from __future__ import annotations

import dataclasses

import empyrean
import numpy as np
import pytest
from empyrean import Auto, Epochs
from empyrean.coordinates.enums import Origin
from empyrean.propagation.config import (
    _DATACLASS_TO_INT,
    _UNCERTAINTY_PARAM_DEFAULTS,
    PropagationConfig,
    UncertaintyMethod,
    _uncertainty_method_params,
)
from empyrean.propagation.events import EventConfig

# ── Pure-Python surface ──────────────────────────────────────────────


def test_auto_is_a_frozen_dataclass_with_no_fields() -> None:
    """``Auto`` has no tunable thresholds, and none can be invented."""
    assert dataclasses.fields(Auto) == ()
    a = Auto()
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.threshold_first = 0.5  # type: ignore[misc,attr-defined]
    for kw in (
        "threshold_first",
        "threshold_mixture",
        "threshold_ip_skip",
        "gmm_max_depth",
        "gmm_components_per_split",
    ):
        with pytest.raises(TypeError):
            Auto(**{kw: 1})  # type: ignore[arg-type]


def test_auto_maps_to_tag_four() -> None:
    """PROVING: the int mapping places Auto at the engine's AUTO tag (4)."""
    assert _DATACLASS_TO_INT[Auto] == 4


def test_default_auto_lowers_to_engine_defaults() -> None:
    """REGRESSION GUARD: ``Auto()`` is a no-op: same flat slots as ``"auto"``."""
    assert _uncertainty_method_params(Auto()) == _UNCERTAINTY_PARAM_DEFAULTS
    assert _uncertainty_method_params(UncertaintyMethod.AUTO) == _UNCERTAINTY_PARAM_DEFAULTS
    assert _uncertainty_method_params("auto") == _UNCERTAINTY_PARAM_DEFAULTS


def test_auto_serializes_to_the_auto_wire_string() -> None:
    """The wire dict names the method ``auto``."""
    cfg = PropagationConfig(uncertainty_method=Auto())
    assert cfg._to_wire_dict()["uncertainty_method"] == "auto"


# ── Behavioural: the thresholds reach the engine ─────────────────────


@pytest.fixture(scope="module")
def _apophis():
    """Apophis + the loose covariance that drives AUTO to escalate at the 2029
    flyby (the villeneuve reference fixture, reused from ``test_no_silent_drops``)."""
    empyrean.initialize()
    from test_no_silent_drops import _auto_escalation_orbit

    return _auto_escalation_orbit()


def test_auto_escalates_over_the_flyby(_apophis) -> None:
    """``Auto`` decides from the data: over the 2029 flyby it escalates
    Linear -> SecondOrder and emits covariance-regime-change rows, with no
    threshold from the caller."""
    t_ca = 62240.0  # ~2029-04-13 Earth flyby
    epochs = Epochs.from_mjd(
        np.array([t_ca - 30.0, t_ca - 5.0, t_ca, t_ca + 5.0, t_ca + 30.0]), scale="tdb"
    )
    events = EventConfig(body_filter=[Origin.EARTH])
    default = empyrean.propagate(_apophis, epochs, uncertainty_method=Auto(), events=events)
    assert len(default.events.covariance_regime_changes) > 0, (
        "Auto did not escalate: the fixture no longer drives regime changes"
    )
