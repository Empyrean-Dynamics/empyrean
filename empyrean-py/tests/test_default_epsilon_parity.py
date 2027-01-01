"""The GR15 default tolerance is the same value in every layer.

The distribution default for the GR15 integrator is a relative b6 of 1e-7;
the engine's own default is 1e-9. Four configurations carry a tolerance
(propagation, orbit determination, planning, and the C ABI that resolves a
zero), and each must resolve to the same value, while DOP853 keeps its own
default and never receives the GR15 one.
"""

from __future__ import annotations

import empyrean
from empyrean import (
    AdvancedIntegratorConfig,
    IntegratorChoice,
    ODConfig,
    PlanningConfig,
    PropagationConfig,
)
from empyrean._empyrean_rs import _default_epsilons

GR15 = 1e-7
DOP853 = 1e-9


def test_python_defaults_equal_the_rust_wrapper_defaults() -> None:
    gr15, dop853, od, planning = _default_epsilons()
    assert gr15 == GR15
    assert dop853 == DOP853
    assert od == GR15
    assert planning == GR15
    # Python: the orbit-determination and planning configs carry the value;
    # the propagation config carries None, which the engine resolves per
    # integrator (checked below through the wire dict).
    assert ODConfig().epsilon == od
    assert PlanningConfig().epsilon == planning
    assert PropagationConfig().advanced.epsilon is None


def test_the_gr15_default_never_reaches_dop853() -> None:
    gr15_cfg = PropagationConfig()
    dop_cfg = PropagationConfig(
        advanced=AdvancedIntegratorConfig(integrator=IntegratorChoice.DOP853)
    )
    # Neither carries an explicit tolerance: each integrator resolves its own.
    assert "epsilon" not in gr15_cfg._to_wire_dict()["advanced"]
    assert "epsilon" not in dop_cfg._to_wire_dict()["advanced"]
    assert dop_cfg.epsilon is None
    assert empyrean.PropagationConfig().advanced.integrator == IntegratorChoice.GR15


def test_an_explicit_tolerance_is_carried_verbatim() -> None:
    cfg = PropagationConfig(advanced=AdvancedIntegratorConfig(epsilon=1e-11))
    assert cfg._to_wire_dict()["advanced"]["epsilon"] == 1e-11
