"""The mixture component status a component that strikes the body carries."""

from empyrean import ComponentStatus


def test_periapsis_below_surface_is_a_named_component_status() -> None:
    # The extension's wire string for the status decodes by name.
    assert ComponentStatus("PeriapsisBelowSurface") is ComponentStatus.PERIAPSIS_BELOW_SURFACE
    assert {s.value for s in ComponentStatus} == {
        "Resolved",
        "CurvedDiscRefused",
        "Unresolved",
        "Failed",
        "PeriapsisBelowSurface",
        "SkyLinearizationRefused",
    }
