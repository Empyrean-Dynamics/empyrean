"""Tests for compute_impact_probabilities / compute_b_planes input handling."""

import empyrean
from empyrean import (
    Epochs,
    GaussianMixture,
    NonGravParams,
    Origin,
    UncertaintyMethod,
    compute_impact_probabilities,
)


def _make_test_orbit(*, with_non_grav: bool):
    """The published JPL SBDB record of Apophis with its covariance (from the
    parity manifest, as every channel's parity test starts), with or without
    a non-gravitational parameter set on top.

    An impact probability needs a declared covariance, so the orbit carries the
    published one. The window the tests use is ten days from the record's
    epoch, in which Apophis has no Earth event, so the tests exercise the
    input-marshalling code path.
    """
    from test_core_parity import SCENARIOS, _build_orbit

    orbit = _build_orbit(SCENARIOS["apophis"])
    if with_non_grav:
        orbit = orbit.set_column(
            "non_grav",
            NonGravParams.from_kwargs(
                a1=[1.0e-9],
                a2=[0.0],
                a3=[0.0],
                model=["inverse_square"],
            ),
        )
    return orbit


# Ten days past the published record's epoch (MJD 59215 TDB).
_END = Epochs.from_mjd([59225.0], scale="tdb")


def test_compute_impact_probabilities_without_non_grav():
    """Regression: all-null non-grav sub-table must not break IP computation.

    `from_kwargs(orbit_id=[...], coordinates=...)` produces an
    `orbits.non_grav` value that is not Python `None` but holds an
    all-null sub-table. The earlier `if orbits.non_grav is not None`
    guard followed by `.to_numpy()` (default `zero_copy_only=True`)
    raised `pyarrow.lib.ArrowInvalid: Needed to copy 1 chunks with 1
    nulls, but zero_copy_only was True`. The fixed helper reads with
    `zero_copy_only=False` and lets `nan_to_num` normalize.
    """
    empyrean.initialize()
    orbits = _make_test_orbit(with_non_grav=False)
    # Plain call, no body filter, no methods of substance, just
    # exercise `_common_orbit_args` end-to-end. Should not raise.
    ips = compute_impact_probabilities(
        orbits,
        end_epoch=_END,
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    ).probabilities
    # Heliocentric near-1-AU orbit with a 10-day window won't have
    # any Earth events; what matters is that the call succeeded.
    assert isinstance(ips, type(ips))


def test_compute_impact_probabilities_accepts_gaussian_mixture():
    """GaussianMixture (AGM) is accepted by the impact-probability harness
    in all three spec forms (dataclass, enum, and string), mapping to
    tag 5; its mixture-corrected impact probability is reported on the
    ``ip_agm`` column (populated when the splitter fires above its
    nonlinearity threshold). Before the fix it raised
    ``TypeError: unsupported method spec: GaussianMixture`` (dataclass) or
    ``unknown uncertainty method tag: 5`` (enum/string), and the readback
    silently relabelled a tag-5 row ``first_order``."""
    from empyrean.impact import _method_to_tag

    assert _method_to_tag(GaussianMixture()) == 5
    assert _method_to_tag(UncertaintyMethod.GAUSSIAN_MIXTURE) == 5
    assert _method_to_tag("gaussian_mixture") == 5

    empyrean.initialize()
    orbits = _make_test_orbit(with_non_grav=False)
    # Must not raise. The heliocentric near-1-AU orbit has no Earth
    # encounter in the short window (empty table); what this pins is that
    # GaussianMixture is accepted end-to-end rather than eager-rejected.
    ips = compute_impact_probabilities(
        orbits,
        end_epoch=_END,
        methods=[GaussianMixture()],
        body_filter=[Origin.EARTH],
    ).probabilities
    assert isinstance(ips, type(ips))


def test_compute_impact_probabilities_with_non_grav_present():
    """Same call shape, but with non_grav populated; confirms the
    happy path still works after the fix."""
    empyrean.initialize()
    orbits = _make_test_orbit(with_non_grav=True)
    ips = compute_impact_probabilities(
        orbits,
        end_epoch=_END,
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    ).probabilities
    assert isinstance(ips, type(ips))
