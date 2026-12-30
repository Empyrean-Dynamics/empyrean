"""Forcing-function: every output column must be populated, or be on a
tracking allow-list.

The empyrean stack has a recurring failure mode where empyrean_core
computes a field, but the C ABI (`EmpyreanOrbit`, `EmpyreanEvent`,
`EmpyreanBPlane`, `EmpyreanEphemerisEntry`, …) doesn't carry it, and
the empyrean-py schema declares the column anyway. The result is
columns that are silently always-NaN / always-empty across every row,
discovered one by one when users hit them.

This test exercises every major output channel (propagation states,
events, ephemeris, impact probabilities, B-planes) with a realistic
input that exercises the full feature surface (covariance, photometry,
non-grav, multi-year window with Earth close approaches) and asserts
that **every nullable column has at least one non-null value**.

When a column legitimately can be all-null in the test inputs (no
covariance for an OD-only field, no observer for a heliocentric-only
field, etc.) it goes in :data:`ALLOWED_ALL_NULL` with a reason. Each
"known drop" entry should be removed when the drop is fixed, and
the test enforces this in reverse: if an
allow-listed column has *any* non-null values, the test fails to
force the entry out.

Adding a new column without wiring it through the C ABI will fail this
test loudly. That's the point.
"""

from __future__ import annotations

import os

import empyrean
import numpy as np
import pyarrow as pa
import pytest
import quivr as qv
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    CometaryCoordinates,
    EphemerisConfig,
    Epochs,
    KeplerianCoordinates,
    NonGravParams,
    Origin,
    PhotometricParams,
    PlannedObservation,
    SRPParams,
    UncertaintyMethod,
    compute_b_planes,
    compute_impact_probabilities,
    evaluate_plan,
    generate_ephemeris,
    transform_coordinates,
)
from empyrean.coordinates.covariance import CartesianCovariance
from empyrean.coordinates.enums import Frame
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
from empyrean.propagation.config import (
    AdvancedIntegratorConfig,
    ForceModelTier,
    OriginSwitchingConfig,
    PropagationConfig,
)
from empyrean.propagation.events import EventConfig


def _prior_joint(state6: np.ndarray, param_vars: list[float], present_bits: int) -> PackedJoint:
    """A block-diagonal joint: the 6x6 state block plus one diagonal prior
    variance per parameter axis (zero cross terms).

    ``present_bits`` masks the P parameter axes beyond the six state axes
    (bit 0=A1, 1=A2, 2=A3, 3=DT, 4=AMRAT). The whole feature-set covariance
    (state 6x6 plus the Marsden / AMRAT priors) rides this one joint now.
    """
    width = 6 + len(param_vars)
    full = np.zeros((width, width), dtype=np.float64)
    full[:6, :6] = np.asarray(state6, dtype=np.float64)
    for k, v in enumerate(param_vars):
        full[6 + k, 6 + k] = v
    tri = [full[i, j] for i in range(width) for j in range(i + 1)]
    return PackedJoint(
        layout_present=present_bits,
        layout_considered=0,
        layout_marginalized=0,
        width=width,
        tri=np.asarray(tri, dtype=np.float64),
        kind=CovarianceKind.LINEAR,
        quality=JointQuality.POSITIVE_DEFINITE,
        cov_rank=0,
        cov_null_axes=0,
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.DERIVED,
        asserted_source=None,
    )


# ── Allow-list ───────────────────────────────────────────────────────
#
# Keys are "<TableClassName>.<flat_column_path>"; the dotted path matches
# what `pyarrow.Table.flatten()` produces for a quivr table. Each entry
# pairs the column with a reason.
#
# Categories:
#   - "by-design": column legitimately can be null in this test setup
#     because the feature isn't requested or doesn't apply (e.g. impact
#     fields on non-impact close approaches).
#   - "known drop": column is silently dropped; fixing the drop should
#     re-populate it. When fixed, REMOVE the entry; the test will
#     enforce this by failing if the column starts having values.

_EPISODE_WITHHELD = (
    "withheld: no sampling method, so no episode estimator (the capture test asserts the status)"
)

ALLOWED_ALL_NULL: dict[str, str] = {
    # -- PlanCandidates: a destruction probability is stated only for a candidate past an
    # encounter that may destroy the object; this walk's plan has none, and
    # tests/test_plan_survival.py asserts the columns on plans that do.
    "PlanCandidates.destruction_probability": "no possible destruction in this plan",
    "PlanCandidates.destruction_probability_upper": "no possible destruction in this plan",
    "PlanCandidates.destruction_probability_rung": "no possible destruction in this plan",
    "PlanCandidates.destruction_probability_conditioned": "no possible destruction in this plan",
    # -- PlanCandidates: the sky mean shift and the curvature index are measured under
    # the second-order and sampled methods only; this walk's plan is first order, and
    # test_second_order_plan_measures_the_candidate_pairs asserts them on one that is not.
    "PlanCandidates.sky_mean_shift_arcsec": "first order measures no mean shift",
    "PlanCandidates.curvature_index": "first order measures no curvature index",
    # -- PlanCandidates: the program a candidate states. The walk's candidates state none.
    "PlanCandidates.weighting_program": "no planned row in this walk states a program",
    # -- BPlanes: the refusal columns are null on a row whose uncertainty is
    # delivered; this walk's orbit declares a covariance. A row without one
    # carries them (tests/test_encounters.py).
    "BPlanes.plane_refusal": "delivered rows carry no refusal",
    "BPlanes.plane_disc_refusal": "delivered rows carry no refusal",
    "BPlanes.plane_refusal_message": "delivered rows carry no refusal",
    # -- CaptureEpisodes: the probability and its draw tally exist only under a
    # sampling method; this propagation has none, and the capture test
    # asserts every episode's status is withheld, so these are null by design.
    "CaptureEpisodes.probability": _EPISODE_WITHHELD,
    "CaptureEpisodes.interval_lo": _EPISODE_WITHHELD,
    "CaptureEpisodes.interval_hi": _EPISODE_WITHHELD,
    "CaptureEpisodes.contact_surface": _EPISODE_WITHHELD,
    "CaptureEpisodes.sample_method": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_impactors": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_atmospheric_entries": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_periapsis_misses": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_wide_misses": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_absorbed": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_unresolved": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_failed": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_bound_to_body": _EPISODE_WITHHELD,
    "CaptureEpisodes.tally_near_parabolic": _EPISODE_WITHHELD,
    "CaptureEpisodes.drawn": _EPISODE_WITHHELD,
    # ── PropagatedStates: values the source orbit leaves empty ──
    # `result.states` carries the forces and photometry of the orbit each row
    # came from. The entries below are the columns this test's orbit does not
    # set (no law constants, no delay, no extra phase-function slopes).
    "PropagatedStates.non_grav": "schema-artifact (input fields on output table)",
    "PropagatedStates.non_grav.alpha": "schema-artifact (input fields on output table)",
    "PropagatedStates.non_grav.r0": "schema-artifact (input fields on output table)",
    "PropagatedStates.non_grav.m": "schema-artifact (input fields on output table)",
    "PropagatedStates.non_grav.n": "schema-artifact (input fields on output table)",
    "PropagatedStates.non_grav.k": "schema-artifact (input fields on output table)",
    "PropagatedStates.non_grav.dt": "schema-artifact (input fields on output table)",
    # SRP is a first-class, additive input force slot (orbits.srp); like the
    # non_grav sub-table above it rides on the CartesianOrbits schema and is
    # not repopulated on a propagation OUTPUT.
    "PropagatedStates.srp": "schema-artifact (input fields on output table)",
    # ── The one packed joint: the covariance authority on the output states.
    # It IS populated (a joint-bearing orbit propagates to a joint-bearing
    # output), so none of its carrier columns are allow-listed, EXCEPT the
    # two sub-fields that are meaningful only for a tag this positive-definite,
    # engine-DERIVED joint never carries: ``cov_min_eig_corr`` (the
    # most-negative correlation-scaled eigenvalue, meaningful only for an
    # indefinite / repaired joint; NaN on a PD one) and ``asserted_source``
    # (which external source asserted the joint; None on a derived one). ──
    "PropagatedStates.covariance.cov_min_eig_corr": "by-design (NaN for a positive-definite joint)",
    "PropagatedStates.covariance.asserted_source": "by-design (None for a derived joint)",
    # A first-order propagation formed no expansion index: its verdict is the
    # named reason (``expansion_verdict``, which is not null), and the kind and
    # the values are null by design, never NaN.
    "PropagatedStates.covariance.expansion_kind": "by-design (null when the verdict is a reason)",
    "PropagatedStates.covariance.expansion_first": "by-design (null when the verdict is a reason)",
    "PropagatedStates.covariance.expansion_second": "by-design (null when the verdict is a reason)",
    # The ephemeris row's sky packed joint carries the same two tag-only
    # sub-fields, null for the same reason on a positive-definite, derived
    # sky joint.
    "Ephemeris.joint.cov_min_eig_corr": "by-design (NaN for a positive-definite joint)",
    "Ephemeris.joint.asserted_source": "by-design (None for a derived joint)",
    "PropagatedStates.photometric": "schema-artifact (input fields on output table)",
    "PropagatedStates.photometric.g1": "schema-artifact (input fields on output table)",
    "PropagatedStates.photometric.g2": "schema-artifact (input fields on output table)",
    "PropagatedStates.photometric.g12": "schema-artifact (input fields on output table)",
    # ── Ephemeris aberrated state + both covariances: populated as of
    # v0.9.0: the C ABI carries the sky-plane covariance,
    # the aberrated Cartesian state, and the aberrated covariance, so none
    # of them are allow-listed: this test re-fails if any regress to
    # all-null. Same for the six local-horizon / sky-motion angles
    # (zenith_angle, azimuth, hour_angle, lunar_elongation,
    # position_angle, sky_rate). ──
    # ── BPlanes: every column is now populated upstream (the test caught the
    # stale `ip_linear` entry), so none is allow-listed. ──
    # ── ObservationSensitivities: now wired through the C ABI:
    # orbit_id key + Jacobian populated (deliberately NOT listed).
    # `object_id` was on this list on the grounds that villeneuve's
    # sensitivity chain is keyed by (orbit_id, obs_code) and carries no
    # object_id; the real cause was the binding not applying to the
    # sensitivity rows the fabricated-index recovery it already applied
    # to the ephemeris rows beside them. Both ids are now recovered from
    # the caller's input, so the entry is gone and this test guards it.
    # The Hessian stays: it is genuinely Jet2-only and null for the
    # first-order fixture. ──
    "ObservationSensitivities.hessian": "by-design (Jet2 method only)",
    # ── Pre-retention Gaussian-mixture tallies: populated only on a mixture
    # covariance, and no fixture splits into a mixture at the current engine
    # pin, so these ride every covariance-bearing row as absent (null) here.
    # They are a real, populated surface when a close approach splits, NOT a
    # silent drop, proven structurally by the C/wrapper unit tests. ──
    "StateSensitivities.mix_n_components_total": "by-design (no mixture at this engine pin)",
    "StateSensitivities.mix_weight_delivered": "by-design (no mixture at this engine pin)",
    "StateSensitivities.mix_n_failed": "by-design (no mixture at this engine pin)",
    "StateSensitivities.mix_n_unresolved": "by-design (no mixture at this engine pin)",
    "StateSensitivities.mix_n_curvature_refused": "by-design (no mixture at this engine pin)",
    "StateSensitivities.mix_n_sky_linearization_refused": (
        "by-design (no mixture at this engine pin)"
    ),
    "Ephemeris.mix_n_components_total": "by-design (no mixture at this engine pin)",
    "Ephemeris.mix_weight_delivered": "by-design (no mixture at this engine pin)",
    "Ephemeris.mix_n_failed": "by-design (no mixture at this engine pin)",
    "Ephemeris.mix_n_unresolved": "by-design (no mixture at this engine pin)",
    "Ephemeris.mix_n_curvature_refused": "by-design (no mixture at this engine pin)",
    "Ephemeris.mix_n_sky_linearization_refused": "by-design (no mixture at this engine pin)",
    # ── Impact probabilities: by-design when method != MonteCarlo ──
    "ImpactProbabilities.mc_n_samples": "by-design (MC method only)",
    "ImpactProbabilities.mc_n_impacts": "by-design (MC method only)",
    "ImpactProbabilities.ip_mc": "by-design (MC method only)",
    "ImpactProbabilities.ip_second_order": "by-design (Jet2 method only)",
    "ImpactProbabilities.nonlinearity": "by-design (Jet2 method only)",
    "ImpactProbabilities.ip_agm": "by-design (AGM method only)",
    # Formed by the sigma-point rung only; test_sigma_point_probability asserts it there.
    "ImpactProbabilities.ip_sigma_point": "by-design (sigma-point method only)",
    "ImpactProbabilities.mc_interval_lo": "by-design (MC method only)",
    "ImpactProbabilities.mc_interval_hi": "by-design (MC method only)",
    "ImpactProbabilities.mean_distance_second_order_au": "by-design (Jet2 or MC method only)",
    "ImpactProbabilities.sigma_distance_second_order_au": "by-design (Jet2 method only)",
    "ImpactProbabilities.skewness": "by-design (Jet2 method only)",
    "ImpactProbabilities.distance_hessian": "by-design (Jet2 method only)",
    "ImpactProbabilities.agm_components": "by-design (AGM refinement only)",
    # ── Impact location: by-design null on a FLY-BY fixture ──
    # The impact point is not a method-derived quantity: it is the nominal
    # trajectory's surface crossing, copied from the matching `Impact`
    # event, and it is therefore identical on every uncertainty method.
    # It exists only when the nominal trajectory actually strikes the body
    # (miss_distance_km < effective_radius_km). Apophis passes 38,011 km
    # from Earth's center against a 6,378 km effective radius, a fly-by,
    # so it has no impact point and these are null on every row.
    # (Filling them from the fly-by's periapsis sub-point was the old
    # behaviour: it asserted a surface site for a 38,000 km miss.)
    # The C ABI carries all three fields and they ARE populated for a real
    # impactor: `test_impactor_impact_probabilities_carry_the_surface_point`
    # below is the wiring guard, so a drop still fails loudly.
    "ImpactProbabilities.impact_latitude_deg": "by-design (fly-by fixture: no surface strike)",
    "ImpactProbabilities.impact_longitude_deg": "by-design (fly-by fixture: no surface strike)",
    "ImpactProbabilities.impact_altitude_km": "by-design (fly-by fixture: no surface strike)",
    # (Periapses.relative_{x,y,z,vx,vy,vz} were once dropped here
    # but are now wired through the C ABI and populated and removed, so this
    # test re-fails if they ever regress to all-null.)
    # ── PossibleImpacts second-order / AGM / Monte-Carlo probabilities are
    # method-dependent: NaN/null for the first-order Apophis fixture (the
    # engine only computes them under Jet2 / AGM / MC). Now carried through
    # the C ABI; null here is by-design, not a drop. The
    # 0.0-sentinel fields (effective_radius/sigma/ip_linear) the parity test
    # caught are wired too and deliberately NOT listed. ──
    "PossibleImpacts.ip_second_order": "by-design (Jet2 method only)",
    "PossibleImpacts.nonlinearity": "by-design (Jet2 method only)",
    "PossibleImpacts.ip_agm": "by-design (AGM method only)",
    "PossibleImpacts.ip_mc": "by-design (MonteCarlo method only)",
    # ── PlanMetrics: the withheld sampled-transport kind is null whenever
    # log_det is delivered, which is always on this seam; it runs the
    # single-linearization (Linear) fold, so log_det_withheld is "none" and
    # no sampled method applies. The column carries a kind ONLY under a
    # SAMPLED_MOMENT withholding, which this planning entry point never
    # produces. (log_det_withheld itself is non-nullable and always "none"
    # here, so it is not, and must not be, listed.) ──
    "PlanMetrics.log_det_withheld_method": (
        "by-design (sampled transport only; this seam runs Linear)"
    ),
}


# ── Inputs ───────────────────────────────────────────────────────────


# Apophis state from SBDB at MJD 61000 TDB. Fires Earth close approaches
# on multi-year propagation (well-known 2029 flyby), with covariance and
# photometry attached so every output channel has the inputs it needs.
APOPHIS_STATE = {
    "epoch": 61000.0,
    "x": -7.85264914906904643e-02,
    "y": -8.19748051902064567e-01,
    "z": 4.18939515323390882e-02,
    "vx": 1.98751024968884596e-02,
    "vy": 1.32208844536140196e-03,
    "vz": 3.99496044422352188e-04,
}


def _full_feature_orbit() -> CartesianOrbits:
    """Apophis state with covariance, photometry, and non-grav attached.

    This is the input that every output channel should be able to fully
    populate; anything that's still null on a result row points at a
    real wiring gap.
    """
    s = APOPHIS_STATE
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[s["epoch"]], scale="tdb"),
        x=[s["x"]],
        y=[s["y"]],
        z=[s["z"]],
        vx=[s["vx"]],
        vy=[s["vy"]],
        vz=[s["vz"]],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    # The whole feature-set covariance rides one packed joint now: the state
    # 6x6 plus the fitted Marsden (A1, A2, A3) prior on the joint's Marsden
    # axes (bits 0/1/2). The A coefficients are zero here, so this covariance
    # is inert on the output (it only inflates the propagated covariance when
    # the non-grav force term is active); the load-bearing DIFFERENCE check
    # lives in test_ng_covariance_reaches_propagated_covariance with an active
    # fixture.
    state6 = np.diag([1e-16, 1e-16, 1e-16, 1e-20, 1e-20, 1e-20])
    joint = _prior_joint(state6, [1e-20, 1e-20, 1e-20], present_bits=0b111)
    non_grav = NonGravParams.from_kwargs(
        a1=[0.0],
        a2=[0.0],
        a3=[0.0],
        model=["inverse_square"],
    )
    # Photometric 3x3 over (H, G, unused), row-major flattened, so the
    # full-feature input exercises the phot_covariance marshal channel too
    # (the OD-output field the forward-model paths historically dropped).
    # Its load-bearing DIFFERENCE check lives in
    # test_phot_covariance_reaches_mag_sigma.
    photometric = PhotometricParams.from_kwargs(
        model=["hg"],
        h=[19.7],
        g=[0.15],
        covariance=[np.diag([0.09, 0.0025, 0.0]).reshape(9).tolist()],
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=["FORCING_TEST"],
        object_id=["forcing_test_obj"],
        coordinates=coords,
        non_grav=non_grav,
        photometric=photometric,
        covariance=PackedJoints.from_joints([joint]),
    )


def _wide_layout_orbit() -> CartesianOrbits:
    """:func:`_full_feature_orbit` plus an SRP slot with an AMRAT prior.

    The fourth solved axis, and what widens the joint past the
    state+Marsden ``9x9`` to a ``10x10``: the AMRAT prior rides the joint's
    AMRAT axis (bit 4) beside the state block and the Marsden A1/A2/A3 block.
    The SRP slot is additive with the Marsden block, so this exercises the
    widest joint layout the feature set reaches on a propagation output.

    Kept separate from :func:`_full_feature_orbit` rather than folded
    into it, because an AMRAT prior is not free elsewhere: the
    second-order propagation path refuses an SRP-AMRAT covariance
    outright, so the sensitivity walk needs an orbit without one.

    The area-to-mass ratio is Apophis-scale (a ~370 m rock at ~2.7e10 kg)
    with a ~10% prior sigma.
    """
    orbits = _full_feature_orbit()
    state6 = np.diag([1e-16, 1e-16, 1e-16, 1e-20, 1e-20, 1e-20])
    joint = _prior_joint(state6, [1e-20, 1e-20, 1e-20, 1.6e-13], present_bits=0b111 | (1 << 4))
    return orbits.set_column("srp", SRPParams.from_kwargs(amrat=[4.0e-6], cr=[1.0])).set_column(
        "covariance", PackedJoints.from_joints([joint])
    )


# 2008 TC3, the first asteroid ever detected before it hit Earth
# (2008-Oct-07). JPL SBDB cometary elements at MJD 54746.0 TDB, the
# covariance epoch (lifted from villeneuve/tests/test_jet2.rs so the
# fixture stays hermetic, no SBDB/Horizons fetch). Angles in degrees;
# tp is MJD TDB (JD 2454790.8988481034 − 2400000.5).
TC3_COMETARY = {
    "epoch": 54746.0,
    "q": 0.8999568608039946,
    "e": 0.3120674404369712,
    "i": 2.542215283712214,
    "raan": 194.1011435928938,
    "ap": 234.44892519,
    "tp": 2_454_790.898_848_103_4 - 2_400_000.5,
}


def _impactor_orbit() -> CartesianOrbits:
    """2008 TC3 as a Cartesian orbit on its final approach to Earth.

    The Apophis fixture fires close approaches + periapses but never an
    impact, atmospheric entry, or shadow entry; a grazing flyby reaches
    none of those. An impactor does: propagated across its last day it
    enters the atmosphere and Earth's shadow and strikes the ground (so it
    fires the ``*_entry`` families but never the ``*_exit`` ones; it
    doesn't come back out). That makes this the fixture that catches silent
    drops on ``impacts`` / ``atmospheric_entries`` / ``shadow_entries``.

    Built from cometary elements via :func:`transform_coordinates`, with a
    small diagonal covariance attached so covariance-bearing event fields
    are exercised too.
    """
    c = TC3_COMETARY
    com = CometaryCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[c["epoch"]], scale="tdb"),
        q=[c["q"]],
        e=[c["e"]],
        i=[c["i"]],
        raan=[c["raan"]],
        ap=[c["ap"]],
        perihelion_epochs=Epochs.from_kwargs(mjd=[c["tp"]], scale="tdb"),
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    cart = transform_coordinates(com, CartesianCoordinates).coordinates
    cov_matrix = np.diag([1e-12, 1e-12, 1e-12, 1e-16, 1e-16, 1e-16])[None, :, :]
    cart = cart.set_column("covariance", CartesianCovariance.from_matrix(cov_matrix))
    non_grav = NonGravParams.from_kwargs(
        a1=[0.0],
        a2=[0.0],
        a3=[0.0],
        model=["inverse_square"],
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=["IMPACTOR_TEST"],
        object_id=["2008 TC3"],
        coordinates=cart,
        non_grav=non_grav,
    )


# ── Helpers ──────────────────────────────────────────────────────────


def _walk_columns(table: qv.Table, prefix: str) -> list[tuple[str, int, int]]:
    """Flatten a quivr table to leaf columns and return
    ``(path, effective_null_count, total)`` for each. Path is dotted
    from the root, prefixed with the class name (e.g.
    ``"Ephemeris.coordinates.lon"``).

    "Effective null" counts pyarrow nulls AND float NaN sentinels; the
    Rust binding sometimes emits NaN where it should emit a null, so
    pure ``null_count`` would miss those. Recursively flattens struct
    columns to leaf level so nested quivr sub-tables are checked too.
    """
    import pandas as pd

    arrow_table = table.table
    # Recursively flatten until no struct columns remain.
    while any(pa.types.is_struct(f.type) for f in arrow_table.schema):
        arrow_table = arrow_table.flatten()

    rows: list[tuple[str, int, int]] = []
    for name in arrow_table.schema.names:
        col = arrow_table.column(name)
        path = f"{prefix}.{name}"
        total = len(col)
        # `to_pandas()` collapses both arrow nulls and float NaN into
        # `pd.NA` / `NaN`, both of which `pd.isna` flags. That's the
        # right "effectively missing" definition for this test.
        try:
            arr = col.to_pandas()
            null_count = int(pd.isna(arr).sum())
        except Exception:  # noqa: BLE001 (fall back to arrow null_count)
            null_count = col.null_count
        rows.append((path, null_count, total))
    return rows


def _check_no_silent_drops(table: qv.Table, class_name: str) -> tuple[list[str], list[str]]:
    """Return two lists for one output table:

    - ``unexpected_all_null``: column paths that are 100% null and NOT
      in :data:`ALLOWED_ALL_NULL`. These are the bugs.
    - ``unexpected_not_null``: column paths that ARE in the allow-list
      but have at least one non-null value. The allow-list should be
      pruned (the underlying issue was fixed).
    """
    unexpected_all_null: list[str] = []
    unexpected_not_null: list[str] = []
    for path, null_count, total in _walk_columns(table, class_name):
        if total == 0:
            continue
        all_null = null_count == total
        in_allow = path in ALLOWED_ALL_NULL
        if all_null and not in_allow:
            unexpected_all_null.append(path)
        elif not all_null and in_allow:
            unexpected_not_null.append(path)
    return unexpected_all_null, unexpected_not_null


def _format_failures(
    class_name: str,
    unexpected_all_null: list[str],
    unexpected_not_null: list[str],
) -> str:
    parts: list[str] = []
    if unexpected_all_null:
        parts.append(
            f"\n{class_name}: columns are 100% null but not on the allow-list "
            f"(probably silently dropped at the C ABI):"
        )
        for c in unexpected_all_null:
            parts.append(f"  - {c}")
        parts.append(
            "  Fix: wire the field through the C ABI, OR add to "
            "ALLOWED_ALL_NULL with a reason if legitimately N/A."
        )
    if unexpected_not_null:
        parts.append(
            f"\n{class_name}: columns are on the allow-list but DO have "
            f"non-null values; the underlying issue was fixed:"
        )
        for c in unexpected_not_null:
            reason = ALLOWED_ALL_NULL.get(c, "?")
            parts.append(f"  - {c}  (allow-list reason: {reason!r})")
        parts.append(
            "  Fix: remove these entries from ALLOWED_ALL_NULL; they're "
            "now populated, so the entry is stale."
        )
    return "\n".join(parts)


# ── Tests ────────────────────────────────────────────────────────────


def test_propagation_states_no_silent_drops() -> None:
    # The wide-layout fixture: the states table carries the propagated
    # joint, whose carrier columns exist only for a layout past the
    # state+Marsden 9x9.
    orbits = _wide_layout_orbit()
    target_epochs = Epochs.from_mjd(np.array([61000.0 + 60.0 * i for i in range(40)]), scale="tdb")
    result = empyrean.propagate(orbits, target_epochs)

    bad_null, bad_not_null = _check_no_silent_drops(result.states, "PropagatedStates")
    assert not (bad_null or bad_not_null), _format_failures(
        "PropagatedStates", bad_null, bad_not_null
    )


def test_encounter_points_no_silent_drops() -> None:
    """The dense points of an encounter carry every column the engine computes:
    the orbit's covariance (declared here), the body, the index, the distance."""
    from test_encounter_points import _flown

    points = _flown(True, "bodycentric").encounters
    if len(points) == 0:
        pytest.fail(
            "No encounter points in test propagation; channel not exercised.", pytrace=False
        )
    bad_null, bad_not_null = _check_no_silent_drops(points, "EncounterPoints")
    assert not (bad_null or bad_not_null), _format_failures(
        "EncounterPoints", bad_null, bad_not_null
    )


def test_propagation_events_summary_no_silent_drops() -> None:
    orbits = _full_feature_orbit()
    target_epochs = Epochs.from_mjd(np.array([61000.0 + 60.0 * i for i in range(40)]), scale="tdb")
    result = empyrean.propagate(orbits, target_epochs)

    if len(result.events.summary) == 0:
        pytest.fail("No events in test propagation; channel not exercised.", pytrace=False)

    bad_null, bad_not_null = _check_no_silent_drops(result.events.summary, "EventSummary")
    assert not (bad_null or bad_not_null), _format_failures("EventSummary", bad_null, bad_not_null)


# (accessor, class name) for every typed event sub-table. The
# summary-only check above is blind to per-table drops (e.g. the
# historical periapsis relative_* drop); this walks each one.
_EVENT_SUBTABLES: list[tuple[str, str]] = [
    ("close_approach_starts", "CloseApproachStarts"),
    ("close_approach_ends", "CloseApproachEnds"),
    ("periapses", "Periapses"),
    ("impacts", "Impacts"),
    ("possible_impacts", "PossibleImpacts"),
    ("atmospheric_entries", "AtmosphericEntries"),
    ("atmospheric_exits", "AtmosphericExits"),
    ("capture_starts", "CaptureStarts"),
    ("capture_ends", "CaptureEnds"),
    ("shadow_entries", "ShadowEntries"),
    ("shadow_exits", "ShadowExits"),
    ("covariance_regime_changes", "CovarianceRegimeChanges"),
    ("surface_exits", "SurfaceExits"),
    ("sampled_contacts_outside_encounters", "SampledContactsOutsideEncounters"),
    ("captured_at_epochs", "CapturedAtEpochs"),
    ("capture_episodes", "CaptureEpisodes"),
    ("capture_periapses", "CapturePeriapses"),
    ("high_sensitivities", "HighSensitivities"),
    ("chaotic_regions", "ChaoticRegions"),
    ("high_nonlinearities", "HighNonlinearities"),
    ("keyholes", "Keyholes"),
    ("bifurcations", "Bifurcations"),
    ("central_periapses", "CentralPeriapses"),
    ("ephemeris_overlaps", "EphemerisOverlaps"),
    ("nominal_encounters", "NominalEncounters"),
]


def test_event_subtables_coverage_is_complete() -> None:
    """Forcing function: every sub-table declared on the ``Events`` type must
    be in :data:`_EVENT_SUBTABLES`, so the silent-drop walk can't miss one.

    The walk lists are hand-maintained: the failure mode this guards is a
    new event family being added upstream (a new field on ``Events``) without
    anyone extending the walk, leaving the new sub-table silently unchecked.
    Reflecting the live type turns "remember to add it" into a red test.
    Static (reads ``Events.__annotations__``, no propagation/network).
    """
    from empyrean.propagation import events as _evmod

    def class_name(t: object) -> str:
        # `from __future__ import annotations` makes these strings; be robust.
        return t if isinstance(t, str) else getattr(t, "__name__", str(t))

    # All typed table fields on Events, minus the scalar `summary` rollup.
    declared = {name: class_name(t) for name, t in _evmod.Events.__annotations__.items()}
    declared.pop("summary", None)

    walked = {attr: cls for attr, cls in _EVENT_SUBTABLES}

    missing = set(declared) - set(walked)
    extra = set(walked) - set(declared)
    renamed = [
        (a, walked[a], declared[a]) for a in set(walked) & set(declared) if walked[a] != declared[a]
    ]

    problems = []
    if missing:
        problems.append(
            f"Events sub-table(s) NOT walked by test_no_silent_drops: {sorted(missing)} "
            "(add them to _EVENT_SUBTABLES so they're checked for silent drops)."
        )
    if extra:
        problems.append(
            f"_EVENT_SUBTABLES lists table(s) not on the Events type: {sorted(extra)} "
            "(remove the stale entries (renamed/removed upstream))."
        )
    if renamed:
        problems.append(f"_EVENT_SUBTABLES class-name mismatch vs Events: {renamed}")
    assert not problems, "\n".join(problems)


def test_propagation_event_subtables_no_silent_drops() -> None:
    """Walk every typed event sub-table, not just ``events.summary``.

    An empty sub-table just means this fixture didn't fire that event
    family (impacts / shadows / captures have their own fixtures below),
    so it's skipped rather than failed. The Apophis
    fixture fires close approaches + periapses, so this is what catches
    the historical periapsis ``relative_*`` drop.
    """
    orbits = _full_feature_orbit()
    target_epochs = Epochs.from_mjd(np.array([61000.0 + 60.0 * i for i in range(40)]), scale="tdb")
    result = empyrean.propagate(orbits, target_epochs)
    events = result.events

    all_bad_null: list[str] = []
    all_bad_not_null: list[str] = []
    fired: list[str] = []
    for attr, class_name in _EVENT_SUBTABLES:
        table = getattr(events, attr)
        if len(table) == 0:
            continue  # scenario didn't fire this event family
        fired.append(attr)
        bad_null, bad_not_null = _check_no_silent_drops(table, class_name)
        all_bad_null += bad_null
        all_bad_not_null += bad_not_null

    if not fired:
        pytest.fail("No event sub-tables populated by the fixture.", pytrace=False)

    assert not (all_bad_null or all_bad_not_null), (
        f"(fired sub-tables: {', '.join(fired)})\n"
        + _format_failures("Event sub-tables", all_bad_null, all_bad_not_null)
    )


def test_impactor_event_subtables_no_silent_drops() -> None:
    """Walk the impact / atmospheric-entry / shadow-entry sub-tables.

    Apophis grazes Earth but never hits it, so it never populates the
    ``impacts`` / ``atmospheric_entries`` / ``shadow_entries`` families,
    they'd stay invisibly empty in the Apophis walk above. 2008 TC3
    actually strikes the ground, firing all three. We *assert* they fired
    (an empty result here is a fixture regression, not a silent skip)
    and then walk every fired sub-table for silent drops.
    """
    orbit = _impactor_orbit()
    # Last day before impact (~MJD 54746.116). The output spacing must be
    # shorter than the ~6-minute chord through the Earth: with 0.04 d
    # (58 min) steps the pinned engine (villeneuve 1.24.0) can integrate
    # across the whole chord in one step and report an atmospheric and a
    # shadow *exit* with no impact at all. Measured 2026-10-13: that miss
    # flips with the vintage of earth_latest_high_prec.bpc, which moves the
    # adaptive step boundaries by a hair. 0.001 d (86 s) puts several
    # samples inside the Earth whatever the step sequence does
    # (empyrean-s37oj tracks the engine-side guarantee).
    target_epochs = Epochs.from_mjd(
        np.array([54746.0 + 0.001 * i for i in range(1001)]), scale="tdb"
    )
    result = empyrean.propagate(orbit, target_epochs)
    events = result.events

    # These three MUST fire, the whole point of the impactor fixture. If
    # they don't, the fixture has regressed (kernel/elements/window drift)
    # and the families below would be silently un-exercised.
    assert len(events.impacts) > 0, "impactor fixture fired no impact event"
    assert len(events.atmospheric_entries) > 0, "impactor fixture fired no atmospheric entry"
    assert len(events.shadow_entries) > 0, "impactor fixture fired no shadow entry"

    all_bad_null: list[str] = []
    all_bad_not_null: list[str] = []
    fired: list[str] = []
    for attr, class_name in _EVENT_SUBTABLES:
        table = getattr(events, attr)
        if len(table) == 0:
            continue
        fired.append(attr)
        bad_null, bad_not_null = _check_no_silent_drops(table, class_name)
        all_bad_null += bad_null
        all_bad_not_null += bad_not_null

    assert not (all_bad_null or all_bad_not_null), (
        f"(fired sub-tables: {', '.join(fired)})\n"
        + _format_failures("Impactor event sub-tables", all_bad_null, all_bad_not_null)
    )


# ── Grazing flyby: atmospheric_exits + shadow_exits ──
#
# The 2008 TC3 impactor strikes the ground, so it only ever fires the
# ``*_entry`` event families; it never comes back out. A grazing
# hyperbolic Earth flyby that dips into the atmosphere and Earth's shadow
# and *exits* without striking the ground is the only thing that fires the
# ``atmospheric_exits`` / ``shadow_exits`` sub-tables. The Earth radius /
# GM literals below must track villeneuve's monitored-body registry
# (villeneuve/src/events/detectors/default_registry.rs).
_R_EQ_AU = 4.2635e-5  # Earth equatorial radius (AU) = 6378.137 km
_MU_EARTH = 8.887692446e-10  # Earth GM (AU^3 / day^2)
_GRAZER_EPOCH = 60200.0  # MJD TDB (matches the villeneuve CA-detector tests)


def _grazing_flyby_orbit() -> tuple[CartesianOrbits, np.ndarray]:
    """Grazing hyperbolic Earth flyby with perigee ~43 km above the surface.

    Aimed down the anti-solar axis so the close approach crosses Earth's
    shadow. Enters and EXITS both the atmosphere (band: surface .. surface +
    100 km) and the shadow without ever reaching the ground, so it fires the
    ``*_exit`` families the impactor never reaches. Built analytically as a
    geocentric hyperbolic conic offset from Earth's ephemeris state, so there
    is no Python-side numerical integration. Hermetic: only ``get_states``
    (de440 kernel) + ``propagate``, no network.
    """
    epoch = _GRAZER_EPOCH

    # Earth and Sun heliocentric (SSB-centered) ecliptic states at the epoch.
    earth = empyrean.get_states(
        Origin.EARTH, Origin.SSB, Epochs.from_mjd([epoch], scale="tdb"), Frame.ECLIPTICJ2000
    )
    e_r = np.array([earth.x[0].as_py(), earth.y[0].as_py(), earth.z[0].as_py()])
    e_v = np.array([earth.vx[0].as_py(), earth.vy[0].as_py(), earth.vz[0].as_py()])
    sun = empyrean.get_states(
        Origin.SUN, Origin.SSB, Epochs.from_mjd([epoch], scale="tdb"), Frame.ECLIPTICJ2000
    )
    s_r = np.array([sun.x[0].as_py(), sun.y[0].as_py(), sun.z[0].as_py()])
    s_v = np.array([sun.vx[0].as_py(), sun.vy[0].as_py(), sun.vz[0].as_py()])

    # Shadow axis: from Earth, directly away from the Sun.
    antisolar = (e_r - s_r) / np.linalg.norm(e_r - s_r)

    # Geocentric hyperbolic conic with perigee on the anti-solar axis.
    rp = 1.007 * _R_EQ_AU  # perigee radius (~43 km altitude; atmo band is 0-100 km)
    e_orb = 1.6  # hyperbolic eccentricity
    r_p_hat = antisolar
    tang = np.cross([0.0, 0.0, 1.0], r_p_hat)
    tang /= np.linalg.norm(tang)  # perigee velocity direction (in-plane)

    p = rp * (1.0 + e_orb)  # semi-latus rectum
    h = np.sqrt(_MU_EARTH * p)  # specific angular momentum
    a = rp / (e_orb - 1.0)  # |semi-major axis|

    # Inbound start at ~5 R_eq (above the atmosphere, inside the 0.01 AU
    # close-approach zone): solve the conic for the inbound true anomaly.
    r_start = 5.0 * _R_EQ_AU
    cos_nu = np.clip((p / r_start - 1.0) / e_orb, -1.0, 1.0)
    nu = -np.arccos(cos_nu)  # negative => inbound branch

    # Perifocal position/velocity, then rotate into the ecliptic frame.
    r_pf = r_start * np.array([np.cos(nu), np.sin(nu), 0.0])
    v_pf = (_MU_EARTH / h) * np.array([-np.sin(nu), e_orb + np.cos(nu), 0.0])
    rot = np.column_stack([r_p_hat, tang, np.cross(r_p_hat, tang)])
    r_geo = rot @ r_pf
    v_geo = rot @ v_pf

    # Geocentric offset -> Sun-centered (heliocentric) ecliptic state.
    helio_x = e_r + r_geo - s_r
    helio_v = e_v + v_geo - s_v

    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[epoch], scale="tdb"),
        x=[helio_x[0]],
        y=[helio_x[1]],
        z=[helio_x[2]],
        vx=[helio_v[0]],
        vy=[helio_v[1]],
        vz=[helio_v[2]],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    orbits = CartesianOrbits.from_kwargs(
        orbit_id=["GRAZER_TEST"],
        object_id=["grazing_flyby"],
        coordinates=coords,
    )

    # Time-to-perigee from the hyperbolic mean anomaly; the grid spans the
    # full encounter (inbound + perigee + outbound) with fine steps so both
    # the atmosphere and shadow crossings are bracketed.
    big_f = np.arcsinh(np.sin(nu) * np.sqrt(e_orb**2 - 1.0) / (1.0 + e_orb * np.cos(nu)))
    mean_anom = e_orb * np.sinh(big_f) - big_f
    t_to_peri = -mean_anom / np.sqrt(_MU_EARTH / a**3)
    target_epochs = Epochs.from_mjd(epoch + np.linspace(0.0, 2.4 * t_to_peri, 200), scale="tdb")
    return orbits, target_epochs


def test_grazer_event_subtables_no_silent_drops() -> None:
    """Walk the atmospheric-exit / shadow-exit sub-tables.

    We *assert* atmospheric_exits and shadow_exits fired (and impacts == 0,
    an impact means it struck the ground and the ``*_exit`` families would be
    empty), then walk every fired sub-table for silent drops.
    """
    orbits, target_epochs = _grazing_flyby_orbit()
    cfg = EventConfig(
        close_approaches=True,
        impacts=True,
        atmospheric=True,
        shadow_events=True,
        possible_impacts=False,
        body_filter=[Origin.EARTH],
    )
    result = empyrean.propagate(orbits, target_epochs, events=cfg)
    events = result.events

    assert len(events.impacts) == 0, "grazer struck the ground; *_exit families won't fire"
    assert len(events.atmospheric_exits) > 0, "grazer fired no atmospheric exit"
    assert len(events.shadow_exits) > 0, "grazer fired no shadow exit"

    all_bad_null: list[str] = []
    all_bad_not_null: list[str] = []
    fired: list[str] = []
    for attr, class_name in _EVENT_SUBTABLES:
        table = getattr(events, attr)
        if len(table) == 0:
            continue
        fired.append(attr)
        bad_null, bad_not_null = _check_no_silent_drops(table, class_name)
        all_bad_null += bad_null
        all_bad_not_null += bad_not_null

    assert not (all_bad_null or all_bad_not_null), (
        f"(fired sub-tables: {', '.join(fired)})\n"
        + _format_failures("Grazer event sub-tables", all_bad_null, all_bad_not_null)
    )


# ── Temporary capture: capture_starts + capture_ends ──


def _cd3_capture_orbit() -> CartesianOrbits:
    """2020 CD3 on its real temporarily-captured (mini-moon) arc.

    Real 2020 CD3 Keplerian elements at MJD 61000 TDB (MPCORB), the same
    state villeneuve's ground-truth Rust test
    ``src/propagation.rs::test_cd3_capture_encounter_trajectory`` uses.
    Converted to Cartesian so a small diagonal covariance can be attached
    (same idiom as ``_full_feature_orbit``): without it the capture
    sub-tables' ``jacobi_constant_sigma`` column is all-null (the C_J
    uncertainty is computed from the propagated 6x6 covariance), so the
    covariance exercises that column rather than masking it.
    """
    kep = KeplerianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[61000.0], scale="tdb"),
        a=[1.0290321],
        e=[0.0123739],
        i=[0.63395],
        raan=[82.23884],
        ap=[49.97029],
        ma=[204.06955],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    cart = transform_coordinates(kep, CartesianCoordinates).coordinates
    cov = np.diag([1e-16, 1e-16, 1e-16, 1e-20, 1e-20, 1e-20])[None, :, :]
    cart = cart.set_column("covariance", CartesianCovariance.from_matrix(cov))
    return CartesianOrbits.from_kwargs(
        orbit_id=["2020 CD3"],
        object_id=["2020 CD3"],
        coordinates=cart,
    )


def test_capture_event_subtables_no_silent_drops() -> None:
    """2020 CD3 temporary Earth capture fires capture_starts + capture_ends.

    The object becomes gravitationally bound to Earth (capture_start), orbits
    through the 2017-2020 window, then escapes (capture_end). We assert both
    capture families fired (an empty result is a fixture regression, not a
    silent skip) and walk every fired sub-table for silent drops. Only the
    counts/columns are asserted; the exact capture epochs are chaotic and
    FP-sensitive, so they are deliberately not pinned.
    """
    orbit = _cd3_capture_orbit()
    config = PropagationConfig(
        force_model=ForceModelTier.APPROXIMATE,
        # The validity index at a capture periapsis is formed only when asked.
        assess_expansion_validity=True,
        events=EventConfig(
            close_approaches=True,
            dense_output=True,
            dense_output_cadence_days=1.0 / 24.0,  # 1-hour cadence
        ),
        advanced=AdvancedIntegratorConfig(
            origin_switching=OriginSwitchingConfig(enabled=True, hysteresis=0.2),
        ),
    )
    # Coarse 50-day grid over the real 2017-2020 CD3 capture window. Capture
    # detection runs on the main integration grid, so a coarse target grid is
    # sufficient.
    target_epochs = Epochs.from_mjd(np.array([57000.0 + 50.0 * i for i in range(41)]), scale="tdb")
    result = empyrean.propagate(orbit, target_epochs, config=config)
    events = result.events

    assert len(events.capture_starts) > 0, "CD3 fixture fired no capture_start"
    assert len(events.capture_ends) > 0, "CD3 fixture fired no capture_end"

    all_bad_null: list[str] = []
    all_bad_not_null: list[str] = []
    fired: list[str] = []
    for attr, class_name in _EVENT_SUBTABLES:
        table = getattr(events, attr)
        if len(table) == 0:
            continue
        fired.append(attr)
        bad_null, bad_not_null = _check_no_silent_drops(table, class_name)
        all_bad_null += bad_null
        all_bad_not_null += bad_not_null

    # The allow-listed episode columns are null only because no sampling
    # method was requested: every episode must say so.
    assert set(events.capture_episodes.probability_status.to_pylist()) <= {
        "withheld_not_an_estimator",
        "withheld_no_resolved_draw",
    }
    assert not (all_bad_null or all_bad_not_null), (
        f"(fired sub-tables: {', '.join(fired)})\n"
        + _format_failures("Capture event sub-tables", all_bad_null, all_bad_not_null)
    )


# ── Covariance regime change: UncertaintyMethod.AUTO ──
#
# covariance_regime_changes fire under UncertaintyMethod.AUTO, which records a
# Linear -> SecondOrder transition as a CovarianceRegimeChange. AUTO used to be
# unreachable from empyrean.propagate (silently coerced to first_order in
# PropagationConfig._to_wire_dict), since fixed.
_KM_PER_AU = 149_597_870.7
_S_PER_DAY = 86_400.0


def _auto_escalation_orbit() -> CartesianOrbits:
    """Apophis with the loose covariance the villeneuve reference test uses to
    exercise AUTO escalation to second order at the 2029 flyby.

    sigma_pos ~5000 km, sigma_vel ~5 cm/s. The 2029 Earth flyby drives AUTO to
    escalate Linear -> SecondOrder at the CA window and emit the regime-change
    rows.
    """
    s = APOPHIS_STATE
    sigma_pos_au = 5000.0 / _KM_PER_AU
    sigma_vel_au_d = 0.05 * _S_PER_DAY / 1e3 / _KM_PER_AU  # 5 cm/s -> AU/day
    cov_matrix = np.diag(
        [
            sigma_pos_au**2,
            sigma_pos_au**2,
            sigma_pos_au**2,
            sigma_vel_au_d**2,
            sigma_vel_au_d**2,
            sigma_vel_au_d**2,
        ]
    )[None, :, :]
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[s["epoch"]], scale="tdb"),
        x=[s["x"]],
        y=[s["y"]],
        z=[s["z"]],
        vx=[s["vx"]],
        vy=[s["vy"]],
        vz=[s["vz"]],
        covariance=CartesianCovariance.from_matrix(cov_matrix),
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    return CartesianOrbits.from_kwargs(
        orbit_id=["AUTO_ESCALATION_TEST"],
        object_id=["99942 Apophis"],
        coordinates=coords,
    )


def test_covariance_regime_changes_fire_under_auto() -> None:
    """covariance_regime_changes fire under UncertaintyMethod.AUTO.

    The Apophis 2029 deep flyby with a 5000 km / 5 cm/s covariance drives AUTO
    to escalate to second order under a real Jet2 pass, so AUTO emits
    Linear -> SecondOrder (and back) regime-change rows at the CA window
    boundary. We assert the family fired (an empty result means
    AUTO regressed to a silent first_order downgrade, a previously fixed bug)
    and walk the CovarianceRegimeChanges columns for silent drops, since this
    is the only fixture that reaches this event family.
    """
    orbits = _auto_escalation_orbit()
    t_ca = 62240.0  # ~2029-04-13 Earth flyby
    target_epochs = Epochs.from_mjd(
        np.array([t_ca - 30.0, t_ca - 5.0, t_ca, t_ca + 5.0, t_ca + 30.0]), scale="tdb"
    )
    result = empyrean.propagate(
        orbits,
        target_epochs,
        uncertainty_method=UncertaintyMethod.AUTO,
        events=EventConfig(body_filter=[Origin.EARTH]),
    )
    regime_changes = result.events.covariance_regime_changes
    assert len(regime_changes) > 0, (
        "AUTO fired no covariance_regime_changes, likely a silent first_order downgrade regression"
    )

    bad_null, bad_not_null = _check_no_silent_drops(regime_changes, "CovarianceRegimeChanges")
    assert not (bad_null or bad_not_null), _format_failures(
        "CovarianceRegimeChanges", bad_null, bad_not_null
    )


def test_auto_method_label_round_trips_in_ip_and_bplane() -> None:
    """The IP / B-plane ``method`` column must report the method that ran.

    Auto IP/B-plane results were silently relabelled ``first_order`` on
    readback because the wrapper's ``method_from_tag`` and the Python
    ``_TAG_TO_METHOD`` both lacked the tag-4 (Auto) arm; the
    IP value was correct but the reported method was wrong. Pin every method's
    label so a future tag-map gap fails loudly rather than silently collapsing
    to first_order.
    """
    orbits = _auto_escalation_orbit()
    for method, expected in (
        (UncertaintyMethod.FIRST_ORDER, "first_order"),
        (UncertaintyMethod.SECOND_ORDER, "second_order"),
        (UncertaintyMethod.AUTO, "auto"),
    ):
        ips = compute_impact_probabilities(
            orbits,
            end_epoch=Epochs.from_mjd([62300.0], scale="tdb"),
            methods=[method],
            body_filter=[Origin.EARTH],
        ).probabilities
        if len(ips) > 0:
            assert set(ips.method.to_pylist()) == {expected}, (
                f"IP method label for {method.value}: got {set(ips.method.to_pylist())}"
            )
        bps = compute_b_planes(
            orbits,
            end_epoch=Epochs.from_mjd([62300.0], scale="tdb"),
            methods=[method],
            body_filter=[Origin.EARTH],
        ).b_planes
        if len(bps) > 0:
            assert set(bps.method.to_pylist()) == {expected}, (
                f"B-plane method label for {method.value}: got {set(bps.method.to_pylist())}"
            )


def test_propagation_state_sensitivities_no_silent_drops() -> None:
    """STM/STT arrays on ``result.sensitivity`` (StateSensitivities).

    Requested via a second-order uncertainty method. The inventory found
    this family clean across the C ABI; this locks that in, so a future
    regression that drops an STM/STT column fails loudly.
    """
    orbits = _full_feature_orbit()
    target_epochs = Epochs.from_mjd(np.array([61000.0 + 60.0 * i for i in range(40)]), scale="tdb")
    result = empyrean.propagate(
        orbits, target_epochs, uncertainty_method=UncertaintyMethod.SECOND_ORDER
    )
    if result.sensitivity is None or len(result.sensitivity) == 0:
        pytest.fail("No state sensitivities produced.", pytrace=False)

    bad_null, bad_not_null = _check_no_silent_drops(result.sensitivity, "StateSensitivities")
    assert not (bad_null or bad_not_null), _format_failures(
        "StateSensitivities", bad_null, bad_not_null
    )


def test_ephemeris_observation_sensitivities_no_silent_drops() -> None:
    """Observation Jacobian/Hessian chains on ``EphemerisResult.sensitivity``.

    Historically dropped at the C ABI: ``build_ephemeris_config_from_c``
    hand-rolled a three-field subset of the propagation config, so
    ``compute_stm`` never reached the engine and the table came back
    empty on every call. It is wired through now, so an empty table is a
    regression, not a reason to skip; this test is the regression guard
    and it has to fail if the drop comes back.
    """
    orbits = _full_feature_orbit()
    observers = Observers.from_code(
        "500", Epochs.from_mjd([61000.5, 61010.5, 61020.5], scale="tdb")
    )
    result = generate_ephemeris(orbits, observers, uncertainty_method=UncertaintyMethod.FIRST_ORDER)
    sens = result.sensitivity
    assert sens is not None and len(sens) > 0, (
        "EphemerisResult.sensitivity came back empty for an orbit carrying a covariance, "
        "the observation-sensitivity chain has been dropped at the C ABI again"
    )

    bad_null, bad_not_null = _check_no_silent_drops(sens, "ObservationSensitivities")
    assert not (bad_null or bad_not_null), _format_failures(
        "ObservationSensitivities", bad_null, bad_not_null
    )


def test_ephemeris_no_silent_drops() -> None:
    orbits = _full_feature_orbit()
    # A real ground site, deliberately: the geocenter (500) has no local
    # horizon, so its zenith/azimuth/hour-angle columns are legitimately
    # all-null and this sweep would learn nothing about them. A site in
    # the registry makes the engine compute all three, so a marshaling
    # drop of the topocentric block fails here instead of hiding behind
    # the horizonless case.
    observers = Observers.from_code(
        "689", Epochs.from_mjd([61000.5, 61010.5, 61020.5], scale="tdb")
    )
    result = generate_ephemeris(
        orbits,
        observers,
        # The sky joint's expansion index is formed only when asked.
        config=EphemerisConfig(propagation=PropagationConfig(assess_expansion_validity=True)),
    )

    if len(result.ephemeris) == 0:
        pytest.fail("No ephemeris rows generated.", pytrace=False)

    bad_null, bad_not_null = _check_no_silent_drops(result.ephemeris, "Ephemeris")
    assert not (bad_null or bad_not_null), _format_failures("Ephemeris", bad_null, bad_not_null)


def test_impact_probabilities_no_silent_drops() -> None:
    orbits = _full_feature_orbit()
    ips = compute_impact_probabilities(
        orbits,
        end_epoch=Epochs.from_mjd([63000.0], scale="tdb"),
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    ).probabilities
    if len(ips) == 0:
        pytest.fail("No impact-probability rows produced.", pytrace=False)

    bad_null, bad_not_null = _check_no_silent_drops(ips, "ImpactProbabilities")
    assert not (bad_null or bad_not_null), _format_failures(
        "ImpactProbabilities", bad_null, bad_not_null
    )


def test_impactor_impact_probabilities_carry_the_surface_point() -> None:
    """The IP channel's impact location, on the fixture that has one.

    ``impact_latitude_deg`` / ``impact_longitude_deg`` /
    ``impact_altitude_km`` are on :data:`ALLOWED_ALL_NULL` because the
    Apophis fly-by has no surface strike. That entry would also hide a
    genuine C-ABI drop, so this is the wiring guard: 2008 TC3 *does*
    strike the ground, and its row must carry a real surface point.

    Two properties are pinned:

    * **Population is a property of the trajectory, not the method.** The
      impact point is the nominal trajectory's surface crossing (copied
      from the matching ``Impact`` event), so every uncertainty method
      reports the same coordinates; an impacting row is never null and a
      fly-by row is never non-null, whichever method produced it.
    * **The coordinates are real.** 2008 TC3 fell over the Nubian Desert
      in northern Sudan on 2008-10-07 (Jenniskens et al. 2009, *Nature*
      458, 485, the Almahata Sitta fall), so the recovered sub-point must
      land in that region, on the surface.
    """
    orbit = _impactor_orbit()
    for method in (UncertaintyMethod.FIRST_ORDER, UncertaintyMethod.MONTE_CARLO):
        ips = compute_impact_probabilities(
            orbit,
            end_epoch=Epochs.from_mjd([54747.0], scale="tdb"),
            methods=[method],
            body_filter=[Origin.EARTH],
        ).probabilities
        assert len(ips) > 0, f"impactor fixture produced no IP row under {method.value}"

        miss = ips.miss_distance_km.to_numpy(zero_copy_only=False)
        radius = ips.effective_radius_km.to_numpy(zero_copy_only=False)
        assert np.all(miss < radius), (
            "impactor fixture no longer strikes Earth; the fixture has regressed "
            f"(miss {miss} km vs effective radius {radius} km)"
        )

        lat = ips.impact_latitude_deg.to_pylist()
        lon = ips.impact_longitude_deg.to_pylist()
        alt = ips.impact_altitude_km.to_pylist()
        assert all(v is not None for v in lat + lon + alt), (
            f"impact location dropped at the C ABI under {method.value}: "
            f"lat={lat} lon={lon} alt={alt}"
        )
        # Northern Sudan, on the surface. The band is deliberately regional,
        # not a fake-precision match to a published sub-point.
        assert all(18.0 < v < 24.0 for v in lat), f"impact latitude off Sudan: {lat}"
        assert all(29.0 < v < 36.0 for v in lon), f"impact longitude off Sudan: {lon}"
        assert all(abs(v) < 1.0 for v in alt), f"impact point is not on the surface: {alt} km"


def test_b_planes_no_silent_drops() -> None:
    orbits = _full_feature_orbit()
    bps = compute_b_planes(
        orbits,
        end_epoch=Epochs.from_mjd([63000.0], scale="tdb"),
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    ).b_planes
    if len(bps) == 0:
        pytest.fail("No b-plane rows produced.", pytrace=False)

    bad_null, bad_not_null = _check_no_silent_drops(bps, "BPlanes")
    assert not (bad_null or bad_not_null), _format_failures("BPlanes", bad_null, bad_not_null)


# ── Non-grav covariance reaches the engine ───────────────────────────
#
# The forward-model marshals (propagate / generate_ephemeris / impact) used to
# silently drop the fitted non-grav 3x3 covariance (`ng_covariance`) that the
# OD path already threaded; only the OD determine→refine loop carried it. The
# fix routes every builder through one exhaustive `assemble_orbit` chokepoint
# and adds the (has_non_grav_cov, non_grav_cov) kwargs to each entry point. The
# load-bearing assertion below is a DIFFERENCE, not a magnitude: an orbit with
# a fitted non-grav covariance must propagate to a LARGER per-state covariance
# than the otherwise-identical orbit without one, because the non-grav
# parameter uncertainty maps into state uncertainty through the STM's non-grav
# partials. That only happens when the non-grav force term is active, so this
# fixture carries a real (transverse Yarkovsky) A2, unlike the all-zero-coef
# `_full_feature_orbit`, where the covariance is inert.


def _non_grav_solved_orbit(with_cov: bool) -> CartesianOrbits:
    """Apophis with an ACTIVE transverse non-grav (Yarkovsky A2) and,
    when ``with_cov``, a fitted 3x3 non-grav covariance attached.

    The two variants are byte-identical except for the presence of the
    non-grav covariance, so any difference in the propagated per-state
    covariance is attributable solely to ``ng_covariance`` reaching the
    engine.
    """
    s = APOPHIS_STATE
    coords = CartesianCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[s["epoch"]], scale="tdb"),
        x=[s["x"]],
        y=[s["y"]],
        z=[s["z"]],
        vx=[s["vx"]],
        vy=[s["vy"]],
        vz=[s["vz"]],
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    non_grav = NonGravParams.from_kwargs(
        a1=[0.0],
        a2=[1.0e-14],  # transverse Yarkovsky (au/day^2); activates the non-grav term
        a3=[0.0],
        model=["inverse_square"],
    )
    state6 = np.diag([1e-16, 1e-16, 1e-16, 1e-20, 1e-20, 1e-20])
    if with_cov:
        # The fitted (A1, A2, A3) prior rides the joint's Marsden axes
        # (a width-9 state+Marsden joint).
        joint = _prior_joint(state6, [1.0e-20, 1.0e-20, 1.0e-20], present_bits=0b111)
    else:
        # Byte-identical state prior, no Marsden covariance: a width-6
        # state-only joint, so any difference in the propagated covariance is
        # attributable solely to the Marsden prior reaching the engine.
        joint = _prior_joint(state6, [], present_bits=0)
    return CartesianOrbits.from_kwargs(
        orbit_id=["NG_COV_TEST"],
        object_id=["99942 Apophis"],
        coordinates=coords,
        non_grav=non_grav,
        covariance=PackedJoints.from_joints([joint]),
    )


def _position_sigma(states: CartesianOrbits) -> np.ndarray:
    """Per-state 1σ position magnitude (AU) from the propagated 6x6 covariance."""
    from empyrean._convert import _covariance_to_matrix

    m = _covariance_to_matrix(states.coordinates.covariance)  # (n, 6, 6)
    return np.sqrt(m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2])


def test_ng_covariance_reaches_propagated_covariance() -> None:
    """A fitted non-grav covariance must inflate the propagated per-state
    covariance, the direct reproduction of the dropped-covariance bug.

    Propagates two orbits identical except for the presence of ``ng_covariance``
    and asserts (1) the per-state position sigma is strictly larger with the
    covariance present (proving it reached the engine; the bug dropped it and
    the two runs were bit-identical), and (2) the no-covariance run is
    deterministic (control: re-running it reproduces the covariance exactly, so
    the difference in (1) is attributable to ``ng_covariance``, not noise).
    """
    target_epochs = Epochs.from_mjd(np.array([61000.0 + 30.0 * i for i in range(6)]), scale="tdb")

    with_cov = empyrean.propagate(
        _non_grav_solved_orbit(with_cov=True),
        target_epochs,
        uncertainty_method=UncertaintyMethod.SECOND_ORDER,
    )
    without_cov = empyrean.propagate(
        _non_grav_solved_orbit(with_cov=False),
        target_epochs,
        uncertainty_method=UncertaintyMethod.SECOND_ORDER,
    )

    sig_with = _position_sigma(with_cov.states)
    sig_without = _position_sigma(without_cov.states)

    # Later states must be strictly inflated by the non-grav prior. (The first
    # state is at the epoch, where the covariance is the input 6x6 for both.)
    assert np.all(sig_with[1:] > sig_without[1:] * (1.0 + 1.0e-6)), (
        "ng_covariance did not inflate the propagated covariance; it was "
        f"dropped before reaching the engine.\n  with cov: {sig_with}\n"
        f"  without:  {sig_without}"
    )

    # Control: the no-cov run is deterministic, so the inflation above is the
    # covariance's doing, not run-to-run noise.
    without_cov_again = empyrean.propagate(
        _non_grav_solved_orbit(with_cov=False),
        target_epochs,
        uncertainty_method=UncertaintyMethod.SECOND_ORDER,
    )
    sig_without_again = _position_sigma(without_cov_again.states)
    np.testing.assert_array_equal(
        sig_without,
        sig_without_again,
        err_msg="no-covariance propagation is non-deterministic; control invalid",
    )


def test_ng_covariance_threads_through_ephemeris_and_impact() -> None:
    """The ephemeris / impact entry points accept and thread ``ng_covariance``.

    Both marshals now route through the same ``assemble_orbit`` chokepoint and
    accept the ``(has_non_grav_cov, non_grav_cov)`` kwargs, so a fitted orbit
    reaches these paths without a marshal-time drop or crash. This test drives
    both with a covariance-bearing orbit and asserts they produce valid output.

    A numeric DIFFERENCE assertion is deliberately NOT made here; it is not
    observable in this distribution:

    * generate_ephemeris: the sky (spherical) covariance is dropped at the C
      ABI (see the ``Ephemeris.coordinates.covariance.*`` allow-list entries
      above), so the non-grav contribution cannot be read back from Python.
    * compute_impact_probabilities / compute_b_planes: the engine's IP /
      B-plane uncertainty is built from the 6x6 state covariance only; it does
      not fold in the non-grav 3x3, so ``sigma_distance`` is unchanged by
      ``ng_covariance`` (verified: unchanged even with a 1e-12 covariance).

    The load-bearing DIFFERENCE gate is
    :func:`test_ng_covariance_reaches_propagated_covariance` (propagate path).
    """
    orbits = _non_grav_solved_orbit(with_cov=True)

    observers = Observers.from_code(
        "500", Epochs.from_mjd([61000.5, 61010.5, 61020.5], scale="tdb")
    )
    eph = generate_ephemeris(orbits, observers)
    assert len(eph.ephemeris) > 0, "ephemeris path produced no rows with ng_covariance present"

    ips = compute_impact_probabilities(
        orbits,
        end_epoch=Epochs.from_mjd([62300.0], scale="tdb"),
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    ).probabilities
    bps = compute_b_planes(
        orbits,
        end_epoch=Epochs.from_mjd([62300.0], scale="tdb"),
        methods=[UncertaintyMethod.FIRST_ORDER],
        body_filter=[Origin.EARTH],
    ).b_planes
    # The Apophis 2029 flyby fires a close approach, so both channels return a
    # row; a finite sigma confirms the covariance-bearing orbit propagated
    # through without a marshal-time failure.
    assert len(ips) > 0 and np.all(
        np.isfinite(ips.sigma_distance_km.to_numpy(zero_copy_only=False))
    )
    assert len(bps) > 0


# ── Observation planning ──────────────────────────────────────────────
#
# The plan's output surface has two blocks that are null by construction
# on the wrong kind of row (sky-plane geometry on radar, the radar block
# on optical), so the fixture below carries BOTH kinds; the allow-list
# is a last resort and neither block needs an entry.


def _plan_orbit_barycentric() -> CartesianOrbits:
    """Apophis with a covariance, shifted to the barycentric basis the
    planner evaluates in.

    Derived from :func:`_full_feature_orbit` through
    :func:`transform_orbits` (the covariance-bearing transform) so the two
    fixtures cannot drift; the origin shift is a pure translation, so the
    packed joint carries over unchanged.
    """
    orbits = transform_orbits(_full_feature_orbit(), CartesianOrbits, origin=Origin.SSB).orbits
    return orbits.set_column("orbit_id", pa.array(["PLAN_TEST"], type=pa.large_string()))


def _plan_candidates() -> list[PlannedObservation]:
    """Two optical sites, a caller-supplied-SNR radar run, and one that
    has to derive its SNR from the link budget.

    Every output block has an input that populates it: without the radar
    rows the radar block would be uniformly null, without the optical
    rows the sky-plane block would be, and without the link-budget row
    ``radar_provenance`` would be empty everywhere.
    """
    t0 = APOPHIS_STATE["epoch"]
    return [
        PlannedObservation.optical(Epochs.from_mjd(t0 + 10.0, scale="tdb"), "F51", (0.2, 0.2)),
        PlannedObservation.optical(Epochs.from_mjd(t0 + 12.0, scale="tdb"), "568", (0.3, 0.3)),
        PlannedObservation.radar(
            Epochs.from_mjd(t0 + 15.0, scale="tdb"),
            radar_bandwidth_hz=1.0e5,
            radar_freq_resolution_hz=0.1,
            radar_snr=50.0,
        ),
        PlannedObservation.radar(
            Epochs.from_mjd(t0 + 20.0, scale="tdb"),
            radar_bandwidth_hz=1.0e5,
            radar_freq_resolution_hz=0.1,
            radar_target_h_mag=19.7,
            radar_target_visual_albedo=0.23,
            radar_target_radar_albedo=0.15,
            radar_integration_s=600.0,
        ),
    ]


# (attribute, class name) for every quivr table hanging off PlanResult.
_PLAN_SUBTABLES: list[tuple[str, str]] = [
    ("metrics", "PlanMetrics"),
    ("candidates", "PlanCandidates"),
    ("ephemeris", "PlanEphemeris"),
    ("warnings", "PropagationWarnings"),
]


def test_plan_subtables_coverage_is_complete() -> None:
    """Forcing function: every quivr table declared on ``PlanResult`` must
    be in :data:`_PLAN_SUBTABLES`, so the silent-drop walk can't miss one.

    Static (reads ``PlanResult.__annotations__``, no engine call). The
    failure mode it guards is a new output table landing upstream without
    anyone extending the walk, leaving it silently unchecked.
    """
    import empyrean.planning.result as _planmod

    def class_name(t: object) -> str:
        # `from __future__ import annotations` makes these strings.
        return t if isinstance(t, str) else getattr(t, "__name__", str(t))

    # The scalar labels (orbit_id, active_width, log_det_gain, resolved_method)
    # are not tables.
    # The survival statement, the triggers, the branches, the census, the
    # conditioning window, the detection bound, the report method and the
    # planning warnings are dataclass values, not quivr tables; their
    # per-field decode is covered by test_plan_survival.
    scalars = {
        "orbit_id",
        "active_width",
        "log_det_gain",
        "resolved_method",
        "resolved_report_method",
        "report_epoch",
        "prior_epoch",
        "prior_sigma_a2",
        "posterior_sigma_a2",
        "survival",
        "escalation_triggers",
        "conditioned_through",
        "posterior_support_census",
        "branch_gains",
        "detection_information",
        "planning_warnings",
    }
    declared = {
        name: class_name(t)
        for name, t in _planmod.PlanResult.__annotations__.items()
        if name not in scalars
    }
    walked = dict(_PLAN_SUBTABLES)

    missing = set(declared) - set(walked)
    extra = set(walked) - set(declared)
    renamed = [
        (a, walked[a], declared[a]) for a in set(walked) & set(declared) if walked[a] != declared[a]
    ]

    problems = []
    if missing:
        problems.append(
            f"PlanResult table(s) NOT walked by test_no_silent_drops: {sorted(missing)} "
            "(add them to _PLAN_SUBTABLES so they're checked for silent drops)."
        )
    if extra:
        problems.append(
            f"_PLAN_SUBTABLES lists table(s) not on PlanResult: {sorted(extra)} "
            "(remove the stale entries (renamed/removed upstream))."
        )
    if renamed:
        problems.append(f"_PLAN_SUBTABLES class-name mismatch vs PlanResult: {renamed}")
    assert not problems, "\n".join(problems)


def test_plan_metrics_no_silent_drops() -> None:
    plan = evaluate_plan(_plan_orbit_barycentric(), _plan_candidates())

    assert len(plan.metrics) == 2, (
        f"metrics brackets the campaign with a prior and a posterior row, got {len(plan.metrics)}"
    )
    bad_null, bad_not_null = _check_no_silent_drops(plan.metrics, "PlanMetrics")
    assert not (bad_null or bad_not_null), _format_failures("PlanMetrics", bad_null, bad_not_null)


def test_plan_candidates_no_silent_drops() -> None:
    plan = evaluate_plan(_plan_orbit_barycentric(), _plan_candidates())

    # `_check_no_silent_drops` skips zero-row columns, so without this the
    # whole walk passes vacuously on an empty table, and PlanCandidates
    # is the table the surface exists to produce.
    assert len(plan.candidates) == len(_plan_candidates()), (
        f"expected one row per submitted candidate, got {len(plan.candidates)}"
    )
    bad_null, bad_not_null = _check_no_silent_drops(plan.candidates, "PlanCandidates")
    assert not (bad_null or bad_not_null), _format_failures(
        "PlanCandidates", bad_null, bad_not_null
    )


def test_second_order_plan_measures_the_candidate_pairs() -> None:
    """The two pairs the walk above allow-lists are present, per optical candidate and
    per observed axis, under the second-order method, and null on the radar rows."""
    from empyrean import PlanningConfig

    plan = evaluate_plan(
        _plan_orbit_barycentric(),
        _plan_candidates(),
        PlanningConfig(uncertainty_method=UncertaintyMethod.SECOND_ORDER),
    )
    kinds = plan.candidates.kind.to_pylist()
    shifts = plan.candidates.sky_mean_shift_arcsec.to_pylist()
    curv = plan.candidates.curvature_index.to_pylist()
    assert len(shifts) == len(curv) == len(kinds)
    for kind, shift, index in zip(kinds, shifts, curv, strict=True):
        assert (index is not None) and len(index) == 2, "second order measures it for every row"
        assert all(v >= 0.0 for v in index)
        if kind == "optical":
            assert shift is not None and len(shift) == 2
        else:
            assert shift is None, "a radar candidate has no sky mean shift"


def test_plan_states_where_it_was_evaluated_and_has_no_a2_on_a_state_only_plan() -> None:
    plan = evaluate_plan(_plan_orbit_barycentric(), _plan_candidates())
    assert len(plan.report_epoch) == 1 and len(plan.prior_epoch) == 1
    assert plan.report_epoch.scale == "tdb" and plan.prior_epoch.scale == "tdb"
    # The orbit declares its Marsden coefficients, so the plan is over the state and
    # every one of them (6 + 3); this entry used to plan the state alone (6).
    assert plan.active_width == 9
    # A2 is in the solve-for set, so its prior and posterior sigma are stated.
    assert plan.prior_sigma_a2 is not None and plan.posterior_sigma_a2 is not None


def test_plan_ephemeris_no_silent_drops() -> None:
    plan = evaluate_plan(_plan_orbit_barycentric(), _plan_candidates())

    assert len(plan.ephemeris) > 0, "optical candidates must produce an ephemeris"
    bad_null, bad_not_null = _check_no_silent_drops(plan.ephemeris, "PlanEphemeris")
    assert not (bad_null or bad_not_null), _format_failures("PlanEphemeris", bad_null, bad_not_null)


def test_plan_radar_provenance_is_carried_not_summarized() -> None:
    """The link-budget notes are the wiring guard for the one output the
    C ABI ships as a ragged array of owned strings: a drop there would
    leave the derived-SNR row claiming an assumption-free budget.
    """
    plan = evaluate_plan(_plan_orbit_barycentric(), _plan_candidates())

    provenance = plan.candidates.radar_provenance.to_pylist()
    non_empty = [notes for notes in provenance if notes]
    assert len(non_empty) == 1, (
        f"exactly one candidate derives its SNR from the link budget, so "
        f"exactly one may carry notes; got {provenance}"
    )
    assert all(isinstance(n, str) and n.strip() for n in non_empty[0]), non_empty[0]


# ══════════════════════════════════════════════════════════════════
#  Photometric parameter covariance: the sigma_photo input slot
# ══════════════════════════════════════════════════════════════════


def _photometric_orbit(phot_cov: np.ndarray | None) -> CartesianOrbits:
    """:func:`_full_feature_orbit` with its photometric covariance
    replaced (or removed), and no state covariance, so ``mag_sigma``
    isolates the sigma_photo term."""
    orbits = _full_feature_orbit()
    coords = orbits.coordinates
    stripped = CartesianCoordinates.from_kwargs(
        epochs=coords.epochs,
        x=coords.x,
        y=coords.y,
        z=coords.z,
        vx=coords.vx,
        vy=coords.vy,
        vz=coords.vz,
        frame=coords.frame,
        origin=coords.origin,
    )
    return (
        orbits.set_column("coordinates", stripped)
        # Clear the packed joint too, so there is no state covariance at all
        # and ``mag_sigma`` isolates the sigma_photo term.
        .set_column("covariance", PackedJoints.from_joints([None]))
        .set_column(
            "photometric",
            PhotometricParams.from_kwargs(
                model=["hg"],
                h=[19.7],
                g=[0.15],
                covariance=[None if phot_cov is None else phot_cov.reshape(9).tolist()],
            ),
        )
    )


def _mag_sigma(orbits: CartesianOrbits) -> float:
    observers = Observers.from_code("500", Epochs.from_mjd([61030.5], scale="tdb"))
    eph = generate_ephemeris(orbits, observers).ephemeris
    assert len(eph) == 1
    return float(eph.mag_sigma.to_numpy(zero_copy_only=False)[0])


def test_phot_covariance_reaches_mag_sigma() -> None:
    """The exact oracle. V = H + 5*log10(r*Delta) + phi(alpha) gives
    dV/dH == 1 identically, so an orbit with a photometric covariance of
    diag(sigma_H^2, 0, 0) and NO state covariance must report
    mag_sigma == sigma_H to machine precision.

    FAILS on the pre-fix code with ``mag_sigma`` null: the covariance had
    no slot on ``EmpyreanOrbit`` and ``empyrean_orbit_photometric_params``
    built every ``PhotometricParams`` with ``covariance = None``.
    """
    sigma_h = 0.3
    got = _mag_sigma(_photometric_orbit(np.diag([sigma_h**2, 0.0, 0.0])))
    assert abs(got - sigma_h) <= 1e-12, (
        f"mag_sigma must equal sigma_H exactly when the state contributes "
        f"nothing; got {got} vs {sigma_h}"
    )


def test_no_phot_covariance_leaves_mag_sigma_absent() -> None:
    """Absence stays absence: with neither covariance there is no sigma to
    report, and the channel must not fabricate a zero."""
    got = _mag_sigma(_photometric_orbit(None))
    assert np.isnan(got), f"expected an absent mag_sigma, got {got}"


def test_phot_covariance_survives_a_parquet_round_trip() -> None:
    """The orbit-file write path carried NO photometry at all; the
    Python batch dict emitted none of the ``phot_*`` keys its own read
    direction consumed, and ``batch_to_orbits`` never called
    ``set_photometric_params``. This fails at both ends on the pre-fix
    code.
    """
    import tempfile

    phot_cov = np.array(
        [
            [0.09, -0.0135, 0.0],
            [-0.0135, 0.0025, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    orbits = _photometric_orbit(phot_cov)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "orbits.parquet")
        empyrean.io.write_orbits_parquet(path, orbits)
        back = empyrean.io.read_orbits_parquet(path)

    assert back.photometric is not None, "photometry must survive the file round trip"
    assert back.photometric.model.to_pylist()[0].lower() == "hg"
    assert abs(float(back.photometric.h.to_numpy(zero_copy_only=False)[0]) - 19.7) < 1e-12
    cov_back = back.photometric.covariance.to_pylist()[0]
    assert cov_back is not None, "the photometric 3x3 must survive the file round trip"
    np.testing.assert_allclose(np.asarray(cov_back).reshape(3, 3), phot_cov, atol=1e-15)


def test_a_null_h_writes_no_photometry_at_all() -> None:
    """A model tag with no absolute magnitude is not photometry, and must
    not become one on the way to disk.

    ``extract_photometry`` used to ``nan_to_num`` a null H to 0.0 while
    still resolving the model tag, so this row was written as HG with
    H = 0.0 mag, roughly 20 mag brighter than reality, a number the
    caller never supplied and that ``generate_ephemeris`` then predicts
    from. Before the write direction carried photometry at all the file
    simply held NULL; the fix restores that.
    """
    import tempfile

    orbits = _photometric_orbit(None).set_column(
        "photometric",
        PhotometricParams.from_kwargs(model=["hg"], h=[None], g=[0.15]),
    )

    from empyrean._convert import extract_photometry, orbits_to_orbit_batch_dict

    h, _, _, models, _, _ = extract_photometry(orbits)
    assert np.isnan(h[0]), "a null H stays NaN, never 0.0"
    assert models.tolist() == [0], "the model tag itself is still resolved"

    d = orbits_to_orbit_batch_dict(orbits)
    assert d["phot_system"] == [None], (
        "a row with no absolute magnitude must emit no phase function, a tag beside a "
        "fabricated H = 0 is what reached the file before"
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "orbits.parquet")
        empyrean.io.write_orbits_parquet(path, orbits)
        back = empyrean.io.read_orbits_parquet(path)

    if back.photometric is not None:
        assert back.photometric.model.to_pylist()[0] is None, "no photometry in, no photometry out"
        assert back.photometric.h.to_pylist()[0] is None, (
            "H = 0.0 must never be fabricated for a row that had none"
        )


def test_the_model_tag_keeps_its_documented_lowercase_spelling() -> None:
    """``PhotometricParams.model`` documents lowercase tags, and
    ``od.determine`` writes them. The batch-dict write direction emitted
    uppercase, so an Orbits -> file -> Orbits round trip silently
    rewrote the caller's spelling and any predicate written against the
    documented one matched zero rows afterwards.
    """
    import tempfile

    orbits = _photometric_orbit(None)
    assert orbits.photometric is not None
    assert orbits.photometric.model.to_pylist() == ["hg"]

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "orbits.parquet")
        empyrean.io.write_orbits_parquet(path, orbits)
        back = empyrean.io.read_orbits_parquet(path)

    assert back.photometric is not None
    assert back.photometric.model.to_pylist() == ["hg"], (
        "the round trip must return the caller's own spelling, not 'HG'"
    )


def test_an_asymmetric_photometric_covariance_is_refused_by_name() -> None:
    """The orbit file formats store only the six lower-triangle cells, so
    an asymmetric 3x3 comes back with its upper entry DROPPED (not
    mirrored) and sigma_V silently changes across a round trip. Refuse it
    where it enters instead.
    """
    from empyrean._convert import extract_photometry

    upper_only = np.zeros((3, 3))
    upper_only[0][0] = 0.09
    upper_only[1][1] = 0.0025
    upper_only[0][1] = -0.02  # and [1][0] left at zero

    orbits = _photometric_orbit(upper_only)
    with pytest.raises(ValueError, match="not symmetric"):
        extract_photometry(orbits)

    # The mirrored form is accepted, so this is about asymmetry and not
    # about off-diagonals in general.
    symmetric = upper_only.copy()
    symmetric[1][0] = symmetric[0][1]
    _, _, _, _, has_cov, cov = extract_photometry(_photometric_orbit(symmetric))
    assert bool(has_cov[0])
    np.testing.assert_allclose(cov[0], symmetric, atol=1e-15)


def test_a_covariance_with_no_photometry_to_attach_to_is_refused() -> None:
    """A photometric covariance on a row with no absolute magnitude (or
    no model tag) has nowhere to go: every downstream absence test is
    ``!h.is_finite()``, so the whole PhotometricParams, covariance
    included, is dropped at the engine boundary. The batch dict sent
    ``has_phot_covariance = True`` beside ``phot_system = None`` and the
    3x3 vanished between layers; refuse it by name instead.
    """
    from empyrean._convert import extract_photometry, orbits_to_orbit_batch_dict

    cov = np.diag([0.09, 0.0, 0.0])

    null_h = _photometric_orbit(cov).set_column(
        "photometric",
        PhotometricParams.from_kwargs(
            model=["hg"], h=[None], g=[0.15], covariance=[cov.reshape(9).tolist()]
        ),
    )
    with pytest.raises(ValueError, match="no absolute magnitude"):
        extract_photometry(null_h)
    with pytest.raises(ValueError, match="no absolute magnitude"):
        orbits_to_orbit_batch_dict(null_h)

    null_model = _photometric_orbit(cov).set_column(
        "photometric",
        PhotometricParams.from_kwargs(
            model=[None], h=[19.7], g=[0.15], covariance=[cov.reshape(9).tolist()]
        ),
    )
    with pytest.raises(ValueError, match="no phase-function model"):
        extract_photometry(null_model)

    # A null H with NO covariance stays the quiet, legitimate "no
    # photometry" path; this is about the covariance, not about null H.
    d = orbits_to_orbit_batch_dict(
        _photometric_orbit(None).set_column(
            "photometric",
            PhotometricParams.from_kwargs(model=["hg"], h=[None], g=[0.15]),
        )
    )
    assert d["phot_system"] == [None]
    assert not bool(np.asarray(d["has_phot_covariance"])[0])


def test_photometry_with_a_zero_absolute_magnitude_is_refused() -> None:
    """H = 0.0 is the C ABI's 'no absolute magnitude supplied' value (it
    is what memset(0) leaves on EmpyreanOrbit.h_mag, and
    EMPYREAN_PHASE_FUNCTION_HG is 0 too). Photometry attached with it
    would be dropped at the boundary, so say so here rather than letting
    it disappear between layers.
    """
    from empyrean._convert import extract_photometry

    orbits = _photometric_orbit(None).set_column(
        "photometric",
        PhotometricParams.from_kwargs(model=["hg"], h=[0.0], g=[0.15]),
    )
    with pytest.raises(ValueError, match="no absolute magnitude supplied"):
        extract_photometry(orbits)


def test_extract_photometry_reads_the_slope_slot_the_model_names() -> None:
    """``extract_photometry`` read the ``g`` column unconditionally, so an
    ``hg12`` orbit reached the engine with ``slope1 = 0.0`` and an
    ``hg1g2`` orbit lost G2, a silently wrong phase function, not the
    one the caller asked for.
    """
    from empyrean._convert import extract_photometry

    base = _photometric_orbit(None)

    hg12 = base.set_column(
        "photometric",
        PhotometricParams.from_kwargs(model=["hg12"], h=[19.7], g12=[0.42]),
    )
    _, slope1, slope2, models, _, _ = extract_photometry(hg12)
    assert models.tolist() == [2]
    assert slope1[0] == 0.42, "hg12 must send G12 in slot 1, not a zero-filled g"
    assert slope2[0] == 0.0

    hg1g2 = base.set_column(
        "photometric",
        PhotometricParams.from_kwargs(model=["hg1g2"], h=[19.7], g1=[0.31], g2=[0.17]),
    )
    _, slope1, slope2, models, _, _ = extract_photometry(hg1g2)
    assert models.tolist() == [1]
    assert slope1[0] == 0.31, "hg1g2 must send G1 in slot 1"
    assert slope2[0] == 0.17, "hg1g2 must send G2 in slot 2"

    hg = base.set_column(
        "photometric",
        PhotometricParams.from_kwargs(model=["hg"], h=[19.7], g=[0.15]),
    )
    _, slope1, slope2, models, _, _ = extract_photometry(hg)
    assert models.tolist() == [0]
    assert slope1[0] == 0.15
    assert slope2[0] == 0.0


def test_hg12_slope_changes_the_predicted_magnitude() -> None:
    """The slope-slot fix is load-bearing, not cosmetic: two ``hg12``
    orbits differing only in G12 must predict different magnitudes. Under
    the ``g``-only read both sent slope1 = 0.0 and the two predictions
    were identical.
    """
    base = _photometric_orbit(None)

    def mag(g12: float) -> float:
        orbits = base.set_column(
            "photometric",
            PhotometricParams.from_kwargs(model=["hg12"], h=[19.7], g12=[g12]),
        )
        observers = Observers.from_code("500", Epochs.from_mjd([61030.5], scale="tdb"))
        eph = generate_ephemeris(orbits, observers).ephemeris
        return float(eph.mag.to_numpy(zero_copy_only=False)[0])

    low, high = mag(0.1), mag(0.9)
    assert np.isfinite(low) and np.isfinite(high)
    assert abs(low - high) > 1e-6, (
        f"G12 must reach the engine: G12=0.1 gave {low}, G12=0.9 gave {high}"
    )
