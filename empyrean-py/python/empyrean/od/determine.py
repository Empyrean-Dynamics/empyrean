"""Orbit determination: read observations, determine orbits, evaluate, refine."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from typing import Any, TypeAlias

import numpy as np
import pyarrow as pa
import quivr as qv

from empyrean._convert import (
    _COORD_TYPE_MAP,
    AnyOrbits,
    _is_unset,
    _photometry_wire,
    coordinates_to_arrays,
    extract_joint_wire,
    extract_non_grav,
    extract_srp,
    int_to_frame,
    joint_from_result,
    naif_to_origin,
    state_covariance_from_joint,
)
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import (
    CartesianCovariance as _CartesianCovariance,
)
from empyrean.coordinates.covariance import _CovarianceTable
from empyrean.coordinates.epoch import Epochs
from empyrean.od.ades_observations import ADESObservations
from empyrean.od.fit_path import (
    NonGravModelSource,
    _build_ladder_merges,
    _build_non_grav_model_comparison,
    _build_truncation_escalation,
)
from empyrean.od.radar_observations import ADESRadarObservations
from empyrean.od.residuals import (
    AcceptabilityReport,
    FitSummary,
    ObservationResults,
    ResidualSummary,
    StationBiases,
)
from empyrean.od.result import (
    AlternateSolution,
    BandStat,
    CovarianceTrust,
    Delivery,
    DetermineFailure,
    DetermineResult,
    DetermineResults,
    EvaluateResult,
    GateRecord,
    NightlyScheme,
    NightlyScope,
    NightlyUsed,
    ODConfig,
    ODWarning,
    OrbitsTable,
    PhotometryModel,
    PhotometryResult,
    RejectionKind,
    SigmaPolicy,
    SolvedCovariance,
    SolveFor,
    StallDelivery,
    TrustGateEvent,
    WeightingUsed,
)
from empyrean.orbits.orbits import CartesianOrbits
from empyrean.orbits.photometry import PhotometricParams
from empyrean.orbits.thrust import ThrustParams
from empyrean.propagation.config import _FORCE_MODEL_TO_INT, ForceModelTier

# ``CartesianCovariance`` is built dynamically by ``_make_covariance_class``,
# whose declared return type is the bare ``type``; that loses the injected
# ``from_matrix`` / ``from_kwargs`` constructors. Re-bind it through
# ``type[_CovarianceTable]`` (the Protocol describing exactly that
# dynamically-injected surface) so those constructors type-check at the call
# sites below. The runtime object is unchanged.
CartesianCovariance: type[_CovarianceTable] = _CartesianCovariance

# Values crossing the FFI boundary arrive as an untyped dict keyed by name;
# every consumer here treats them positionally so the value type is open.
ResultDict: TypeAlias = dict[str, Any]

# Accepted value types for ``qv.Table.from_kwargs`` keyword arguments: a
# data source (pyarrow array, list, nested Table, or numpy array) or a
# scalar attribute value (int / float / str).
KwargValue: TypeAlias = pa.Array | list[Any] | qv.Table | np.ndarray | int | float | str


def _force_model_to_int(force_model: ForceModelTier | str | int) -> int:
    """Convert a force model to its integer code."""
    if isinstance(force_model, str):
        fm_int = _FORCE_MODEL_TO_INT.get(force_model.lower())
        if fm_int is None:
            raise ValueError(f"unknown force model: {force_model}")
        return fm_int
    elif isinstance(force_model, ForceModelTier):
        return _FORCE_MODEL_TO_INT[force_model]
    elif isinstance(force_model, int):
        return force_model
    else:
        raise TypeError(f"force_model must be ForceModelTier, str, or int, got {type(force_model)}")


def _obs_to_dict(observations: ADESObservations) -> dict[str, list[Any] | np.ndarray]:
    """Convert an :class:`ADESObservations` quivr table to the flat-dict
    shape consumed by the Rust ``_determine`` / ``_evaluate_single`` /
    ``_refine_single`` entry points.

    Carries the full ADES schema the C ABI's :c:type:`EmpyreanObservation`
    struct supports, perm_id / prov_id / trk_sub / stn / mode /
    obs_time / ra / dec / rms_ra / rms_dec / rms_corr / rms_time /
    prec_time / mag / rms_mag /
    band / ast_cat / sys / ctr / pos1-3.
    """

    def _f(col: pa.Array) -> np.ndarray:
        # quivr nullable Float64Column.to_numpy(zero_copy_only=False)
        # returns NaN for nulls already.
        return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)

    n_stars_list = observations.n_stars.to_pylist()
    n_stars_arr = np.asarray([v if v is not None else -1 for v in n_stars_list], dtype=np.int32)

    return {
        # ── Identification ──
        "perm_id": observations.perm_id.to_pylist(),
        "prov_id": observations.prov_id.to_pylist(),
        "trk_sub": observations.trk_sub.to_pylist(),
        "obs_id": observations.obs_id.to_pylist(),
        "obs_sub_id": observations.obs_sub_id.to_pylist(),
        "trk_id": observations.trk_id.to_pylist(),
        # ── Observer ──
        "stn": observations.stn.to_pylist(),
        "mode": observations.mode.to_pylist(),
        "prog": observations.prog.to_pylist(),
        # ── Observer location ──
        "sys": observations.sys.to_pylist(),
        "ctr": _f(observations.ctr),
        "pos1": _f(observations.pos1),
        "pos2": _f(observations.pos2),
        "pos3": _f(observations.pos3),
        # ── Astrometry ──
        "obs_time": observations.obs_time.to_pylist(),
        "ra": _f(observations.ra),
        "dec": _f(observations.dec),
        # ── Uncertainties ──
        "rms_ra": _f(observations.rms_ra),
        "rms_dec": _f(observations.rms_dec),
        "rms_corr": _f(observations.rms_corr),
        "rms_time": _f(observations.rms_time),
        "prec_time": _f(observations.prec_time),
        # ── Catalog ──
        "ast_cat": observations.ast_cat.to_pylist(),
        # ── Photometry ──
        "mag": _f(observations.mag),
        "rms_mag": _f(observations.rms_mag),
        "band": observations.band.to_pylist(),
        "phot_cat": observations.phot_cat.to_pylist(),
        "phot_ap": _f(observations.phot_ap),
        # ── Supplementary diagnostics ──
        "log_snr": _f(observations.log_snr),
        "seeing": _f(observations.seeing),
        "exp": _f(observations.exp),
        "rms_fit": _f(observations.rms_fit),
        "n_stars": n_stars_arr,
        "notes": observations.notes.to_pylist(),
        "remarks": observations.remarks.to_pylist(),
        # ── Archive and submission ──
        "trk_mpc": observations.trk_mpc.to_pylist(),
        "prec_ra": _f(observations.prec_ra),
        "prec_dec": _f(observations.prec_dec),
        "unc_time": _f(observations.unc_time),
        "reference": observations.reference.to_pylist(),
        "disc": observations.disc.to_pylist(),
        "sub_frm": observations.sub_frm.to_pylist(),
        "sub_fmt": observations.sub_fmt.to_pylist(),
        "deprecated": observations.deprecated.to_pylist(),
    }


def _radar_to_dict(radar: ADESRadarObservations) -> dict[str, list[Any] | np.ndarray]:
    """Convert an :class:`ADESRadarObservations` quivr table to the flat-
    dict shape consumed by the Rust ``_determine`` radar entry point.

    Mirrors :func:`_obs_to_dict`. All values are ADES-native (delay in
    **seconds**, ``rms_delay`` in **microseconds**, ``doppler`` /
    ``rms_doppler`` in **Hz**, ``frq`` in **MHz**), and no conversion is
    applied; the single SI normalization happens once downstream. The
    ``observable`` discriminator (``"delay"`` / ``"doppler"``) crosses the
    boundary explicitly so a 0.0-Hz Doppler is never mistaken for an
    absent one.
    """

    def _f(col: pa.Array) -> np.ndarray:
        # quivr nullable Float64Column.to_numpy(zero_copy_only=False)
        # returns NaN for nulls already; matches the Rust NaN-inactive
        # convention.
        return np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)

    # com: Option<bool> tri-state -> i8 with -1 = absent (never 0).
    com_list = radar.com.to_pylist()
    com_arr = np.asarray([1 if v else 0 if v is not None else -1 for v in com_list], dtype=np.int8)

    return {
        # ── Identification ──
        "perm_id": radar.perm_id.to_pylist(),
        "prov_id": radar.prov_id.to_pylist(),
        "trk_sub": radar.trk_sub.to_pylist(),
        # ── Bistatic geometry ──
        "trx": radar.trx.to_pylist(),
        "rcv": radar.rcv.to_pylist(),
        # ── Core measurement ──
        "obs_time": radar.obs_time.to_pylist(),
        "observable": radar.observable.to_pylist(),
        "delay": _f(radar.delay),
        "rms_delay": _f(radar.rms_delay),
        "doppler": _f(radar.doppler),
        "rms_doppler": _f(radar.rms_doppler),
        # ── Reduction metadata ──
        "frq": _f(radar.frq),
        "com": com_arr,
        "log_snr": _f(radar.log_snr),
        "remarks": radar.remarks.to_pylist(),
    }


def _orbits_to_dict(orbits: AnyOrbits) -> dict[str, Any]:
    """Convert an orbit table to a dict of arrays for the Rust boundary.

    Orbits must be in Cartesian representation. Returns arrays suitable
    for building ``Orbits<AU>`` on the Rust side.
    """
    coords = orbits.coordinates
    coord_type = type(coords)
    if coord_type not in _COORD_TYPE_MAP:
        raise TypeError(f"unsupported coordinate type: {coord_type}")

    (
        epochs_arr,
        elements_arr,
        covariances_arr,
        has_cov_arr,
        representations_arr,
        frames_arr,
        origins_arr,
    ) = coordinates_to_arrays(coords)

    orbit_ids = orbits.orbit_id.to_pylist()
    if orbits.object_id is not None:
        object_ids = [s if s else "" for s in orbits.object_id.to_pylist()]
    else:
        object_ids = [""] * len(orbits)

    # The seed orbit's Marsden force slot (coefficients, g(r) law, time delay)
    # and its radiation-pressure slot, so evaluate, refine and planning act on
    # the orbit's own force model.
    ng = extract_non_grav(orbits)
    has_srp, srp_amrat, srp_cr = extract_srp(orbits)

    out: dict[str, Any] = {
        "orbit_ids": orbit_ids,
        "object_ids": object_ids,
        "epochs": epochs_arr,
        "elements": elements_arr,
        "covariances": covariances_arr,
        "has_covariance": has_cov_arr,
        "representations": representations_arr,
        "frames": frames_arr,
        "origins": origins_arr,
        "a1s": ng.a1,
        "a2s": ng.a2,
        "a3s": ng.a3,
        "ng_alphas": ng.alpha,
        "ng_r0s": ng.r0,
        "ng_ms": ng.m,
        "ng_ns": ng.n,
        "ng_ks": ng.k,
        "non_grav_dts": ng.dt,
        "has_srp": has_srp,
        "srp_amrat": srp_amrat,
        "srp_cr": srp_cr,
        # The seed orbit's packed joint, when it carries one, so a fitted
        # orbit re-fed into evaluate / refine is conditioned on the joint
        # its fit produced rather than on the state block alone. No key
        # when it carries none.
        "covariance": extract_joint_wire(orbits),
    }
    # Photometry: the (phase function, H, slope1, slope2) quad plus its
    # optional 3x3, the same keys the batch orbits-table dict emits (one
    # `_photometry_wire`, not a second copy). This direction dropped them
    # entirely, so evaluate / refine / visibility fed the engine a
    # photometry-less orbit: apparent magnitude was always NaN and the
    # magnitude gate could never pass.
    out.update(_photometry_wire(orbits))
    return out


def _nullable_float(values: np.ndarray) -> pa.Array | np.ndarray:
    """Convert a numpy array to a pyarrow array with NaN -> null."""
    arr = np.asarray(values, dtype=np.float64)
    mask = np.isnan(arr)
    if mask.any():
        return pa.array(arr, type=pa.float64(), mask=mask)
    return arr


def _nullable_text(values: list[str | None]) -> pa.Array | list[str | None]:
    """Convert a list of strings to a column with empty -> null."""
    if not any(values):
        return pa.nulls(len(values), pa.large_string())
    return [s if s else None for s in values]


def _build_observation_results(result: ResultDict) -> ObservationResults:
    """Build ObservationResults from a Rust result dict.

    Mirrors the full ``EmpyreanObservationResult`` surface: every
    upstream field crosses the boundary, including obs_id (cross-match
    key), rejection diagnostics, influence stats, and AT/CT
    decomposition.
    """
    return ObservationResults.from_kwargs(
        # Identification
        obs_id=list(result["obs_ids"]),
        # Present on the batch determine path (one fit per object); null
        # for the single-object evaluate / refine paths.
        object_id=list(result.get("object_ids", [None] * len(result["obs_ids"]))),
        obs_code=list(result["obs_codes"]),
        ast_cat=list(result["ast_cats"]),
        # ADES observation times are UTC by definition; residuals come back
        # in that scale.
        epochs=Epochs.from_kwargs(mjd=np.asarray(result["obs_epochs"]), scale="tdb").to_scale(
            "utc"
        ),
        # Core residuals
        ra_residual=np.asarray(result["ra_residuals"]),
        dec_residual=np.asarray(result["dec_residuals"]),
        chi2=np.asarray(result["chi2s"]),
        dof=np.asarray(result["dofs"], dtype=np.int32),
        probability=np.asarray(result["probabilities"]),
        selected=np.asarray(result["selecteds"]),
        # Residual covariance
        residual_cov_ra=_nullable_float(np.asarray(result["residual_cov_ras"])),
        residual_cov_dec=_nullable_float(np.asarray(result["residual_cov_decs"])),
        residual_cov_corr=_nullable_float(np.asarray(result["residual_cov_corrs"])),
        # Rejection
        rejection_reason=list(result["rejection_reasons"]),
        rejection_criterion=_nullable_float(np.asarray(result["rejection_criterions"])),
        rejection_threshold=_nullable_float(np.asarray(result["rejection_thresholds"])),
        rejection_effective_threshold=_nullable_float(
            np.asarray(result["rejection_effective_thresholds"])
        ),
        rejection_information_loss=_nullable_float(
            np.asarray(result["rejection_information_losses"])
        ),
        # Influence
        cooks_distance=_nullable_float(np.asarray(result["cooks_distances"])),
        leverage=_nullable_float(np.asarray(result["leverages"])),
        fractional_information=_nullable_float(np.asarray(result["fractional_informations"])),
        # Along/cross-track
        along_track=_nullable_float(np.asarray(result["along_tracks"])),
        cross_track=_nullable_float(np.asarray(result["cross_tracks"])),
        along_track_error=_nullable_float(np.asarray(result["along_track_errors"])),
        cross_track_error=_nullable_float(np.asarray(result["cross_track_errors"])),
        track_position_angle_deg=_nullable_float(np.asarray(result["track_position_angles"])),
        influence_information_loss=_nullable_float(
            np.asarray(result["influence_information_losses"])
        ),
        along_cross_covariance_arcsec2=_nullable_float(
            np.asarray(result["along_cross_covariances"])
        ),
        # Radar residual block (null on optical rows)
        radar_kind=list(result["radar_kinds"]),
        radar_residual=_nullable_float(np.asarray(result["radar_residuals"])),
        radar_chi2=_nullable_float(np.asarray(result["radar_chi2s"])),
        radar_dof=result["radar_dofs"],
        radar_probability=_nullable_float(np.asarray(result["radar_probabilities"])),
        radar_variance=_nullable_float(np.asarray(result["radar_variances"])),
        noise_model=list(result["noise_models"]),
        noise_model_nu=_nullable_float(np.asarray(result["noise_model_nus"])),
        robust_weight=_nullable_float(np.asarray(result["robust_weights"])),
        sigma_ra_used_arcsec=_nullable_float(np.asarray(result["sigma_ra_used"])),
        sigma_dec_used_arcsec=_nullable_float(np.asarray(result["sigma_dec_used"])),
        sigma_eff_ra_arcsec=_nullable_float(np.asarray(result["sigma_eff_ra"])),
        sigma_eff_dec_arcsec=_nullable_float(np.asarray(result["sigma_eff_dec"])),
        sigma_source=list(result["sigma_sources"]),
        sigma_scale_applied=_nullable_float(np.asarray(result["sigma_scales"])),
        type_reading=list(result["type_readings"]),
        radar_minimal_detectable_bias=_nullable_float(
            np.asarray(result["radar_minimal_detectable_biases"])
        ),
        radar_set_statistic=_nullable_float(np.asarray(result["radar_set_statistics"])),
        not_debiased=list(result["not_debiased"]),
        rms_time_s=_nullable_float(np.asarray(result["rms_time_s"])),
        stamp_resolution_s=_nullable_float(np.asarray(result["stamp_resolution_s"])),
        sigma_ra_pre_timing_arcsec=_nullable_float(np.asarray(result["sigma_ra_pre_timing"])),
        sigma_dec_pre_timing_arcsec=_nullable_float(np.asarray(result["sigma_dec_pre_timing"])),
        sigma_radar_pre_timing=_nullable_float(np.asarray(result["sigma_radar_pre_timing"])),
    )


def _build_residual_summary(result: ResultDict, prefix: str = "") -> ResidualSummary:
    """Build ResidualSummary from a Rust result dict.

    Mirrors the full ``EmpyreanResidualSummary`` surface, including
    weighted RMS, mean / std, AT / CT RMS, and dof.
    """
    p = prefix
    return ResidualSummary(
        num_obs=int(result[f"{p}num_obs"]),
        num_selected=int(result[f"{p}num_selected"]),
        num_rejected=int(result[f"{p}num_rejected"]),
        chi2=float(result[f"{p}chi2"]),
        dof=int(result[f"{p}dof"]),
        reduced_chi2=float(result[f"{p}reduced_chi2"]),
        rms_ra_arcsec=float(result[f"{p}rms_ra"]),
        rms_dec_arcsec=float(result[f"{p}rms_dec"]),
        rms_combined_arcsec=float(result[f"{p}rms_combined"]),
        weighted_rms_ra=float(result[f"{p}weighted_rms_ra"]),
        weighted_rms_dec=float(result[f"{p}weighted_rms_dec"]),
        weighted_rms_combined=float(result[f"{p}weighted_rms_combined"]),
        mean_ra_arcsec=float(result[f"{p}mean_ra"]),
        mean_dec_arcsec=float(result[f"{p}mean_dec"]),
        std_ra_arcsec=float(result[f"{p}std_ra"]),
        std_dec_arcsec=float(result[f"{p}std_dec"]),
        rms_along_track_arcsec=float(result[f"{p}rms_along_track"]),
        rms_cross_track_arcsec=float(result[f"{p}rms_cross_track"]),
        optical_chi2=float(result[f"{p}optical_chi2"]),
        optical_dof=int(result[f"{p}optical_dof"]),
        optical_effective_dof=float(result[f"{p}optical_effective_dof"]),
        optical_reduced_chi2=float(result[f"{p}optical_reduced_chi2"]),
        optical_noise_dof=float(result[f"{p}optical_noise_dof"]),
        optical_noise_reduced_chi2=float(result[f"{p}optical_noise_reduced_chi2"]),
        radar_chi2=float(result[f"{p}radar_chi2"]),
        num_radar_selected=int(result[f"{p}num_radar_selected"]),
        num_radar_rejected=int(result[f"{p}num_radar_rejected"]),
        radar_effective_dof=float(result[f"{p}radar_effective_dof"]),
    )


def _build_acceptability_report(
    result: ResultDict, prefix: str = "acceptability_"
) -> AcceptabilityReport:
    """Build :class:`AcceptabilityReport` from a Rust result dict."""

    p = prefix
    return AcceptabilityReport(
        fit_acceptable=bool(result[f"{p}fit_acceptable"]),
        extrapolation_acceptable=bool(result[f"{p}extrapolation_acceptable"]),
        converged_ok=bool(result[f"{p}converged_ok"]),
        reduced_chi2_ok=bool(result[f"{p}reduced_chi2_ok"]),
        reduced_chi2_value=float(result[f"{p}reduced_chi2_value"]),
        reduced_chi2_threshold=float(result[f"{p}reduced_chi2_threshold"]),
        rms_ok=bool(result[f"{p}rms_ok"]),
        rms_value_arcsec=float(result[f"{p}rms_value_arcsec"]),
        rms_threshold_arcsec=float(result[f"{p}rms_threshold_arcsec"]),
        residual_isotropy_ok=bool(result[f"{p}residual_isotropy_ok"]),
        at_ct_ratio_value=float(result[f"{p}at_ct_ratio_value"]),
        at_ct_ratio_threshold=float(result[f"{p}at_ct_ratio_threshold"]),
        covariance_ok=bool(result[f"{p}covariance_ok"]),
        arc_coverage_ok=bool(result[f"{p}arc_coverage_ok"]),
        arc_days_value=float(result[f"{p}arc_days_value"]),
        arc_days_threshold=float(result[f"{p}arc_days_threshold"]),
        fractional_sigma_a_ok=bool(result[f"{p}fractional_sigma_a_ok"]),
        fractional_sigma_a_value=float(result[f"{p}fractional_sigma_a_value"]),
        fractional_sigma_a_threshold=float(result[f"{p}fractional_sigma_a_threshold"]),
        selection_fraction_ok=bool(result[f"{p}selection_fraction_ok"]),
        selection_fraction_value=float(result[f"{p}selection_fraction_value"]),
        selection_fraction_threshold=float(result[f"{p}selection_fraction_threshold"]),
        selected_arc_coverage_ok=bool(result[f"{p}selected_arc_coverage_ok"]),
        selected_arc_days_value=float(result[f"{p}selected_arc_days_value"]),
        selected_arc_fraction_value=float(result[f"{p}selected_arc_fraction_value"]),
        selected_arc_fraction_threshold=float(result[f"{p}selected_arc_fraction_threshold"]),
        trailing_gap_ok=bool(result[f"{p}trailing_gap_ok"]),
        trailing_gap_days_value=float(result[f"{p}trailing_gap_days_value"]),
        trailing_gap_threshold=float(result[f"{p}trailing_gap_threshold"]),
        # Absent key = no radar contributed; never coerce that to False.
        radar_fit_ok=result.get(f"{p}radar_fit_ok"),
        residuals_acceptable=bool(result[f"{p}residuals_acceptable"]),
        kept_coverage_ok=bool(result[f"{p}kept_coverage_ok"]),
        kept_coverage_value=float(result[f"{p}kept_coverage_value"]),
        kept_coverage_threshold=float(result[f"{p}kept_coverage_threshold"]),
    )


def _build_delivery(d: ResultDict) -> Delivery:
    """The delivery record from the binding's dict."""
    from empyrean.od.result import AutoRowBasis, PossibleDestruction
    from empyrean.orbits.joint import _KIND_BY_CODE

    if not d["transported"]:
        return Delivery(transported=False)
    code = int(d["kind"])
    try:
        kind = _KIND_BY_CODE[code]
    except KeyError:
        raise RuntimeError(
            f"engine returned an unknown transported covariance-kind code: {code}"
        ) from None
    basis = d.get("auto_basis")
    return Delivery(
        transported=True,
        kind=kind,
        auto_basis=AutoRowBasis._from_wire(basis) if basis is not None else None,
        possible_destructions=tuple(
            PossibleDestruction(
                body=str(p["body"]),
                encounter_epoch_mjd_tdb=float(p["encounter_epoch"]),
                destruction_probability=float(p["destruction_probability"]),
                destruction_probability_upper=float(p["destruction_probability_upper"]),
            )
            for p in d["possible_destructions"]
        ),
    )


def _state_covariance_kwargs(cov_cls: type[_CovarianceTable], orbit: AnyOrbits) -> dict[str, Any]:
    """The ``covariance=`` keyword for coordinates re-stated from ``orbit``.

    The state block of the orbit's packed joint, in the basis the joint is in;
    empty when the orbit carries no joint.
    """
    covariance = state_covariance_from_joint(cov_cls, orbit.covariance)
    return {} if covariance is None else {"covariance": covariance}


def _deliver_in_representation(
    orbit: CartesianOrbits,
    result: ResultDict,
    elements_key: str = "orbit_elements",
    epoch_key: str = "orbit_epoch",
) -> OrbitsTable:
    """The fitted orbit in the representation ``ODConfig.output_representation``
    asked for.

    The engine delivers the orbit and its joint covariance in one basis (the
    requested representation, the requested frame, angles in degrees). The
    Cartesian orbit built from the result's state snapshot is returned as is
    when that basis is Cartesian; for Keplerian and cometary output the same
    row (identity, joint, non-grav, SRP, photometry) is re-stated in the
    delivered elements, so the orbit and its covariance describe one basis.
    A spherical output is refused by name: an orbit cannot carry it.

    A cometary orbit is delivered in TDB, epoch and time of perihelion
    alike: the time of perihelion is a TDB quantity the engine returns, and
    UTC does not exist before 1960, where a perihelion passage can fall.
    The table's one time scale is therefore the engine's own, with no
    conversion between scales anywhere on the path.
    """
    from empyrean.coordinates.coordinates import CometaryCoordinates, KeplerianCoordinates
    from empyrean.coordinates.covariance import CometaryCovariance, KeplerianCovariance
    from empyrean.orbits.orbits import CometaryOrbits, KeplerianOrbits

    rep = result.get("orbit_representation", "cartesian")
    if rep == "cartesian":
        return orbit
    el = [float(v) for v in result[elements_key]]
    coords = orbit.coordinates
    carried = {
        "orbit_id": orbit.orbit_id,
        "object_id": orbit.object_id,
        "non_grav": orbit.non_grav,
        "covariance": orbit.covariance,
        "srp": orbit.srp,
        "photometric": orbit.photometric,
    }
    if rep == "keplerian":
        kc = KeplerianCoordinates.from_kwargs(
            epochs=coords.epochs,
            a=[el[0]],
            e=[el[1]],
            i=[el[2]],
            raan=[el[3]],
            ap=[el[4]],
            ma=[el[5]],
            frame=coords.frame,
            origin=coords.origin,
            **_state_covariance_kwargs(KeplerianCovariance, orbit),
        )
        return KeplerianOrbits.from_kwargs(coordinates=kc, **carried)
    if rep == "cometary":
        cc = CometaryCoordinates.from_kwargs(
            epochs=Epochs.from_kwargs(mjd=[float(result[epoch_key])], scale="tdb"),
            q=[el[0]],
            e=[el[1]],
            i=[el[2]],
            raan=[el[3]],
            ap=[el[4]],
            perihelion_epochs=Epochs.from_kwargs(mjd=[el[5]], scale="tdb"),
            frame=coords.frame,
            origin=coords.origin,
            **_state_covariance_kwargs(CometaryCovariance, orbit),
        )
        return CometaryOrbits.from_kwargs(coordinates=cc, **carried)
    raise ValueError(
        f"this fit was delivered in representation {rep!r}, which an orbit cannot carry "
        "(Cartesian, Keplerian and Cometary are the representations a fit is delivered in)"
    )


def _build_cartesian_orbits_single(result: ResultDict, prefix: str = "") -> CartesianOrbits:
    """Build CartesianOrbits (single orbit) from a Rust result dict."""

    p = prefix
    epoch = np.asarray([result[f"{p}epoch"]])
    x = np.asarray([result[f"{p}x"]])
    y = np.asarray([result[f"{p}y"]])
    z = np.asarray([result[f"{p}z"]])
    vx = np.asarray([result[f"{p}vx"]])
    vy = np.asarray([result[f"{p}vy"]])
    vz = np.asarray([result[f"{p}vz"]])
    frame = int_to_frame(int(result[f"{p}frame"]))
    origin = naif_to_origin(int(result[f"{p}origin"]))

    # The fitted covariance is the one packed joint (attached to the orbit
    # below via `joint_from_result`); the coordinates carry its derived
    # leading 6×6, the same matrix a propagated state's coordinates carry,
    # so every function that takes an orbit finds the covariance there.
    # `{p}covariance` is the joint wire, not a flat matrix.
    joint = joint_from_result(result, prefix=p)
    coord_kwargs: dict[str, KwargValue] = {
        # The fit is anchored to the observations, which are ADES UTC by
        # definition, so the fitted orbit's epoch follows that input-table
        # scale: the same scale the residuals already come back in (one
        # result, one scale). The engine returns TDB; convert to UTC.
        "epochs": Epochs.from_kwargs(mjd=epoch, scale="tdb").to_scale("utc"),
        "x": x,
        "y": y,
        "z": z,
        "vx": vx,
        "vy": vy,
        "vz": vz,
        "frame": frame.value if hasattr(frame, "value") else frame,
        "origin": [origin],
    }
    state_covariance = state_covariance_from_joint(CartesianCovariance, joint)
    if state_covariance is not None:
        coord_kwargs["covariance"] = state_covariance

    cart_coords = CartesianCoordinates.from_kwargs(
        validate=True, permit_nulls=False, **coord_kwargs
    )

    orbit_id = result.get(f"{p}orbit_id", "0")
    object_id = result.get(f"{p}object_id")
    object_id_list = [object_id if object_id else None]

    orbits_kwargs: dict[str, KwargValue] = {
        "orbit_id": [orbit_id],
        "object_id": object_id_list,
        "coordinates": cart_coords,
    }

    # The fit's packed joint, the single covariance home, carrying the
    # whole (6+P)x(6+P) matrix whose leading block is the 6x6 above. The
    # DT / AMRAT / non-grav priors all ride it, so a fitted orbit re-feeds
    # into evaluate / refine conditioned on the joint its fit produced.
    if joint is not None:
        orbits_kwargs["covariance"] = joint

    # Fitted **absolute** non-grav, so the returned orbit is re-feedable
    # into propagate / evaluate / refine / compute_b_planes without silently
    # dropping the force model. The Rust wrapper folds A1/A2/A3 + g(r) + dt
    # onto the result orbit; mirror that here.
    a1 = result.get(f"{p}a1")
    if a1 is not None:
        from empyrean.orbits.nongrav import NonGravParams

        alpha = result.get(f"{p}ng_alpha", 0.0)
        r0 = result.get(f"{p}ng_r0", 0.0)
        m = result.get(f"{p}ng_m", 0.0)
        n_exp = result.get(f"{p}ng_n", 0.0)
        k = result.get(f"{p}ng_k", 0.0)
        # All-zero g(r) exponents are the inverse-square asteroid default;
        # any non-zero value is an explicit Marsden-Sekanina g(r).
        is_inverse_square = alpha == 0.0 and r0 == 0.0 and m == 0.0 and n_exp == 0.0 and k == 0.0
        model = "inverse_square" if is_inverse_square else "marsden_sekanina"
        dt = result.get(f"{p}non_grav_dt")
        orbits_kwargs["non_grav"] = NonGravParams.from_kwargs(
            a1=[a1],
            a2=[result[f"{p}a2"]],
            a3=[result[f"{p}a3"]],
            model=[model],
            alpha=[alpha],
            r0=[r0],
            m=[m],
            n=[n_exp],
            k=[k],
            dt=[dt],
        )

    # Fitted / carried SRP slot: absolute AMRAT + fixed Cr. Independent of
    # the Marsden non-grav above (a State+AMRAT fit has no A1/A2/A3), so a
    # solved AMRAT orbit re-feeds its SRP slot into propagate / refine; the
    # AMRAT prior rides the packed joint.
    srp_amrat = result.get(f"{p}srp_amrat")
    if srp_amrat is not None:
        from empyrean.orbits.srp import SRPParams

        orbits_kwargs["srp"] = SRPParams.from_kwargs(
            amrat=[srp_amrat],
            cr=[result[f"{p}srp_cr"]],
        )

    return CartesianOrbits.from_kwargs(validate=True, permit_nulls=False, **orbits_kwargs)


def _radar_from_result(result: ResultDict) -> ADESRadarObservations:
    """Build an :class:`ADESRadarObservations` table from the nested
    ``"radar"`` dict surfaced by the Rust ``_read_ades`` entry point.

    The inactive value column is NaN per the Rust NaN-inactive
    convention; :func:`_nullable_float` maps those NaNs back to nulls so
    the quivr table reflects the ``observable`` discriminator rather than
    a magic sentinel.
    """
    radar = result.get("radar")
    if radar is None or len(radar["obs_time"]) == 0:
        return ADESRadarObservations.empty()

    def _str_list(key: str) -> list[str | None]:
        return [s if s else None for s in radar[key]]

    # com: i8 tri-state (-1 absent, 0 false, 1 true) -> Optional[bool].
    com_arr = np.asarray(radar["com"], dtype=np.int8)
    com_list = [None if v < 0 else bool(v) for v in com_arr]

    return ADESRadarObservations.from_kwargs(
        # ── Identification ──
        perm_id=_str_list("perm_id"),
        prov_id=_str_list("prov_id"),
        trk_sub=_str_list("trk_sub"),
        # ── Bistatic geometry ──
        trx=radar["trx"],
        rcv=radar["rcv"],
        # ── Core measurement ──
        obs_time=radar["obs_time"],
        observable=radar["observable"],
        delay=_nullable_float(np.asarray(radar["delay"])),
        rms_delay=_nullable_float(np.asarray(radar["rms_delay"])),
        doppler=_nullable_float(np.asarray(radar["doppler"])),
        rms_doppler=_nullable_float(np.asarray(radar["rms_doppler"])),
        # ── Reduction metadata ──
        frq=np.asarray(radar["frq"]),
        com=com_list,
        log_snr=_nullable_float(np.asarray(radar["log_snr"])),
        remarks=_str_list("remarks"),
    )


def read_ades(
    path_or_string: str | os.PathLike[str],
) -> tuple[ADESObservations, ADESRadarObservations]:
    """Read ADES PSV observations into optical + radar tables.

    Parameters
    ----------
    path_or_string : str | os.PathLike
        Either a filesystem path to an ADES PSV / MPC80 file, or the
        PSV / MPC80 content directly as a string. A `pathlib.Path`
        instance is always treated as a path; a plain `str` is treated
        as a path when it exists on disk and as content otherwise.

    Returns
    -------
    tuple[ADESObservations, ADESRadarObservations]
        ``(optical, radar)``. The radar table is empty when the file
        carries no ``<radar>`` block. ADES models radar as its own
        top-level table, so both are returned together; unpack the
        tuple, e.g. ``optical, radar = read_ades(path)``.
    """
    import os
    from pathlib import Path

    from empyrean._empyrean_rs import _read_ades

    # Path-vs-content detection: a `Path` is unambiguous; a `str` is a
    # path iff the file exists. Multi-line strings (the common shape
    # for inline PSV content) won't accidentally hit the filesystem
    # because no filename can contain a newline on POSIX or Windows.
    content: str
    if isinstance(path_or_string, Path) or (
        isinstance(path_or_string, str)
        and "\n" not in path_or_string
        and os.path.isfile(path_or_string)
    ):
        with open(path_or_string, encoding="utf-8") as f:
            content = f.read()
    else:
        content = str(path_or_string)

    try:
        result = _read_ades(content)
    except (RuntimeError, ValueError) as exc:
        # The engine names a path that is not there ("file not found: ...");
        # say it with the type a missing file has.
        if str(exc).startswith("file not found:"):
            raise FileNotFoundError(str(exc)) from exc
        raise

    radar = _radar_from_result(result)

    n = len(result["obs_time"])
    if n == 0:
        return ADESObservations.empty(), radar

    def _str_list(key: str) -> pa.Array | list[str | None]:
        return _nullable_text(result[key])

    n_stars_arr = np.asarray(result["n_stars"], dtype=np.int32)

    optical = ADESObservations.from_kwargs(
        # ── Identification ──
        perm_id=_str_list("perm_id"),
        prov_id=_str_list("prov_id"),
        trk_sub=_str_list("trk_sub"),
        obs_id=_str_list("obs_id"),
        obs_sub_id=_str_list("obs_sub_id"),
        trk_id=_str_list("trk_id"),
        # ── Observer ──
        stn=result["stn"],
        mode=_str_list("mode"),
        prog=_str_list("prog"),
        # ── Observer location ──
        sys=_str_list("sys"),
        ctr=_nullable_float(np.asarray(result["ctr"])),
        pos1=_nullable_float(np.asarray(result["pos1"])),
        pos2=_nullable_float(np.asarray(result["pos2"])),
        pos3=_nullable_float(np.asarray(result["pos3"])),
        # ── Astrometry ──
        obs_time=result["obs_time"],
        ra=np.asarray(result["ra"]),
        dec=np.asarray(result["dec"]),
        # ── Uncertainties ──
        rms_ra=_nullable_float(np.asarray(result["rms_ra"])),
        rms_dec=_nullable_float(np.asarray(result["rms_dec"])),
        rms_corr=_nullable_float(np.asarray(result["rms_corr"])),
        rms_time=_nullable_float(np.asarray(result["rms_time"])),
        prec_time=_nullable_float(np.asarray(result["prec_time"])),
        # ── Catalog ──
        ast_cat=_str_list("ast_cat"),
        # ── Photometry ──
        mag=_nullable_float(np.asarray(result["mag"])),
        rms_mag=_nullable_float(np.asarray(result["rms_mag"])),
        band=_str_list("band"),
        phot_cat=_str_list("phot_cat"),
        phot_ap=_nullable_float(np.asarray(result["phot_ap"])),
        # ── Supplementary diagnostics ──
        log_snr=_nullable_float(np.asarray(result["log_snr"])),
        seeing=_nullable_float(np.asarray(result["seeing"])),
        exp=_nullable_float(np.asarray(result["exp"])),
        rms_fit=_nullable_float(np.asarray(result["rms_fit"])),
        n_stars=pa.array(n_stars_arr, mask=n_stars_arr < 0),
        notes=_str_list("notes"),
        remarks=_str_list("remarks"),
        trk_mpc=_str_list("trk_mpc"),
        prec_ra=_nullable_float(np.asarray(result["prec_ra"])),
        prec_dec=_nullable_float(np.asarray(result["prec_dec"])),
        unc_time=_nullable_float(np.asarray(result["unc_time"])),
        reference=_str_list("reference"),
        disc=_str_list("disc"),
        sub_frm=_str_list("sub_frm"),
        sub_fmt=_str_list("sub_fmt"),
        deprecated=_str_list("deprecated"),
    )

    return optical, radar


def _checked_thrust(value: object, what: str) -> ThrustParams:
    """``value`` as a :class:`~empyrean.ThrustParams`, or a :class:`TypeError`
    naming ``what`` and the type it was given."""
    if not isinstance(value, ThrustParams):
        raise TypeError(
            f"{what} must be a ThrustParams (the burn record: arcs, dv_corrections, "
            f"dv_frame); got {type(value).__name__}"
        )
    return value


def _seeded_thrust(
    observations: ADESObservations,
    initial_orbits: Mapping[str, AnyOrbits] | None,
    thrust_arcs: Mapping[str, ThrustParams] | None,
) -> dict[str, ThrustParams]:
    """The burn records of a :func:`determine` call, keyed as ``initial_orbits``.

    A burn record belongs to a seed orbit: the fit starts from the seed and
    flies the record. A key with no seed orbit, a seed whose key pairs with no
    observation group (so no fit would fly its record), and a value that is
    not a :class:`~empyrean.ThrustParams` are each refused by name, never
    dropped.
    """
    if thrust_arcs is None:
        return {}
    if not isinstance(thrust_arcs, Mapping):
        raise TypeError(
            "thrust_arcs of determine must be a dict of ThrustParams keyed as initial_orbits "
            f"(one burn record per seed orbit); got {type(thrust_arcs).__name__}"
        )
    seeds = initial_orbits or {}
    paired = set(_seed_labels(observations, list(seeds)).values()) if seeds else set()
    out: dict[str, ThrustParams] = {}
    for key, record in thrust_arcs.items():
        record = _checked_thrust(record, f"thrust_arcs[{key!r}]")
        if key not in seeds:
            raise ValueError(
                f"thrust_arcs[{key!r}] has no seed orbit: a burn is fitted from a seed orbit, "
                f"so give initial_orbits[{key!r}] (initial_orbits keys: {sorted(seeds)})"
            )
        if key not in paired:
            raise ValueError(
                f"thrust_arcs[{key!r}] belongs to a seed orbit that no observation group pairs "
                f"with (seeds pair with the observation groups in order of first appearance), "
                f"so no fit would fly its burn record"
            )
        out[key] = record
    return out


def _fit_thrust(result: ResultDict, seed: ThrustParams | None) -> ThrustParams | None:
    """The burn record of a delivered fit: the seed record's arcs with the
    corrections the fit returns, in the frame it names. ``None`` when the fit
    carried no record."""
    if seed is None:
        return None
    corrections = [(float(v[0]), float(v[1]), float(v[2])) for v in result["orbit_dv_corrections"]]
    return ThrustParams(
        arcs=list(seed.arcs),
        dv_corrections=corrections,
        dv_frame=result.get("dv_frame") or seed.dv_frame,
    )


def determine(
    observations: ADESObservations,
    initial_orbits: dict[str, CartesianOrbits] | None = None,
    *,
    radar: ADESRadarObservations | None = None,
    config: ODConfig | None = None,
    thrust_arcs: Mapping[str, ThrustParams] | None = None,
    _builtsystem: Any = None,
) -> DetermineResults:
    """Run the full orbit determination pipeline (IOD + DC) over every
    object in ``observations``.

    The observations are grouped by ADES object identifier (``permID``,
    else ``provID``, else ``trkSub``) and each group is fitted
    independently, so one call determines a whole batch. Fitting a single
    object is the one-entry case of the same call, not a separate one.

    Parameters
    ----------
    observations : ADESObservations
        ADES optical observations. May cover any number of objects.
    initial_orbits : dict[str, CartesianOrbits], optional
        Map of object ID to initial seed orbit. When provided, IOD is
        skipped for that object and the seed becomes the DC starting
        point. Seeds matching no observation group are reported in
        :attr:`DetermineResults.unmatched_orbit_ids` rather than dropped.
    radar : ADESRadarObservations, optional
        ADES radar (delay / Doppler) observations, as returned alongside
        the optical table by :func:`read_ades`. Grouped by the same
        identifier and folded into each object's fit. When omitted or
        empty, the fits are optical-only.
    config : ODConfig, optional
        Pipeline configuration. Default: ``ODConfig()``.
    thrust_arcs : dict[str, ThrustParams], optional
        The burn record of each seeded object, keyed as ``initial_orbits``
        (the spacecraft's thrust arcs, with the corrections and the frame
        they are stated in). The fit flies each record from its seed and
        solves or considers the segments ``config.solve_for_flags`` names;
        a burn's prior rides the seed's packed joint (its thrust axes). A key
        with no seed orbit, a seed that pairs with no observation group, and a
        value that is not a :class:`~empyrean.ThrustParams` are refused by
        name. :attr:`DetermineResult.thrust` is the record the fit delivers.
        A seeded burn fit reads the seed's declared burn variances as its prior
        under ``ODConfig(seed_prior="parameters")`` only.

    Returns
    -------
    DetermineResults
        ``.orbits`` (one row per delivered object), ``.summary`` (one row
        per **input** object, delivered or failed), ``.residuals`` (every
        delivered fit's rows, tagged with ``object_id``), and
        ``.failures``. Index by object identifier for the full
        single-object :class:`DetermineResult`; call
        :meth:`DetermineResults.single` for the one-object case.

    Notes
    -----
    An object whose fit fails does not abort the batch and does not
    disappear: it gets a ``.summary`` row with ``status="failed"``, NaN
    measurements, and the reason in ``error``.
    """
    from empyrean._empyrean_rs import _determine

    if config is None:
        config = ODConfig()

    obs_dict = _obs_to_dict(observations)
    radar_dict = _radar_to_dict(radar) if radar is not None and len(radar) > 0 else None

    thrusts = _seeded_thrust(observations, initial_orbits, thrust_arcs)
    initial_orbits_dict = None
    if initial_orbits is not None:
        initial_orbits_dict = {}
        for oid, orbit in initial_orbits.items():
            initial_orbits_dict[oid] = _orbits_to_dict(orbit)
            if oid in thrusts:
                initial_orbits_dict[oid]["thrust"] = thrusts[oid]

    batch = _determine(
        obs_dict,
        config._to_wire_dict(),
        initial_orbits_dict,
        radar_dict,
        _builtsystem,
    )
    seed_labels = _seed_labels(observations, list(initial_orbits)) if initial_orbits else {}
    seed_identities = (
        {group: _seed_identity(key, initial_orbits[key]) for group, key in seed_labels.items()}
        if initial_orbits
        else {}
    )
    seeds: dict[str, AnyOrbits] = (
        {group: initial_orbits[key] for group, key in seed_labels.items()} if initial_orbits else {}
    )
    seed_thrust = {group: thrusts[key] for group, key in seed_labels.items() if key in thrusts}
    return _build_determine_results(batch, seed_labels, seed_identities, seeds, seed_thrust)


def _build_determine_results(
    batch: ResultDict,
    seed_labels: dict[str, str] | None = None,
    seed_identities: dict[str, tuple[str, str]] | None = None,
    seeds: Mapping[str, AnyOrbits] | None = None,
    seed_thrust: Mapping[str, ThrustParams] | None = None,
) -> DetermineResults:
    """Assemble :class:`DetermineResults` from the Rust batch dict.

    Every entry becomes a summary row; delivered entries additionally
    contribute an orbit row and their residual rows. Nothing is dropped
    on the way across: a failed object is a row, not an absence.

    ``seed_labels`` maps an ADES group id to the ``initial_orbits`` key
    that seeded it (see :func:`_seed_labels`); a seeded fit is delivered
    under that key rather than the ADES designation the engine returns.
    The batch is still *indexed* by the ADES id; the relabelling applies
    to the fitted orbit's own identity, which is what flows downstream.

    ``seed_identities`` maps the same ADES group id to the ``(orbit_id,
    object_id)`` the seeded fit is delivered under: the seed orbit's own
    ids, and the seed key for either the seed leaves empty. A fit with no
    entry takes its ADES id for both, since no orbit was handed in.
    """
    seed_labels = seed_labels or {}
    seed_identities = seed_identities or {}
    seeds = seeds or {}
    seed_thrust = seed_thrust or {}
    results: dict[str, DetermineResult] = {}
    failures: dict[str, DetermineFailure] = {}
    summary_rows: list[dict[str, Any]] = []
    orbit_tables: list[OrbitsTable] = []
    residual_tables: list[ObservationResults] = []

    for entry in batch["objects"]:
        object_id = str(entry["object_id"])
        if entry.get("delivered"):
            # The C ABI leaves the fitted orbit's identity empty. A seeded
            # fit takes the caller's seed key; otherwise the batch key (the
            # ADES designation) is the real one. Re-attach before building.
            label = seed_labels.get(object_id, object_id)
            _inject_identity(entry, *seed_identities.get(object_id, (label, label)))
            fit = _build_determine_result(entry, seeds.get(object_id), seed_thrust.get(object_id))
            results[object_id] = fit
            orbit_tables.append(fit.orbit)
            residual_tables.append(fit.observations)
            summary_rows.append(_summary_row_delivered(object_id, fit))
        else:
            failure = DetermineFailure(
                object_id=object_id,
                message=str(entry.get("error", "")),
                kind=str(entry.get("error_kind", "unknown")),
                iod_error=entry.get("iod_error"),
                od_detail=entry.get("od_detail"),
                category=entry.get("category"),
            )
            failures[object_id] = failure
            summary_rows.append(_summary_row_failed(object_id, failure))

    orbits = qv.concatenate(orbit_tables) if orbit_tables else CartesianOrbits.empty()
    residuals = qv.concatenate(residual_tables) if residual_tables else ObservationResults.empty()
    return DetermineResults(
        orbits=orbits,
        summary=_fit_summary_table(summary_rows),
        residuals=residuals,
        failures=failures,
        unmatched_orbit_ids=list(batch.get("unmatched_orbit_ids", [])),
        _results=results,
    )


def _summary_row_delivered(object_id: str, fit: DetermineResult) -> dict[str, Any]:
    """The :class:`FitSummary` row for an object that produced an orbit."""
    a = fit.acceptability
    return {
        "object_id": object_id,
        "status": "delivered",
        "converged": fit.converged,
        "iterations": fit.iterations,
        "n_obs": fit.summary.num_obs,
        "n_selected": fit.summary.num_selected,
        "rms_ra_arcsec": fit.summary.rms_ra_arcsec,
        "rms_dec_arcsec": fit.summary.rms_dec_arcsec,
        "reduced_chi2": fit.summary.reduced_chi2,
        "fit_acceptable": a.fit_acceptable,
        "extrapolation_acceptable": a.extrapolation_acceptable,
        "selection_fraction_ok": a.selection_fraction_ok,
        "selection_fraction": a.selection_fraction_value,
        "selection_fraction_threshold": a.selection_fraction_threshold,
        "selected_arc_coverage_ok": a.selected_arc_coverage_ok,
        "selected_arc_days": a.selected_arc_days_value,
        "selected_arc_fraction": a.selected_arc_fraction_value,
        "selected_arc_fraction_threshold": a.selected_arc_fraction_threshold,
        "trailing_gap_ok": a.trailing_gap_ok,
        "trailing_gap_days": a.trailing_gap_days_value,
        "trailing_gap_threshold_days": a.trailing_gap_threshold,
        "fractional_sigma_a_ok": a.fractional_sigma_a_ok,
        "fractional_sigma_a": a.fractional_sigma_a_value,
        "fractional_sigma_a_threshold": a.fractional_sigma_a_threshold,
        # A state-only fit reports no tagged solved covariance; its
        # solved width is the 6-element state.
        "solve_for_width": (
            fit.solved_covariance.width if fit.solved_covariance is not None else 6
        ),
        "error": None,
        "n_warnings": len(fit.od_warnings),
        "warnings": ("; ".join(w.message for w in fit.od_warnings) if fit.od_warnings else None),
        "n_alternate_solutions": (
            len(fit.alternate_solutions) if fit.alternate_solutions is not None else None
        ),
        "non_grav_significance_test": (
            fit.non_grav_significance.test.value if fit.non_grav_significance is not None else None
        ),
        "non_grav_significance_statistic": (
            fit.non_grav_significance.statistic if fit.non_grav_significance is not None else None
        ),
        "non_grav_significance_critical": (
            fit.non_grav_significance.critical if fit.non_grav_significance is not None else None
        ),
        "prior_outcome": fit.prior_outcome.value,
        "rejection_schedule": fit.rejection_schedule.kind,
        "n_geodesic_declines": fit.geodesic_declines.count,
        "n_nuisance_columns": (
            len(fit.nuisance_covariance.columns) if fit.nuisance_covariance is not None else 0
        ),
        "n_tt_minus_ut1_offsets": len(fit.tt_minus_ut1_offsets),
        "residuals_acceptable": a.residuals_acceptable,
        "kept_coverage_ok": a.kept_coverage_ok,
        "kept_coverage": a.kept_coverage_value,
        "kept_coverage_threshold": a.kept_coverage_threshold,
        "non_grav_capture": (
            fit.non_grav_selection.capture.kind if fit.non_grav_selection is not None else None
        ),
        "non_grav_delivered_model": (
            fit.non_grav_selection.delivered.kind if fit.non_grav_selection is not None else None
        ),
        "cr_area_to_mass": fit.cr_area_to_mass.value if fit.cr_area_to_mass is not None else None,
        "cr_area_to_mass_sigma": (
            fit.cr_area_to_mass.sigma if fit.cr_area_to_mass is not None else None
        ),
        **_weighting_summary_columns(fit),
        **_path_summary_columns(fit),
    }


def _json_text(value: Any) -> str:
    """A value as the compact JSON text the ``fit_summary`` files carry."""
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _finite_or_none(v: float | None) -> float | None:
    """A float as JSON carries it: ``None`` when it is not finite."""
    return v if v is not None and math.isfinite(v) else None


def _path_summary_columns(fit: DetermineResult) -> dict[str, Any]:
    """The fit-summary columns that state the path a delivered fit took: the
    law's source and comparison, the rescues, the ladder merges, the
    arc-truncation record and the other law's fit. The same text the CLI's
    ``fit_summary`` files carry."""
    cmp = fit.non_grav_model_comparison
    tr = fit.truncation_escalation
    alt = fit.alternate_law_fit
    return {
        "non_grav_model_source": (
            fit.non_grav_model_source.value if fit.non_grav_model_source is not None else None
        ),
        "non_grav_model_comparison": cmp.verdict.value if cmp is not None else None,
        "non_grav_model_comparison_detail": (
            _json_text(
                {
                    "verdict": cmp.verdict.value,
                    "summed_scaled_difference": _finite_or_none(cmp.summed_scaled_difference),
                    "threshold": _finite_or_none(cmp.threshold),
                    "reason": cmp.reason,
                    "not_delivered": cmp.not_delivered,
                    "families": [
                        {
                            "family": f.family.value,
                            "inverse_square_chi2": _finite_or_none(f.inverse_square_chi2),
                            "water_ice_chi2": _finite_or_none(f.water_ice_chi2),
                            "row_count": f.row_count,
                            "inverse_square_accepted": f.inverse_square_accepted,
                            "water_ice_accepted": f.water_ice_accepted,
                            "c_hat": _finite_or_none(f.c_hat),
                            "scaled_difference": _finite_or_none(f.scaled_difference),
                        }
                        for f in cmp.families
                    ],
                }
            )
            if cmp is not None
            else None
        ),
        "gn_rescues": fit.gn_rescues,
        "n_ladder_merges": len(fit.ladder_merges),
        "ladder_merges": _json_text(
            [
                {
                    "merged_group": m.merged_group,
                    "kind": m.kind.value,
                    "undetermined_rows": m.undetermined_rows,
                    "width": m.width,
                    "rank": m.rank,
                    "smallest_eigenvalue": _finite_or_none(m.smallest_eigenvalue),
                    "cut": _finite_or_none(m.cut),
                    "null_direction": [_finite_or_none(v) for v in m.null_direction],
                    "after_rejection_pass": m.after_rejection_pass,
                }
                for m in fit.ladder_merges
            ]
        ),
        "truncation_escalation": tr.outcome.value if tr is not None else None,
        "truncation_escalation_detail": (
            _json_text(
                {
                    "structural_rows": tr.structural_rows,
                    "n_obs": tr.n_obs,
                    "structural_fraction": _finite_or_none(tr.structural_fraction),
                    "structural_fraction_threshold": _finite_or_none(
                        tr.structural_fraction_threshold
                    ),
                    "min_structural_rows": tr.min_structural_rows,
                    "fit_acceptable_before": tr.fit_acceptable_before,
                    "triggered": tr.triggered,
                    "outcome": tr.outcome.value,
                    "structural_fraction_after": _finite_or_none(tr.structural_fraction_after),
                    "message": tr.message,
                }
            )
            if tr is not None
            else None
        ),
        "alternate_law_fit": (
            _json_text(
                {
                    "converged": alt.converged,
                    "iterations": alt.iterations,
                    "n_obs": alt.summary.num_obs,
                    "n_selected": alt.summary.num_selected,
                    "reduced_chi2": _finite_or_none(alt.summary.reduced_chi2),
                    "rms_ra_arcsec": _finite_or_none(alt.summary.rms_ra_arcsec),
                    "rms_dec_arcsec": _finite_or_none(alt.summary.rms_dec_arcsec),
                    "fit_acceptable": alt.acceptability.fit_acceptable,
                }
            )
            if alt is not None
            else None
        ),
    }


def _weighting_summary_columns(fit: DetermineResult) -> dict[str, Any]:
    """The fit-summary columns that state which weighting and rejection a
    delivered fit used, read from the fit's own record."""
    used = fit.weighting_used
    if used is None or fit.rejection_kind is None:
        raise ValueError(
            "the fit carries no record of the weighting and rejection it used; "
            "the engine delivers one with every fit"
        )
    nightly = used.nightly
    return {
        "weighting_table": used.table,
        "sigma_policy": used.sigma_policy.value,
        "nightly_scheme": nightly.scheme.value if nightly is not None else None,
        "nightly_scope": nightly.scope.value if nightly is not None else None,
        "nightly_gap_days": nightly.max_gap_days if nightly is not None else None,
        "rejection": fit.rejection_kind.value if fit.rejection_enabled else "off",
    }


def _summary_row_failed(object_id: str, failure: DetermineFailure) -> dict[str, Any]:
    """The :class:`FitSummary` row for an object that produced no orbit.

    Every measurement is NaN rather than 0.0: a failed fit has no RMS and
    no gate values, and a zero would read as a value at the floor.
    """
    row: dict[str, Any] = {
        "object_id": object_id,
        "status": "failed",
        "converged": False,
        "iterations": 0,
        "n_obs": 0,
        "n_selected": 0,
        "solve_for_width": 0,
        "error": failure.message,
        "n_warnings": None,
        "warnings": None,
        "n_alternate_solutions": None,
        "non_grav_significance_test": None,
        "non_grav_significance_statistic": None,
        "non_grav_significance_critical": None,
        "prior_outcome": None,
        "rejection_schedule": None,
        "n_geodesic_declines": None,
        "n_nuisance_columns": None,
        "n_tt_minus_ut1_offsets": None,
        "residuals_acceptable": False,
        "kept_coverage_ok": False,
        "kept_coverage": np.nan,
        "kept_coverage_threshold": np.nan,
        "non_grav_capture": None,
        "non_grav_delivered_model": None,
        "cr_area_to_mass": None,
        "cr_area_to_mass_sigma": None,
        "weighting_table": None,
        "sigma_policy": None,
        "nightly_scheme": None,
        "nightly_scope": None,
        "nightly_gap_days": None,
        "rejection": None,
        "non_grav_model_source": None,
        "non_grav_model_comparison": None,
        "non_grav_model_comparison_detail": None,
        "gn_rescues": None,
        "n_ladder_merges": None,
        "ladder_merges": None,
        "truncation_escalation": None,
        "truncation_escalation_detail": None,
        "alternate_law_fit": None,
    }
    for key in (
        "rms_ra_arcsec",
        "rms_dec_arcsec",
        "reduced_chi2",
        "selection_fraction",
        "selection_fraction_threshold",
        "selected_arc_days",
        "selected_arc_fraction",
        "selected_arc_fraction_threshold",
        "trailing_gap_days",
        "trailing_gap_threshold_days",
        "fractional_sigma_a",
        "fractional_sigma_a_threshold",
    ):
        row[key] = np.nan
    for key in (
        "fit_acceptable",
        "extrapolation_acceptable",
        "selection_fraction_ok",
        "selected_arc_coverage_ok",
        "trailing_gap_ok",
        "fractional_sigma_a_ok",
    ):
        row[key] = False
    return row


def _fit_summary_table(rows: list[dict[str, Any]]) -> FitSummary:
    """Column-orient the summary rows into the quivr table."""
    if not rows:
        return FitSummary.empty()
    columns: dict[str, Any] = {name: [row[name] for row in rows] for name in rows[0]}
    for name in ("iterations", "n_obs", "n_selected", "solve_for_width"):
        columns[name] = np.asarray(columns[name], dtype=np.int32)
    for name in (
        "n_warnings",
        "n_alternate_solutions",
        "n_geodesic_declines",
        "n_nuisance_columns",
        "n_tt_minus_ut1_offsets",
        "gn_rescues",
        "n_ladder_merges",
    ):
        columns[name] = pa.array(columns[name], type=pa.int64())
    for name in (
        "non_grav_significance_statistic",
        "non_grav_significance_critical",
        "cr_area_to_mass",
        "cr_area_to_mass_sigma",
        "nightly_gap_days",
    ):
        columns[name] = pa.array(columns[name], type=pa.float64())
    for name in (
        "non_grav_significance_test",
        "prior_outcome",
        "rejection_schedule",
        "non_grav_capture",
        "non_grav_delivered_model",
        "weighting_table",
        "sigma_policy",
        "nightly_scheme",
        "nightly_scope",
        "rejection",
        "non_grav_model_source",
        "non_grav_model_comparison",
        "non_grav_model_comparison_detail",
        "ladder_merges",
        "truncation_escalation",
        "truncation_escalation_detail",
        "alternate_law_fit",
    ):
        columns[name] = pa.array(columns[name], type=pa.large_string())
    return FitSummary.from_kwargs(**columns)


def evaluate(
    orbit: AnyOrbits,
    observations: ADESObservations,
    *,
    radar: ADESRadarObservations | None = None,
    config: ODConfig | None = None,
    thrust_arcs: ThrustParams | None = None,
    _builtsystem: Any = None,
) -> EvaluateResult:
    """Evaluate residuals for an orbit against observations.

    Propagates the orbit to each observation epoch and computes
    residuals. No fitting is performed.

    Parameters
    ----------
    orbit : CartesianOrbits
        Single orbit (must contain exactly one entry). Parameter name
        is singular to match the Rust wrapper's `Context::evaluate`;
        the type is a quivr table because Python orbits are always
        table-shaped, but only the first row is used.
    observations : ADESObservations
        ADES optical observations.
    radar : ADESRadarObservations, optional
        ADES radar (delay / Doppler) rows of the orbit's own object, fitted
        or evaluated with the optical rows, as :func:`determine` takes them.
        Radar rows with no optical row, and a row of another object than the
        orbit's, are refused by name. Every radar result (row residual,
        influence, test and minimal detectable bias, the joint summary, the
        warnings and the radar acceptability numbers) is in the result.
    config : ODConfig, optional
        Configuration. Defaults to :class:`ODConfig` defaults
        (Standard force model, etc.).
    thrust_arcs : ThrustParams, optional
        The orbit's burn record (arcs, corrections, ``dv_frame``). The orbit
        is flown with its burns when it is evaluated: an orbit that solved a
        burn is evaluated with the record its fit delivered
        (:attr:`DetermineResult.thrust`). A value that is not a
        :class:`~empyrean.ThrustParams` is refused by name.

    Returns
    -------
    EvaluateResult
    """
    from empyrean._empyrean_rs import _evaluate_single

    if config is None:
        config = ODConfig()

    orbit_dict = _orbits_to_dict(orbit)
    if thrust_arcs is not None:
        orbit_dict["thrust"] = _checked_thrust(thrust_arcs, "thrust_arcs of evaluate")
    obs_dict = _obs_to_dict(observations)
    radar_dict = _radar_to_dict(radar) if radar is not None and len(radar) > 0 else None
    result = _evaluate_single(
        orbit_dict, obs_dict, config._to_wire_dict(), radar_dict, _builtsystem
    )

    obs_results = _build_observation_results(result)
    summary = _build_residual_summary(result, prefix="summary_")

    return EvaluateResult(
        observations=obs_results,
        summary=summary,
        od_warnings=[ODWarning(**w) for w in result["od_warnings"]],
        not_debiased=_build_not_debiased(result["not_debiased_counts"]),
    )


def refine(
    orbit: AnyOrbits,
    observations: ADESObservations,
    *,
    radar: ADESRadarObservations | None = None,
    config: ODConfig | None = None,
    thrust_arcs: ThrustParams | None = None,
    _builtsystem: Any = None,
) -> DetermineResult:
    """Refine an orbit with new observations using a Bayesian prior.

    The orbit must carry a covariance matrix; the seed orbit's
    covariance is always used as the prior constraint by the underlying
    ``empyrean_refine`` C ABI entry point. (Unlike ``determine``, there
    is no opt-out, calling ``refine`` IS the prior-based path.)

    A default ``refine`` solves the state only. An orbit that declares a
    covariance on a non-gravitational parameter (A1, A2, A3, DT, AMRAT or a
    burn), as a fit that solved one does, is refused by name until
    ``config`` names each of them solved or considered.

    Parameters
    ----------
    orbit : CartesianOrbits
        Single orbit with covariance (must contain exactly one entry).
        Parameter name is singular to match the Rust wrapper's
        `Context::refine`; the type is a quivr table because Python
        orbits are always table-shaped, but only the first row is used.
    observations : ADESObservations
        ADES optical observations.
    radar : ADESRadarObservations, optional
        ADES radar (delay / Doppler) rows of the orbit's own object, fitted
        or evaluated with the optical rows, as :func:`determine` takes them.
        Radar rows with no optical row, and a row of another object than the
        orbit's, are refused by name. Every radar result (row residual,
        influence, test and minimal detectable bias, the joint summary, the
        warnings and the radar acceptability numbers) is in the result.
    config : ODConfig, optional
        Configuration. Defaults to :class:`ODConfig` defaults.
    thrust_arcs : ThrustParams, optional
        The orbit's burn record (arcs, corrections, ``dv_frame``). The fit
        flies it from the orbit and solves or considers the segments
        ``config.solve_for_flags`` names; a burn's prior rides the orbit's
        packed joint (its thrust axes). :attr:`DetermineResult.thrust` is the
        record the fit delivers. A value that is not a
        :class:`~empyrean.ThrustParams` is refused by name.

    Returns
    -------
    DetermineResult
        Refined orbit, residuals, and summary statistics.
    """
    from empyrean._empyrean_rs import _refine_single

    if config is None:
        config = ODConfig()

    orbit_dict = _orbits_to_dict(orbit)
    if thrust_arcs is not None:
        orbit_dict["thrust"] = _checked_thrust(thrust_arcs, "thrust_arcs of refine")
    obs_dict = _obs_to_dict(observations)
    radar_dict = _radar_to_dict(radar) if radar is not None and len(radar) > 0 else None
    result = _refine_single(orbit_dict, obs_dict, config._to_wire_dict(), radar_dict, _builtsystem)

    # Carry the prior orbit's own ids onto the refined fit (the C ABI leaves
    # the fit's ids empty); an id the prior does not have is not invented.
    _inject_identity(result, *_orbit_identity(orbit))
    return _build_determine_result(result, orbit, thrust_arcs)


def _build_solved_covariance(d: ResultDict | None) -> SolvedCovariance | None:
    """Build a :class:`SolvedCovariance` from the nested ``solved_covariance``
    dict, or ``None`` when the fit solved only the 6-element state.

    The slot fields are read with ``.get`` so an unsolved axis reads as
    ``None`` (never 0); a slot of 0 would be a bug since the state
    always occupies columns 0..5.
    """
    if d is None:
        return None
    width = int(d["width"])
    matrix = np.asarray(d["matrix"], dtype=np.float64).reshape(width, width)

    def _slot(key: str) -> int | None:
        v = d.get(key)
        return int(v) if v is not None else None

    thrust_slots = [(int(s[0]), int(s[1]), int(s[2])) for s in d.get("thrust_slots", [])]
    return SolvedCovariance(
        matrix=matrix,
        width=width,
        marsden_slots=[None if s is None else int(s) for s in d.get("marsden_slots", [None] * 3)],
        dt_slot=_slot("dt_slot"),
        amrat_slot=_slot("amrat_slot"),
        thrust_slots=thrust_slots,
    )


def _build_photometry_result(d: ResultDict | None) -> PhotometryResult | None:
    """Build a :class:`PhotometryResult` from the nested ``photometry``
    dict, or ``None`` when photometry did not run.

    Per-band / gate arrays arrive as parallel struct-of-arrays and are
    zipped back into :class:`BandStat` / :class:`GateRecord` rows.
    """
    if d is None:
        return None

    cov_flat = d.get("covariance")
    covariance = (
        np.asarray(cov_flat, dtype=np.float64).reshape(3, 3) if cov_flat is not None else None
    )

    per_band = [
        BandStat(
            band=band,
            n=int(n),
            offset_applied=float(offset),
            mean_residual=float(mean),
            rms=float(rms),
        )
        for band, n, offset, mean, rms in zip(
            d.get("band", []),
            d.get("band_n", []),
            np.asarray(d.get("band_offset_applied", []), dtype=np.float64),
            np.asarray(d.get("band_mean_residual", []), dtype=np.float64),
            np.asarray(d.get("band_rms", []), dtype=np.float64),
            strict=True,
        )
    ]
    gates = [
        GateRecord(model=PhotometryModel(model), passed=bool(passed), reason=reason)
        for model, passed, reason in zip(
            d.get("gate_model", []),
            d.get("gate_passed", []),
            d.get("gate_reason", []),
            strict=True,
        )
    ]

    return PhotometryResult(
        h=float(d["h"]),
        slope1=float(d["slope1"]),
        slope2=float(d["slope2"]),
        covariance=covariance,
        model_used=PhotometryModel(d["model_used"]),
        reduced_chi2=float(d["reduced_chi2"]),
        constraint_active=bool(d["constraint_active"]),
        n_mags_used=int(d["n_mags_used"]),
        n_mags_rejected_photometric=int(d["n_mags_rejected_photometric"]),
        n_obs_without_mags=int(d["n_obs_without_mags"]),
        n_mags_from_astrometric_selected=int(d["n_mags_from_astrometric_selected"]),
        n_mags_from_astrometric_rejected=int(d["n_mags_from_astrometric_rejected"]),
        alpha_min_deg=float(d["alpha_min_deg"]),
        alpha_max_deg=float(d["alpha_max_deg"]),
        alpha_span_deg=float(d["alpha_span_deg"]),
        per_band=per_band,
        gates=gates,
        n_mags_dropped_unconvertible=int(d["n_mags_dropped_unconvertible"]),
        dropped_bands=list(d["dropped_bands"]),
    )


def _photometry_params_from_result(pr: PhotometryResult) -> PhotometricParams:
    """Convert a post-OD :class:`PhotometryResult` into the orbit's
    :class:`PhotometricParams` column so ephemeris generation can predict
    apparent magnitudes.

    ``model_used`` is the resolved model (never ``AUTO``). ``PhotometricParams``
    has no ``honly`` model, so HONLY (H fit with a fixed slope, carried in
    ``slope1``) is represented as classical HG.

    The fit's 3×3 covariance rides along, so a fitted orbit re-fed into
    :func:`~empyrean.generate_ephemeris` reports the H uncertainty in
    ``mag_sigma`` instead of the state contribution alone. ``None`` when
    the fit produced none.
    """
    model = pr.model_used.value
    g = g1 = g2 = g12 = None
    if model == "hg1g2":
        g1, g2 = pr.slope1, pr.slope2
    elif model == "hg12":
        g12 = pr.slope1
    else:  # "hg" and "honly" both reduce to classical H, G
        model = "hg"
        g = pr.slope1
    covariance = (
        np.asarray(pr.covariance, dtype=np.float64).reshape(9).tolist()
        if pr.covariance is not None
        else None
    )
    return PhotometricParams.from_kwargs(
        model=[model],
        h=[pr.h],
        g=[g],
        g1=[g1],
        g2=[g2],
        g12=[g12],
        covariance=[covariance],
    )


def _object_id_from_observations(observations: ADESObservations) -> str | None:
    """First available object identifier in an ADES table: perm_id, then
    prov_id, then trk_sub. ``None`` if the table carries no identifier."""
    for column in (observations.perm_id, observations.prov_id, observations.trk_sub):
        for value in column.to_pylist():
            if value:
                return str(value)
    return None


def _seed_labels(
    observations: ADESObservations,
    seed_keys: list[str],
) -> dict[str, str]:
    """Map each seeded observation group's ADES id to the caller's seed key.

    ``initial_orbits`` is a keyed map in Python, but the seeds cross the C
    ABI as a bare array: ``empyrean_determine`` pairs the i-th seed with
    the i-th unique ADES object id encountered in the observations, in
    first-appearance order. The caller's key never reaches the engine, so
    the fit comes back stamped with the ADES designation.

    Reconstructing that pairing here lets a seeded fit be delivered under
    the key its caller supplied, the identity the pre-batch single-object
    path attached (``next(iter(initial_orbits))``) and the one downstream
    propagate / ephemeris calls are expected to see.

    The group key follows the engine's precedence exactly (``permID``,
    else ``provID``, else ``trkSub``, else ``"unknown"``); a group with no
    matching seed is absent from the result and keeps its ADES identity.
    """
    groups: list[str] = []
    for perm, prov, trk in zip(
        observations.perm_id.to_pylist(),
        observations.prov_id.to_pylist(),
        observations.trk_sub.to_pylist(),
        strict=True,
    ):
        key = perm or prov or trk or "unknown"
        if key not in groups:
            groups.append(key)
    return dict(zip(groups, seed_keys, strict=False))


def _orbit_identity(orbit: AnyOrbits) -> tuple[str | None, str | None]:
    """The ``(orbit_id, object_id)`` of a single-entry orbit table; ``None``
    for an id it does not carry."""
    orbit_ids = orbit.orbit_id.to_pylist()
    orbit_id = str(orbit_ids[0]) if orbit_ids and orbit_ids[0] else None
    object_ids = orbit.object_id.to_pylist() if orbit.object_id is not None else []
    object_id = str(object_ids[0]) if object_ids and object_ids[0] else None
    return orbit_id, object_id


def _seed_identity(key: str, seed: AnyOrbits) -> tuple[str, str]:
    """The ``(orbit_id, object_id)`` a seeded fit is delivered under.

    The ``initial_orbits`` key is the caller's name for the object, so it is
    the ``object_id``. The ``orbit_id`` is the seed orbit's own when it has
    one and the key otherwise.
    """
    orbit_id, _ = _orbit_identity(seed)
    return orbit_id or key, key


def _inject_identity(result: ResultDict, orbit_id: str | None, object_id: str | None) -> None:
    """Fill the ids of the fitted orbit and of its posterior when the C ABI
    left them empty.

    determine/refine return the fit with empty orbit/object ids (the FFI
    hardcodes them), so without this the resulting quivr orbit carries no
    identity and it is lost for every downstream propagate / ephemeris. Only
    fills empty values, so a real id from the engine is never clobbered, and
    an id that is ``None`` is left empty rather than invented.
    """
    for prefix in ("orbit_", "fitted_"):
        if object_id and not result.get(f"{prefix}object_id"):
            result[f"{prefix}object_id"] = object_id
        if orbit_id and not result.get(f"{prefix}orbit_id"):
            result[f"{prefix}orbit_id"] = orbit_id


def _build_covariance_trust(d: dict[str, Any] | None) -> CovarianceTrust | None:
    """Assemble a :class:`CovarianceTrust` from the nested trust dict.

    ``None`` in → ``None`` out: the binding omits the key entirely when
    the call path ran no trust gate (absence of a verdict is not
    trust)."""
    if d is None:
        return None
    event_d = d.get("event")
    event = (
        TrustGateEvent(
            kind=str(event_d["kind"]),
            # The wire carries the event epoch as MJD TDB; the OD result
            # follows the observations' scale (UTC), like the residuals and
            # the fitted orbit epoch.
            epoch=Epochs.from_kwargs(mjd=[float(event_d["epoch_mjd_tdb"])], scale="tdb").to_scale(
                "utc"
            ),
            body=event_d.get("body"),
            distance_au=event_d.get("distance_au"),
            nonlinearity=event_d.get("nonlinearity"),
            threshold=event_d.get("threshold"),
        )
        if event_d is not None
        else None
    )
    solved_width = d.get("solved_width")
    return CovarianceTrust(
        verdict=str(d["verdict"]),
        solved_width=int(solved_width) if solved_width is not None else None,
        second_order_recoverable=d.get("second_order_recoverable"),
        event=event,
    )


def _build_stall_delivery(d: dict[str, Any] | None) -> StallDelivery | None:
    """Assemble a :class:`StallDelivery` from the nested stall dict.

    ``None`` in → ``None`` out: the binding omits the key entirely on the
    ordinary path, where the solver met one of its own criteria and there
    is no stall to describe."""
    if d is None:
        return None
    return StallDelivery(
        underlying_stop=str(d["underlying_stop"]),
        gn_qnorm=float(d["gn_qnorm"]),
        convergence_tol=float(d["convergence_tol"]),
        optical_reduced_chi2=float(d["optical_reduced_chi2"]),
    )


def _dispositions_from_result(result: ResultDict) -> SolveFor:
    """Decode the partition the fit actually ran.

    Absent on a result from a build that reports none, in which case the
    axes read as fixed, the state-only set, which is what every
    unreported axis was. Thrust dispositions are DECLARED-indexed, so
    the list is positional with the orbit's correction covariances
    rather than a count of solved burns.
    """
    disp = result.get("dispositions")
    if disp is None:
        return SolveFor()
    return SolveFor(
        marsden=list(disp["marsden"]),
        dt=disp["dt"],
        amrat=disp["amrat"],
        thrust=list(disp.get("thrust", [])),
    )


def _build_alternate_solutions(
    alternates: list[ResultDict] | None,
) -> list[AlternateSolution] | None:
    """Decode a batch fit's other solutions; ``None`` when the path looked for none."""
    if alternates is None:
        return None
    out: list[AlternateSolution] = []
    for a in alternates:
        outcome = str(a["outcome"])
        fit = _build_determine_result(a["fit"]) if outcome == "delivered" else None
        out.append(
            AlternateSolution(
                candidate=int(a["candidate"]),
                outcome=outcome,
                delta_chi2=a.get("delta_chi2"),
                distance2=a.get("distance2"),
                fit=fit,
                message=a.get("message"),
                error=a.get("error"),
            )
        )
    return out


def _build_fit_record(result: ResultDict) -> dict[str, Any]:
    """Decode the six fit-record fields of a Rust result dict."""
    from empyrean.od.result import (
        GeodesicDecline,
        GeodesicDeclines,
        NonGravSignificance,
        NonGravSignificanceTest,
        NuisanceColumn,
        NuisanceColumnKind,
        NuisanceCovariance,
        NuisanceUnit,
        OffsetConditioning,
        PriorOutcome,
        RejectionScheduleRun,
        TTMinusUT1Offset,
    )

    sig = result.get("non_grav_significance")
    significance = (
        NonGravSignificance(**{**sig, "test": NonGravSignificanceTest(sig["test"])})
        if sig is not None
        else None
    )
    last = result.get("geodesic_decline_last")
    count = int(result["geodesic_decline_count"])
    if (last is None) != (count == 0):
        raise ValueError(
            f"the engine reported {count} geodesic declines and "
            f"{'a' if last is not None else 'no'} last reason"
        )
    nc = result.get("nuisance_covariance")
    nuisance = (
        NuisanceCovariance(
            columns=[
                NuisanceColumn(
                    kind=NuisanceColumnKind(c["kind"]),
                    window_index=c["window_index"],
                    obs_code=c["obs_code"],
                    unit=NuisanceUnit(c["unit"]),
                )
                for c in nc["columns"]
            ],
            packed=np.asarray(nc["packed"], dtype=np.float64),
            solved_cross=np.asarray(nc["solved_cross"], dtype=np.float64),
            solved_width=int(nc["solved_width"]),
        )
        if nc is not None
        else None
    )
    from empyrean.od.result import (
        CandidateModel,
        CaptureCheck,
        CrAreaToMass,
        MagnitudeCheck,
        NonGravCandidate,
        NonGravSelection,
        RadialTest,
    )

    def _model(d: dict[str, Any]) -> CandidateModel:
        return CandidateModel(**d)

    def _mag(d: dict[str, Any] | None) -> MagnitudeCheck | None:
        return MagnitudeCheck(**d) if d is not None else None

    sel = result.get("non_grav_selection")
    selection = None
    if sel is not None:
        candidates = [
            NonGravCandidate(
                **{
                    **c,
                    "model": _model(c["model"]),
                    "magnitude": _mag(c.get("magnitude")),
                }
            )
            for c in sel["candidates"]
        ]
        test = sel.get("test")
        selection = NonGravSelection(
            capture=CaptureCheck(**sel["capture"]),
            candidates=candidates,
            gravity_only_fits=int(sel["gravity_only_fits"]),
            gravity_only_refit_improved=bool(sel["gravity_only_refit_improved"]),
            solves=int(sel["solves"]),
            delivered=_model(sel["delivered"]),
            test=(
                RadialTest(**{**test, "magnitude": _mag(test["magnitude"])})
                if test is not None
                else None
            ),
        )
    cr = result.get("cr_area_to_mass")
    return {
        "non_grav_selection": selection,
        "cr_area_to_mass": (
            CrAreaToMass(value=float(cr), sigma=float(result["cr_area_to_mass_sigma"]))
            if cr is not None
            else None
        ),
        "non_grav_significance": significance,
        "geodesic_declines": GeodesicDeclines(
            count=count,
            last=GeodesicDecline(**last) if last is not None else None,
        ),
        "rejection_schedule": RejectionScheduleRun(**result["rejection_schedule"]),
        "prior_outcome": PriorOutcome(result["prior_outcome"]),
        "nuisance_covariance": nuisance,
        "tt_minus_ut1_offsets": [
            TTMinusUT1Offset(
                **{**o, "orbit_conditioning": OffsetConditioning(o["orbit_conditioning"])}
            )
            for o in result["tt_minus_ut1_offsets"]
        ],
        **_build_fit_path(result),
    }


def _build_fit_path(result: ResultDict) -> dict[str, Any]:
    """Decode the path fields of a Rust result dict: the law's source and
    comparison, the Gauss-Newton rescues, the ladder merges, the arc-truncation
    record and the other law's fit. The rescue count and the merge list are always
    sent (zero and empty are real values); a value the engine did not state is
    omitted from the dict and reads as ``None``."""
    source = result.get("non_grav_model_source")
    alternate = result.get("alternate_law_fit")
    return {
        "non_grav_model_source": NonGravModelSource(source) if source is not None else None,
        "non_grav_model_comparison": _build_non_grav_model_comparison(
            result.get("non_grav_model_comparison")
        ),
        "gn_rescues": int(result["gn_rescues"]),
        "ladder_merges": _build_ladder_merges(result["ladder_merges"]),
        "truncation_escalation": _build_truncation_escalation(result.get("truncation_escalation")),
        "alternate_law_fit": _build_determine_result(alternate) if alternate is not None else None,
    }


def _build_not_debiased(counts: list[dict[str, Any]]) -> dict[str, int]:
    """The not-debiased counts as ``{reason: rows}``; empty when every fitted
    optical row was debiased."""
    return {str(c["reason"]): int(c["n_obs"]) for c in counts}


def _build_weighting_used(w: dict[str, Any]) -> WeightingUsed:
    """Read the engine's record of the weighting a fit used."""
    nightly = w["nightly"]
    return WeightingUsed(
        table=str(w["table"]),
        table_revision=(int(w["table_revision"]) if w["table_revision"] is not None else None),
        sigma_policy=SigmaPolicy(w["sigma_policy"]),
        nightly=(
            NightlyUsed(
                scheme=NightlyScheme(nightly["scheme"]),
                scope=NightlyScope(nightly["scope"]),
                max_gap_days=float(nightly["max_gap_days"]),
            )
            if nightly is not None
            else None
        ),
    )


def _same_value(a: object, b: object) -> bool:
    """Whether two values off the wire are the same, NaN equal to NaN."""
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return np.array_equal(a, b, equal_nan=True)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_value(v, b[k]) for k, v in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same_value, a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    return bool(a == b)


def _posterior_is_the_orbit(result: ResultDict) -> bool:
    """Whether the solved orbit is the delivered one in every field."""
    delivered = {k.removeprefix("orbit_"): v for k, v in result.items() if k.startswith("orbit_")}
    solved = {k.removeprefix("fitted_"): v for k, v in result.items() if k.startswith("fitted_")}
    # The representation is the fit's, stated once for both.
    delivered.pop("representation", None)
    return _same_value(delivered, solved)


def _build_determine_result(
    result: ResultDict,
    seed: AnyOrbits | None = None,
    seed_thrust: ThrustParams | None = None,
) -> DetermineResult:
    """Assemble a :class:`DetermineResult` from a Rust _determine /
    _refine result dict.

    ``seed`` is the orbit the fit started from, when there was one: its
    photometry rides onto the fitted orbit unless the fit solved its own.
    ``seed_thrust`` is the burn record the fit was given, when there was one:
    the delivered record is its arcs with the fit's corrections."""
    from empyrean.od.result import (
        CovarianceRepresentation,
    )
    from empyrean.od.result import (
        ForceModelTier as _FMT,
    )
    from empyrean.od.result import (
        SolveForParams as _SFP,
    )

    orbit = _deliver_in_representation(
        _build_cartesian_orbits_single(result, prefix="orbit_"), result
    )
    # A fit delivered where it was solved states one orbit twice, so the
    # posterior is the table just built, under a wrapper of its own.
    posterior = (
        type(orbit)(orbit.table)
        if _posterior_is_the_orbit(result)
        else _deliver_in_representation(
            _build_cartesian_orbits_single(result, prefix="fitted_"),
            result,
            elements_key="fitted_elements",
            epoch_key="fitted_epoch",
        )
    )
    delivery = _build_delivery(result["delivery"])
    mean_offset = result.get("covariance_mean_offset")
    obs_results = _build_observation_results(result)
    summary = _build_residual_summary(result, prefix="summary_")
    acceptability = _build_acceptability_report(result, prefix="acceptability_")
    cov = np.asarray(result["covariance"], dtype=np.float64).reshape(6, 6)
    cov_rep = CovarianceRepresentation(result["covariance_representation"])
    cov_9x9 = result.get("covariance_9x9")
    if cov_9x9 is not None:
        cov_9x9 = np.asarray(cov_9x9, dtype=np.float64).reshape(9, 9)
    ng_delta = result.get("non_grav_delta")
    if ng_delta is not None:
        ng_delta = np.asarray(ng_delta, dtype=np.float64)

    # Per-station fitted biases (empty quivr table when fit_station_biases=False).
    sb_codes = list(result.get("station_bias_obs_codes", []))
    if sb_codes:
        station_biases = StationBiases.from_kwargs(
            obs_code=sb_codes,
            n_obs=np.asarray(result["station_bias_n_obs"], dtype=np.uint64),
            bias_ra_arcsec=np.asarray(result["station_bias_ra_arcsec"]),
            sigma_ra_arcsec=np.asarray(result["station_bias_sigma_ra_arcsec"]),
            bias_dec_arcsec=np.asarray(result["station_bias_dec_arcsec"]),
            sigma_dec_arcsec=np.asarray(result["station_bias_sigma_dec_arcsec"]),
            bias_timing_sec=list(result["station_bias_timing_sec"]),
            sigma_timing_sec=list(result["station_bias_sigma_timing_sec"]),
            significance=np.asarray(result["station_bias_significance"]),
        )
    else:
        station_biases = StationBiases.empty()

    # ── Wide fitting surface (v0.9.0) ───────────────────────────────
    # Every key is read with `.get` so a dropped / unsolved axis reads
    # as None (never 0 / NaN), the loud-None contract.
    solved_covariance = _build_solved_covariance(result.get("solved_covariance"))
    dt_delta = result.get("dt_delta")
    dt_delta = float(dt_delta) if dt_delta is not None else None
    amrat_delta = result.get("amrat_delta")
    amrat_delta = float(amrat_delta) if amrat_delta is not None else None
    thrust_delta = result.get("thrust_delta_m_per_s")
    # One row per declared segment; a segment the fit did not solve (considered
    # or held) is a row of NaN, and a fit that solved none has no array at all.
    thrust_delta_arr = (
        np.asarray(
            [[np.nan] * 3 if row is None else row for row in thrust_delta], dtype=np.float64
        ).reshape(-1, 3)
        if thrust_delta is not None and any(row is not None for row in thrust_delta)
        else None
    )
    dv_frame = result.get("dv_frame")
    photometry = _build_photometry_result(result.get("photometry"))
    covariance_trust = _build_covariance_trust(result.get("covariance_trust"))

    # Solver termination + step diagnostics. Same `.get` discipline: the
    # binding omits an absent reading's key entirely, so a non-solver
    # result reads as None rather than as 0 / NaN.
    termination = result.get("termination")
    gn_step_qnorm = result.get("gn_step_qnorm")
    gn_step_qnorm = float(gn_step_qnorm) if gn_step_qnorm is not None else None
    mu_final = result.get("mu_final")
    mu_final = float(mu_final) if mu_final is not None else None
    final_solve_iterations = result.get("final_solve_iterations")
    final_solve_iterations = (
        int(final_solve_iterations) if final_solve_iterations is not None else None
    )
    stall_delivery = _build_stall_delivery(result.get("stall_delivery"))

    # The resolved covariance kind, decoded from its wire code back to a
    # CovarianceKind, the one vocabulary every covariance-bearing result is
    # tagged in (the same the plan result reports). Absent only on an older
    # binding; default to the linear kind, the only kind the OD seam delivers.
    from empyrean.orbits.joint import _KIND_BY_CODE

    resolved_code = int(result.get("resolved_method", 0))
    try:
        resolved_method = _KIND_BY_CODE[resolved_code]
    except KeyError:
        raise RuntimeError(
            f"engine returned an unknown resolved-method covariance-kind code: {resolved_code}"
        ) from None

    # Carry the post-OD photometric fit onto the fitted orbit so downstream
    # ephemeris generation can predict apparent magnitudes. The C ABI returns
    # the H/G solution only as a side-channel (`photometry`) and leaves the
    # orbit's `photometric` column null; without this attach, generate_ephemeris
    # on a fitted orbit silently yields mag=None.
    if photometry is not None:
        orbit = orbit.set_column("photometric", _photometry_params_from_result(photometry))
        posterior = posterior.set_column("photometric", _photometry_params_from_result(photometry))
    elif seed is not None and not _is_unset(seed, "photometric"):
        # The fit solved no photometry, so the seed's H, G and their covariance
        # are the orbit's own: a fit that dropped them would leave the next
        # ephemeris with no magnitude and no word about why.
        carried = seed.take(pa.array([0])).photometric
        orbit = orbit.set_column("photometric", carried)
        posterior = posterior.set_column("photometric", carried)

    return DetermineResult(
        orbit=orbit,
        posterior=posterior,
        fit_epoch_mjd_tdb=float(result["fit_epoch"]),
        delivery=delivery,
        covariance_mean_offset=(
            np.asarray(mean_offset, dtype=np.float64) if mean_offset is not None else None
        ),
        observations=obs_results,
        summary=summary,
        iterations=int(result["iterations"]),
        update_norm=float(result["update_norm"]),
        converged=bool(result["converged"]),
        covariance=cov,
        covariance_representation=cov_rep,
        covariance_9x9=cov_9x9,
        non_grav_delta=ng_delta,
        rejection_passes=int(result["rejection_passes"]),
        rejection_enabled=bool(result["rejection_enabled"]),
        rejection_kind=RejectionKind(result["rejection_kind"]),
        weighting_used=_build_weighting_used(result["weighting_used"]),
        num_oppositions_fit=int(result["num_oppositions_fit"]),
        force_model_used=_FMT(result["force_model_used"]),
        solve_for_used=_SFP(result["solve_for_used"]),
        acceptability=acceptability,
        station_biases=station_biases,
        solved_covariance=solved_covariance,
        dt_delta=dt_delta,
        amrat_delta=amrat_delta,
        thrust_delta_m_per_s=thrust_delta_arr,
        dv_frame=dv_frame,
        orbit_dv_corrections=[tuple(v) for v in result.get("orbit_dv_corrections", [])],
        photometry=photometry,
        covariance_trust=covariance_trust,
        dispositions=_dispositions_from_result(result),
        # Payload, not a log line: a fit that declined to use covariance
        # it was handed says so here, because that changes how the sigma
        # for the affected slot should be read.
        warnings=list(result.get("warnings", [])),
        od_warnings=[ODWarning(**w) for w in result["od_warnings"]],
        not_debiased=_build_not_debiased(result["not_debiased_counts"]),
        alternate_solutions=_build_alternate_solutions(result.get("alternate_solutions")),
        termination=str(termination) if termination is not None else None,
        gn_step_qnorm=gn_step_qnorm,
        mu_final=mu_final,
        accepted_steps=int(result["accepted_steps"]),
        final_solve_iterations=final_solve_iterations,
        stall_delivery=stall_delivery,
        resolved_method=resolved_method,
        thrust=_fit_thrust(result, seed_thrust),
        **_build_fit_record(result),
    )
