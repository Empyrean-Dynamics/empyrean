"""Orbit propagation."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pyarrow as pa
import quivr as qv

if TYPE_CHECKING:
    from empyrean.ephemeris.sensitivity import StateSensitivities
    from empyrean.orbits.thrust import ThrustParams
    from empyrean.propagation.tagged_covariance import TaggedCovariances

from empyrean._convert import (
    _COORD_TYPE_MAP,
    AnyOrbits,
    carried_values,
    coordinates_to_arrays,
    extract_joint_wire,
    extract_non_grav,
    extract_photometry,
    extract_srp,
    int_to_frame,
    joint_from_result,
    naif_to_origin,
)
from empyrean.coordinates.coordinates import CartesianCoordinates
from empyrean.coordinates.covariance import (
    CartesianCovariance as _CartesianCovariance,
)
from empyrean.coordinates.covariance import _CovarianceTable
from empyrean.coordinates.epoch import Epochs, _echo_epochs, _empty_in_scale, _epochs_mjd_tdb
from empyrean.orbits.joint import _KIND_BY_CODE
from empyrean.orbits.orbits import CartesianOrbits
from empyrean.propagation.auto import build_auto
from empyrean.propagation.config import (
    _DATACLASS_TO_INT,
    _FORCE_MODEL_TO_INT,
    _UNCERTAINTY_METHOD_TO_INT,
    Auto,
    ForceModelTier,
    GaussianMixture,
    MonteCarlo,
    PropagationConfig,
    SigmaPoint,
    UncertaintyMethod,
    _uncertainty_method_params,
)
from empyrean.propagation.encounters import build_encounter_points
from empyrean.propagation.events import (
    AtmosphericEntries,
    AtmosphericExits,
    Bifurcations,
    CapturedAtEpochs,
    CaptureEnds,
    CaptureEpisodes,
    CapturePeriapses,
    CaptureStarts,
    CentralPeriapses,
    ChaoticRegions,
    CloseApproachEnds,
    CloseApproachStarts,
    CovarianceRegimeChanges,
    EphemerisOverlaps,
    EventConfig,
    Events,
    EventSummary,
    HighNonlinearities,
    HighSensitivities,
    Impacts,
    Keyholes,
    NominalEncounters,
    Periapses,
    PossibleImpacts,
    SampledContactsOutsideEncounters,
    ShadowEntries,
    ShadowExits,
    SurfaceExits,
)
from empyrean.propagation.mixtures import build_mixture_chains
from empyrean.propagation.result import PropagationResult
from empyrean.propagation.row_refusals import build_row_refusals
from empyrean.propagation.status import OrbitOutcome, OrbitStatuses, build_orbit_statuses
from empyrean.propagation.warnings import build_propagation_warnings

# Quivr event sub-tables share the build helpers below; the helpers
# return the same concrete table subclass they are handed.
_EventTableT = TypeVar("_EventTableT", bound=qv.Table)

# ``CartesianCovariance`` is built dynamically by ``_make_covariance_class``,
# whose declared return type is the bare ``type``; that loses the injected
# ``from_matrix`` / ``from_kwargs`` constructors. Re-bind it through
# ``type[_CovarianceTable]`` (the Protocol describing exactly that
# dynamically-injected surface) so those constructors type-check at the call
# sites below. The runtime object is unchanged.
CartesianCovariance: type[_CovarianceTable] = _CartesianCovariance

UncertaintyMethodLike = UncertaintyMethod | SigmaPoint | MonteCarlo | GaussianMixture | Auto | str


def propagate(
    orbits: AnyOrbits,
    epochs: Epochs,
    config: PropagationConfig | None = None,
    *,
    # ── Sugar for quick, inline overrides ─────────────────────
    # Any of these will populate a fresh PropagationConfig when `config`
    # isn't supplied. Ignored when `config` is passed.
    #
    # Sugar mirrors top-level `PropagationConfig` fields only: knobs
    # nested under `config.advanced` (`epsilon`, step bounds, loop
    # guards) are deliberately not surfaced here. Reaching for those
    # means you're tuning the integrator itself, which is a structured-
    # config conversation, not an inline override.
    force_model: ForceModelTier | str | None = None,
    uncertainty_method: UncertaintyMethodLike | None = None,
    num_threads: int | None = None,
    events: EventConfig | None = None,
    tagged_covariance: bool = False,
    thrust_arcs: "Sequence[ThrustParams | None] | None" = None,
    # Internal: a pre-built force-model handle
    # (``empyrean._empyrean_rs.BuiltSystem``). When supplied, the forward
    # model runs through the frozen handle (identity-guarded, never a
    # silent rebuild) instead of assembling the force model one-shot.
    # Set by :meth:`empyrean.BuiltSystem.propagate`; not part of the
    # public call surface. The result is bit-identical to the one-shot on
    # the matching key.
    _builtsystem: Any = None,
) -> PropagationResult:
    """Propagate orbits to target epochs.

    Parameters
    ----------
    orbits : CartesianOrbits | CometaryOrbits | KeplerianOrbits | SphericalOrbits
        Input orbits with optional covariance and non-gravitational
        parameters.
    epochs : Epochs
        Target epochs as an :class:`~empyrean.types.Epochs` table,
        converted to TDB internally. Build one with
        ``Epochs.from_mjd(values, scale="tdb")`` (or ``scale="utc"``); a
        bare array is refused, as it carries no time scale.
    config : PropagationConfig, optional
        Full propagation configuration. Construct with
        ``PropagationConfig(force_model=..., uncertainty_method=...)``
        etc. If omitted, one is built from the sugar kwargs below (or
        defaults).
    Other Parameters
    ----------------
    force_model : ForceModelTier or str, optional
        Quick override for ``config.force_model``. Ignored if ``config``
        is given.
    uncertainty_method : UncertaintyMethod | SigmaPoint | MonteCarlo | GaussianMixture | Auto | str
        Optional quick override for ``config.uncertainty_method``. Accepts either
        an enum / string (default parameters) or a parameterized
        dataclass (:class:`SigmaPoint`, :class:`MonteCarlo`,
        :class:`GaussianMixture`, :class:`Auto`). Ignored if ``config`` is
        given. :class:`Auto` takes no arguments: ``Auto()``, the bare ``AUTO``
        enum and ``"auto"`` select the same method, and its band edges and
        mixture knobs are not settable from Python.

        All six methods run in :func:`propagate`:

        * ``FIRST_ORDER`` / ``SECOND_ORDER`` / ``AUTO`` attach the
          STM-based state covariance (``AUTO`` escalating to a
          second-order ellipsoid over close-approach windows).
        * ``SIGMA_POINT`` reconstructs a genuine sample-based state
          covariance (the second moment of the propagated canonical
          2N+1 sigma-point set), read back tagged ``sigma_point``.
        * ``MONTE_CARLO`` draws ``n_samples`` from the input covariance
          (reproducibly, for a fixed ``seed``) and reports the
          Monte-Carlo impact probability on the
          :attr:`~empyrean.PossibleImpacts.ip_mc` column of any
          possible-impact event. It also publishes the per-epoch
          ensemble covariance (the centered sample second moment about
          the ensemble mean) read back tagged ``monte_carlo`` with the
          run's seed.

          Two absences are honest rather than missing. Below a floor of
          **7 draws** no covariance is published at all: ``n`` draws give
          a sample moment of rank at most ``n − 1``, so a 6×6 built from
          fewer is rank-deficient by construction. The engine names that
          case with a warning the propagate path cannot yet surface at
          this layer, so from Python the sub-floor case is visible only
          as the absent (all-NaN) covariance. And a run seeded from system entropy
          (``MonteCarlo(seed=None)``) publishes its covariance with a
          **null** seed, never ``0``: that ensemble is not reproducible
          by construction, and ``0`` is a real, reproducible seed.
        * ``GAUSSIAN_MIXTURE`` splits the input Gaussian into an adaptive
          mixture at close approaches; its distinctive product is the
          mixture-corrected impact probability. Away from encounters the
          output-state covariance is the linear ``Φ·Σ·Φᵀ`` mapping (like
          ``SECOND_ORDER``), so for a well-determined object it reads back
          very close to ``FIRST_ORDER`` (tagged ``linear``); that is
          expected, not a bug.

          The mixture components themselves come back on
          :attr:`PropagationResult.mixtures` (a
          :class:`~empyrean.propagation.mixtures.MixtureChains` table),
          so a consumer can evaluate ``sum_k w_k * N(x | mu_k, Sigma_k)``
          directly at a retained close-approach epoch. Four limits apply
          to what is retained, each a real property of the engine's
          retention rather than a marshaling shortfall:

          - **Depth-0 only.** Only the initial split is retained;
            recursive AGM calls (depth > 0) are not captured.
          - **Only CA epochs where AGM fired.** An orbit that never
            triggered a split contributes no rows, not a one-component
            chain.
          - **Component covariance is the linear map.** Each component's
            covariance is ``Phi Sigma_k Phi^T``; the second-order mean
            correction is intentionally omitted.
          - **Retained weights may sum to less than 1.** A sub-Gaussian
            whose own sub-propagation missed the close approach (or
            failed to integrate) contributes no component, and the
            deficit is not recorded anywhere. Do not assume
            ``sum_k w_k == 1``; sum ``weight`` and check.
    num_threads : int, optional
        Threads for multi-orbit propagation. ``None`` (default) and
        ``0`` both use all available cores; ``n`` > 0 pins exactly
        ``n`` threads. Each orbit is integrated on a single thread;
        parallelism is across orbits, not within a single trajectory.
    events : EventConfig, optional
        Event-detection toggles + body filter + dense-output cadence.
        Override individual flags here without rebuilding a full
        :class:`PropagationConfig`. See
        :class:`~empyrean.EventConfig`.
    tagged_covariance : bool, default False
        When ``True``, also read back the provenance-tagged,
        resolved-kind covariance at every output epoch (the honest
        covariance that distinguishes a second-order close-approach
        ellipsoid from the bare linear ``Φ Σ₀ Φᵀ`` mapping on the
        states). The result's
        :attr:`~empyrean.PropagationResult.tagged_covariance` table is
        populated and
        :meth:`~empyrean.PropagationResult.tagged_covariance_series`
        becomes usable. Off by default: the readback recomputes the
        resolved kind per orbit, so it isn't free.
    thrust_arcs : sequence of ThrustParams or None, optional
        Structured continuous-thrust / finite-burn input, one entry per
        orbit and positionally aligned with ``orbits`` (pass ``None`` for
        the gravity / non-grav-only orbits, or the whole argument
        ``None`` for a fully ballistic batch). Build each entry from
        :class:`~empyrean.ThrustParams` /
        :class:`~empyrean.ThrustArc` / a
        :class:`~empyrean.orbits.thrust.SteeringLaw` variant. Length or
        arc/correction mismatches raise, never silently degrade.

    Returns
    -------
    PropagationResult
        Propagated states, detected events, and per-orbit state
        sensitivity chains.

    Notes
    -----
    Within each orbit, states come back in **ascending epoch order,
    always**, regardless of the order the epochs were requested in.
    Positional pairing against an ascending, duplicate-free request grid
    is therefore exact; for any other request shape, join on the
    result's ``epoch_mjd_tdb`` column.

    The joint covariance travels in both directions. An input orbit
    carrying a packed joint on ``orbits.covariance`` is propagated against
    the whole ``(6+P)x(6+P)`` matrix rather than against its leading
    ``6x6`` state block alone, and every output row carries the propagated
    joint on the same column. This is what makes a chained propagation
    agree with the single-leg answer: the state-parameter columns are
    non-zero even when the input was block-diagonal, because propagation
    itself generates that correlation, so a second leg handed only the
    ``6x6`` reports a tighter uncertainty than the first leg supports. A
    row with no joint is null, never zero: an absent covariance and a
    measured zero covariance are different claims.

    Raises
    ------
    TypeError
        ``epochs`` is not an :class:`Epochs` table.

    Examples
    --------
    Defaults (Standard force model, FirstOrder uncertainty):

    >>> times = Epochs.from_mjd([60500.0, 60501.0], scale="tdb")
    >>> result = empyrean.propagate(orbits, times)

    With a config object:

    >>> cfg = PropagationConfig(
    ...     force_model=ForceModelTier.STANDARD,
    ...     uncertainty_method=SigmaPoint(),
    ...     num_threads=8,
    ... )
    >>> result = empyrean.propagate(orbits, times, cfg)

    With inline kwargs (sugar):

    >>> result = empyrean.propagate(orbits, times, force_model="standard")
    """
    from empyrean._empyrean_rs import _propagate

    # Refused here, at the entry point, before any orbit is marshaled:
    # a bare array is a caller error, not a modelling result.
    times_mjd_tdb = _epochs_mjd_tdb(epochs, "propagate() epochs")
    # Results come back in the scale the caller requested: propagated states
    # echo the requested epochs, engine-found events / close approaches
    # convert to it. The engine works in TDB throughout.
    request_scale = epochs.scale

    # ── Assemble PropagationConfig ────────────────────────────
    if config is None:
        # PropagationConfig.force_model is typed as ForceModelTier, while the
        # `force_model` sugar additionally accepts a str. Resolve a str tier
        # to its ForceModelTier member here so the constructed config carries
        # the precise enum type; the case-insensitive lookup mirrors the
        # downstream `_FORCE_MODEL_TO_INT` mapping.
        force_model_tier: ForceModelTier
        if force_model is None:
            force_model_tier = ForceModelTier.STANDARD
        elif isinstance(force_model, str):
            force_model_tier = ForceModelTier(force_model.lower())
        else:
            force_model_tier = force_model
        config = PropagationConfig(
            force_model=force_model_tier,
            uncertainty_method=(
                uncertainty_method
                if uncertainty_method is not None
                else UncertaintyMethod.FIRST_ORDER
            ),
            num_threads=num_threads,
            events=events if events is not None else EventConfig(),
        )
    elif any(v is not None for v in (force_model, uncertainty_method, num_threads, events)):
        raise TypeError(
            "propagate(): pass either `config` or the sugar kwargs "
            "(force_model / uncertainty_method / num_threads / events), "
            "not both"
        )

    # Pull fields off the config from here on
    force_model = config.force_model
    uncertainty_method = config.uncertainty_method
    num_threads = config.num_threads
    epsilon = config.epsilon
    events = config.events
    if events is None:
        events = EventConfig()

    # ── Extract coordinate arrays from orbits ────────────────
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

    # IDs
    orbit_ids = orbits.orbit_id.to_pylist()
    if orbits.object_id is not None:
        object_ids = [s if s else "" for s in orbits.object_id.to_pylist()]
    else:
        object_ids = [""] * len(orbits)

    # The Marsden force slot (coefficients, g(r) law, time delay) and the
    # radiation-pressure slot.
    ng = extract_non_grav(orbits)
    has_srp, srp_amrat, srp_cr = extract_srp(orbits)

    # Photometric parameters, including the optional 3x3 covariance
    # over (H, slope1, slope2). Gated like the non-grav covariance
    # below so the common no-covariance case skips the FFI marshal.
    (
        phot_h,
        phot_slope1,
        phot_slope2,
        phot_model,
        has_phot_cov_arr,
        phot_cov_arr,
    ) = extract_photometry(orbits)
    has_phot_cov: np.ndarray | None = has_phot_cov_arr if has_phot_cov_arr.any() else None
    phot_cov: np.ndarray | None = phot_cov_arr if has_phot_cov_arr.any() else None

    # The orbit's packed joint: the single covariance home. Passed through
    # only when a row carries one, so a StateAndNonGrav-fitted orbit re-fed
    # into propagate keeps its full joint (the state-parameter correlation a
    # chained run needs), while a gravity-only batch marshals no joint at all.
    joint_wire = extract_joint_wire(orbits)

    # ── Map force model to int ───────────────────────────────
    if isinstance(force_model, str):
        fm_int = _FORCE_MODEL_TO_INT.get(force_model.lower())
        if fm_int is None:
            raise ValueError(f"unknown force model: {force_model}")
    elif isinstance(force_model, ForceModelTier):
        fm_int = _FORCE_MODEL_TO_INT[force_model]
    elif isinstance(force_model, int):
        fm_int = force_model
    else:
        raise TypeError(f"force_model must be ForceModelTier, str, or int, got {type(force_model)}")

    # ── Map uncertainty method to int + extract params ─────────
    #
    # Three input shapes:
    #   1. str / UncertaintyMethod enum → default parameters
    #   2. SigmaPoint / MonteCarlo / GaussianMixture dataclass → method + params
    #   3. int (legacy) → default parameters
    #
    # The flat parameter slots come from the one shared lowering helper, which
    # the ephemeris and impact entry points also use, so the three paths cannot
    # drift apart. The tag dispatch below still owns type validation.
    (
        mc_n_samples,
        mc_seed,
        gm_threshold,
        gm_max_depth,
        gm_components_per_split,
    ) = _uncertainty_method_params(uncertainty_method)

    if isinstance(uncertainty_method, (SigmaPoint, MonteCarlo, GaussianMixture, Auto)):
        um_int = _DATACLASS_TO_INT[type(uncertainty_method)]
    elif isinstance(uncertainty_method, str):
        um_int_opt = _UNCERTAINTY_METHOD_TO_INT.get(uncertainty_method.lower())
        if um_int_opt is None:
            raise ValueError(f"unknown uncertainty method: {uncertainty_method}")
        um_int = um_int_opt
    elif isinstance(uncertainty_method, UncertaintyMethod):
        um_int = _UNCERTAINTY_METHOD_TO_INT[uncertainty_method]
    elif isinstance(uncertainty_method, int):
        um_int = uncertainty_method
    else:
        raise TypeError(
            "uncertainty_method must be UncertaintyMethod, a SigmaPoint / "
            "MonteCarlo / GaussianMixture / Auto dataclass, str, or int; got "
            f"{type(uncertainty_method).__name__}"
        )

    # ── Structured thrust input ──────────────────────────────
    # One ThrustParams (or None) per orbit, positionally aligned with the
    # batch. The binding reconstructs each into a wrapper ThrustParams and
    # attaches it per orbit; None entries stay gravity / non-grav only.
    thrust_arg: list[ThrustParams | None] | None = None
    if thrust_arcs is not None:
        thrust_arg = list(thrust_arcs)
        if len(thrust_arg) != len(orbits):
            raise ValueError(
                "thrust_arcs must have one entry per orbit "
                f"(got {len(thrust_arg)} for {len(orbits)} orbits)"
            )

    # ── Call Rust ─────────────────────────────────────────────
    # Thread the full nested PropagationConfig as a single dict so that
    # advanced fields (events.dense_output, diagnostics.*, advanced.*,
    # excluded_perturbers, max_propagation_time_days, etc.) are honored
    # without growing _propagate's flat-arg signature.
    result = _propagate(
        orbit_ids,
        object_ids,
        epochs_arr,
        elements_arr,
        covariances_arr,
        has_cov_arr,
        representations_arr,
        frames_arr,
        origins_arr,
        times_mjd_tdb,
        fm_int,
        um_int,
        ng.a1,
        ng.a2,
        ng.a3,
        phot_h,
        phot_slope1,
        phot_model,
        num_threads=num_threads,
        epsilon=epsilon,
        thrust_arcs=thrust_arg,
        **ng.optional_arguments(),
        has_srp=has_srp,
        srp_amrat=srp_amrat,
        srp_cr=srp_cr,
        phot_slope2=phot_slope2,
        has_phot_cov=has_phot_cov,
        phot_cov=phot_cov,
        # The orbit's packed joint, when the input carries one. A leg fed
        # its predecessor's joint propagates the covariance that leg
        # actually computed; fed the 6x6 state block alone it reports a
        # tighter uncertainty than the first leg supports.
        covariance=joint_wire,
        # GaussianMixture (AGM) parameters, honored by the binding when
        # uncertainty_method resolves to GAUSSIAN_MIXTURE (tag 5); benign
        # defaults otherwise.
        gm_threshold=gm_threshold,
        gm_max_depth=gm_max_depth,
        gm_components_per_split=gm_components_per_split,
        mc_n_samples=mc_n_samples,
        mc_seed=mc_seed,
        propagation_config_dict=config._to_wire_dict(),
        with_tagged_covariance=tagged_covariance,
        builtsystem=_builtsystem,
    )

    # ── Per-input-orbit delivery status (always on) ───────────
    # One row per input orbit, whether or not it delivered. A failed orbit
    # is carried here rather than vanishing from a shorter states table.
    status = build_orbit_statuses(result["outcomes"])

    # ── Build CartesianOrbits from result ─────────────────────
    # Each state row carries the forces and photometry of the orbit it came
    # from, so the states are an orbit table any function takes as it is.
    states = _build_cartesian_orbits(
        result, epochs, carried_values(orbits, _source_rows(status, len(result["epochs"])))
    )
    detected_events = _build_events(result, request_scale)

    # ── Build per-orbit StateSensitivity chains ───────────────
    sensitivity = _build_state_sensitivity(result, request_scale)

    # ── Build provenance-tagged covariance table (opt-in) ─────
    tagged = _build_tagged_covariance(result, request_scale) if tagged_covariance else None

    # ── Retained AGM mixture components (always on) ───────────
    # Free: the components already crossed the boundary with the result.
    # Empty table when nothing split.
    mixtures = build_mixture_chains(result, request_scale)

    auto_decisions, auto_windows, auto_row_bases = build_auto(result["auto"])

    return PropagationResult(
        states=states,
        events=detected_events,
        sensitivity=sensitivity,
        tagged_covariance=tagged,
        mixtures=mixtures,
        status=status,
        warnings=build_propagation_warnings(result["warnings"]),
        auto_decisions=auto_decisions,
        auto_windows=auto_windows,
        auto_row_bases=auto_row_bases,
        row_refusals=build_row_refusals(result["row_refusals"]),
        encounters=build_encounter_points(result["encounters"], request_scale),
    )


def _build_tagged_covariance(
    result: dict[str, Any], request_scale: str
) -> "TaggedCovariances | None":
    """Build a :class:`TaggedCovariances` table from the pyo3 result.

    The per-``(orbit, epoch)`` tagged arrays in ``result`` are aligned
    1:1 with the states, so the orbit / object ids and epochs are reused
    straight from the flat state columns. Returns ``None`` when the
    extension emitted no tagged sub-dict.
    """
    from empyrean.propagation.tagged_covariance import build_tagged_covariances

    if "tagged_covariance" not in result:
        return None

    orbit_ids: list[str] = list(result["orbit_ids"])
    object_ids: list[str | None] = [s if s else None for s in result["object_ids"]]
    epochs_arr = np.asarray(result["epochs"], dtype=np.float64)
    return build_tagged_covariances(result, orbit_ids, object_ids, epochs_arr, request_scale)


def _build_state_sensitivity(
    result: dict[str, Any], request_scale: str
) -> "StateSensitivities | None":
    """Build a :class:`StateSensitivities` table from the pyo3 result.

    Flattens the per-row (6, 6) STM and (6, 6, 6) STT arrays into the
    row-major lists the table expects (length 36 / 216 per row), with
    ``None`` per row when ``has_stm`` / ``has_stt`` is false on that row.

    Returns ``None`` if no row has an STM (sample-based methods or
    FirstOrder without input covariance).
    """
    from empyrean.ephemeris.sensitivity import StateSensitivities

    stms = np.asarray(result["stms"]) if "stms" in result else None
    has_stm = np.asarray(result["has_stm"]) if "has_stm" in result else None
    stts = np.asarray(result["stts"]) if "stts" in result else None
    has_stt = np.asarray(result["has_stt"]) if "has_stt" in result else None

    if has_stm is None or not bool(has_stm.any()):
        return None

    orbit_ids = list(result["orbit_ids"])
    object_ids = [s if s else None for s in result["object_ids"]]
    epochs_arr = np.asarray(result["epochs"], dtype=np.float64)
    n = len(orbit_ids)

    # Flatten STMs to length-36 lists; null per-row where has_stm is false.
    if stms is not None:
        stms_flat = stms.reshape(n, 36).tolist()
        stm_col = [
            row if (has_stm is None or bool(has_stm[i])) else None
            for i, row in enumerate(stms_flat)
        ]
    else:
        stm_col = [None] * n

    # STTs: only populate rows where has_stt is true; null elsewhere.
    if stts is not None and has_stt is not None and bool(has_stt.any()):
        stts_flat = stts.reshape(n, 216).tolist()
        stt_col = [row if bool(has_stt[i]) else None for i, row in enumerate(stts_flat)]
    else:
        stt_col = [None] * n

    # Per-row resolved covariance kind (linear / second_order / …).
    rk_codes = result.get("resolved_kind")
    if rk_codes is not None:
        resolved_kind_col: list[str | None] = [
            _KIND_BY_CODE[int(c)].value if int(c) >= 0 else None for c in np.asarray(rk_codes)
        ]
    else:
        resolved_kind_col = [None] * n

    # The engine's pre-retention mixture tallies ride beside the resolved kind.
    # A `-1` count / NaN weight in the dict is "absent" → `None` here, never 0.
    def _mix_int(key: str) -> list[int | None]:
        arr = result.get(key)
        if arr is None:
            return [None] * n
        return [int(v) if int(v) >= 0 else None for v in np.asarray(arr)]

    def _mix_weight() -> list[float | None]:
        arr = result.get("mix_weight_delivered")
        if arr is None:
            return [None] * n
        a = np.asarray(arr, dtype=np.float64)
        return [None if np.isnan(v) else float(v) for v in a]

    return StateSensitivities.from_kwargs(
        orbit_id=orbit_ids,
        object_id=object_ids,
        epochs=Epochs.from_kwargs(mjd=epochs_arr, scale="tdb").to_scale(request_scale),
        stm=stm_col,
        stt=stt_col,
        resolved_kind=resolved_kind_col,
        mix_n_components_total=_mix_int("mix_n_components_total"),
        mix_weight_delivered=_mix_weight(),
        mix_n_failed=_mix_int("mix_n_failed"),
        mix_n_unresolved=_mix_int("mix_n_unresolved"),
        mix_n_curvature_refused=_mix_int("mix_n_curvature_refused"),
        mix_n_sky_linearization_refused=_mix_int("mix_n_sky_linearization_refused"),
    )


def _source_rows(status: OrbitStatuses, n_rows: int) -> np.ndarray:
    """For each of the ``n_rows`` state rows, the index of the input orbit it
    belongs to, read from the engine's per-orbit blocks.

    A delivered orbit's rows are the block ``[first_row, first_row +
    num_rows)`` of the flat table; a failed orbit has none. Every row must
    lie in exactly one block: anything else means the table and the status
    disagree, and a state carrying another orbit's forces would be worse
    than no state.
    """
    source = np.full(n_rows, -1, dtype=np.int64)
    for index, (outcome, first, num) in enumerate(
        zip(
            status.outcome.to_pylist(),
            status.first_row.to_pylist(),
            status.num_rows.to_pylist(),
            strict=True,
        )
    ):
        if outcome != OrbitOutcome.DELIVERED.value or not num:
            continue
        block = source[first : first + num]
        if first < 0 or first + num > n_rows or (block >= 0).any():
            raise RuntimeError(
                f"orbit {index}: the engine reports rows [{first}, {first + num}) of "
                f"{n_rows}, which overlap another orbit or leave the table"
            )
        block[:] = index
    if (source < 0).any():
        raise RuntimeError(
            f"the engine delivered state row {int(np.flatnonzero(source < 0)[0])} "
            "that belongs to no input orbit"
        )
    return source


def _build_cartesian_orbits(
    result: dict[str, Any],
    request_epochs: Epochs,
    carried: dict[str, qv.Table],
) -> CartesianOrbits:
    """Build CartesianOrbits from the Rust result dict.

    ``carried`` holds, row for row, the force and photometry sub-tables of the
    input orbits the rows came from (:func:`~empyrean._convert.carried_values`).

    The states are the requested propagation instants (orbit-major; a
    failed or short orbit simply delivers fewer rows), so each row's
    ``epochs`` sub-table echoes the caller's own supplied value in the
    caller's scale, matched by value against the engine's TDB return,
    never a round-trip of that TDB number back through a conversion.
    """
    m = len(result["epochs"])

    out_epochs = _echo_epochs(np.asarray(result["epochs"]), request_epochs)
    out_x = np.asarray(result["x"])
    out_y = np.asarray(result["y"])
    out_z = np.asarray(result["z"])
    out_vx = np.asarray(result["vx"])
    out_vy = np.asarray(result["vy"])
    out_vz = np.asarray(result["vz"])
    out_frames = np.asarray(result["frames"])
    out_origins = np.asarray(result["origins"])
    out_covariances = np.asarray(result["covariances"])
    out_has_cov = np.asarray(result["has_covariance"])
    out_orbit_ids = result["orbit_ids"]
    out_object_ids = result["object_ids"]

    # Build frame attribute (all rows should have the same frame)
    from empyrean.coordinates.enums import Frame as FrameEnum

    frame = int_to_frame(int(out_frames[0])) if m > 0 else FrameEnum.ICRF

    # Build origin column
    origin_strs = [naif_to_origin(int(o)) for o in out_origins]

    # Build covariance
    if out_has_cov.any():
        # A row the engine delivered without a covariance (no covariance
        # declared, or the row refused it) is null in every column, never a
        # zero matrix.
        cov = CartesianCovariance.from_matrix(out_covariances)
        if not out_has_cov.all():
            cov = CartesianCovariance.from_kwargs(
                **{
                    name: pa.array(
                        cov.column(name).to_numpy(zero_copy_only=False),
                        mask=~out_has_cov.astype(bool),
                    )
                    for name in cov._cov_names
                }
            )
    else:
        cov = None

    frame_value = frame.value if hasattr(frame, "value") else frame
    if cov is not None:
        cart_coords = CartesianCoordinates.from_kwargs(
            epochs=out_epochs,
            x=out_x,
            y=out_y,
            z=out_z,
            vx=out_vx,
            vy=out_vy,
            vz=out_vz,
            frame=frame_value,
            origin=origin_strs,
            covariance=cov,
        )
    else:
        cart_coords = CartesianCoordinates.from_kwargs(
            epochs=out_epochs,
            x=out_x,
            y=out_y,
            z=out_z,
            vx=out_vx,
            vy=out_vy,
            vz=out_vz,
            frame=frame_value,
            origin=origin_strs,
        )

    # Convert empty strings to None for nullable object_id
    object_id_list = [s if s else None for s in out_object_ids]

    orbits_kwargs: dict[str, Any] = {
        "orbit_id": out_orbit_ids,
        "object_id": object_id_list,
        "coordinates": cart_coords,
        **carried,
    }

    # The propagated packed joint. `coordinates.covariance` above is only the
    # derived state block: propagation generates state-parameter correlation
    # even from a block-diagonal input, so a chained run built on the 6x6
    # alone is a tighter claim than this leg supports. Attached only when the
    # engine produced a joint: a gravity-only or parameter-free orbit leaves
    # the column unset rather than carrying rows of zeros.
    joint = joint_from_result(result)
    if joint is not None:
        orbits_kwargs["covariance"] = joint

    return CartesianOrbits.from_kwargs(**orbits_kwargs)


def _nullable_float(values: np.ndarray) -> pa.Array | np.ndarray:
    """Convert a list of floats to a pyarrow array with NaN -> null."""
    arr = np.asarray(values, dtype=np.float64)
    mask = np.isnan(arr)
    if mask.any():
        return pa.array(arr, type=pa.float64(), mask=mask)
    return arr


def _nullable_str_list(values: Sequence[str | None]) -> list[str | None]:
    """Convert a list of strings to a list with empty string -> None."""
    return [s if s else None for s in values]


# Integer codes of the C ABI's flat event row, and their labels. A code
# outside a table is refused.
_CONTACT_KIND = {0: "surface", 1: "atmospheric_entry"}
_SAMPLE_METHOD = {0: "sigma_point", 1: "monte_carlo"}
_CONTACT_SURFACE = {0: "ellipsoid", 1: "sphere"}
_UNATTRIBUTED_REASON = {
    0: "no_nominal_close_approach",
    1: "inside_nominal_capture",
    2: "encounter_withheld",
}
_EPISODE_STATUS = {
    0: "monte_carlo",
    1: "withheld_not_an_estimator",
    2: "withheld_no_resolved_draw",
}
_EXPANSION_VALIDITY = {
    0: "assessed",
    1: "no_curvature_propagated",
    2: "curvature_not_retained",
    3: "assessment_failed",
    4: "position_block_not_positive_definite",
    5: "velocity_block_not_positive_definite",
    6: "both_blocks_not_positive_definite",
}
_KNOWN_EVENT_TYPES = frozenset(
    {
        "close_approach_start",
        "close_approach_end",
        "periapsis",
        "impact",
        "surface_exit",
        "possible_impact",
        "sampled_contact_outside_encounters",
        "atmospheric_entry",
        "atmospheric_exit",
        "capture_start",
        "capture_end",
        "captured_at_epoch",
        "capture_episode",
        "capture_periapsis",
        "shadow_entry",
        "shadow_exit",
        "covariance_regime_change",
        "high_sensitivity",
        "chaotic_region",
        "high_nonlinearity",
        "keyhole",
        "bifurcation",
        "central_periapse",
        "ephemeris_overlap",
        "nominal_encounter",
    }
)


def _build_events(result: dict[str, Any], request_scale: str) -> Events:
    """Build Events container from the Rust result dict.

    Detected events are instants the engine found, so each table's
    ``epochs`` sub-table is converted from the engine's TDB into the
    caller's ``request_scale``.

    The Rust extension returns a single flat events sub-dict with an
    ``event_types`` discriminator column carrying ``distance_au`` /
    ``distance_km`` / ``relative_velocity_au_day``. We dispatch each row
    into the appropriate per-subtype quivr table. Subtype-specific fields
    that the flat schema *does* carry are read across (e.g. the atmospheric
    entry altitude rides in ``distance_km``); fields it does not carry
    (latitude / longitude on impacts, jacobi constants on captures,
    illumination on shadow events) are filled with NaN / null.
    """
    ev = result.get("events")
    if ev is None or len(ev["event_types"]) == 0:
        # No events: every sub-table is empty, and each carries the
        # caller's request scale (D9) rather than the carrier default.
        return Events(
            summary=_empty_in_scale(EventSummary, request_scale),
            close_approach_starts=_empty_in_scale(CloseApproachStarts, request_scale),
            close_approach_ends=_empty_in_scale(CloseApproachEnds, request_scale),
            periapses=_empty_in_scale(Periapses, request_scale),
            impacts=_empty_in_scale(Impacts, request_scale),
            possible_impacts=_empty_in_scale(PossibleImpacts, request_scale),
            atmospheric_entries=_empty_in_scale(AtmosphericEntries, request_scale),
            atmospheric_exits=_empty_in_scale(AtmosphericExits, request_scale),
            capture_starts=_empty_in_scale(CaptureStarts, request_scale),
            capture_ends=_empty_in_scale(CaptureEnds, request_scale),
            shadow_entries=_empty_in_scale(ShadowEntries, request_scale),
            shadow_exits=_empty_in_scale(ShadowExits, request_scale),
            covariance_regime_changes=_empty_in_scale(CovarianceRegimeChanges, request_scale),
            surface_exits=_empty_in_scale(SurfaceExits, request_scale),
            sampled_contacts_outside_encounters=_empty_in_scale(
                SampledContactsOutsideEncounters, request_scale
            ),
            captured_at_epochs=_empty_in_scale(CapturedAtEpochs, request_scale),
            capture_episodes=_empty_in_scale(CaptureEpisodes, request_scale),
            capture_periapses=_empty_in_scale(CapturePeriapses, request_scale),
            high_sensitivities=_empty_in_scale(HighSensitivities, request_scale),
            chaotic_regions=_empty_in_scale(ChaoticRegions, request_scale),
            high_nonlinearities=_empty_in_scale(HighNonlinearities, request_scale),
            keyholes=_empty_in_scale(Keyholes, request_scale),
            bifurcations=_empty_in_scale(Bifurcations, request_scale),
            central_periapses=_empty_in_scale(CentralPeriapses, request_scale),
            ephemeris_overlaps=_empty_in_scale(EphemerisOverlaps, request_scale),
            nominal_encounters=_empty_in_scale(NominalEncounters, request_scale),
        )

    orbit_ids = list(ev["orbit_ids"])
    object_ids = list(ev["object_ids"])
    event_types = list(ev["event_types"])
    bodies = list(ev["bodies"])
    epochs = np.asarray(ev["epochs"], dtype=np.float64)
    distance_au = np.asarray(ev["distance_au"], dtype=np.float64)
    distance_km = np.asarray(ev["distance_km"], dtype=np.float64)
    rel_v = np.asarray(ev["relative_velocity_au_day"], dtype=np.float64)
    # Subtype payload columns the C ABI now carries (NaN / -1 sentinels on
    # rows the field doesn't apply to). `.get` with a sentinel fallback so
    # older result dicts (pre-extension) still load.
    n_all = len(event_types)

    def _ev_f(key: str) -> np.ndarray:
        return np.asarray(ev.get(key, np.full(n_all, np.nan)), dtype=np.float64)

    two_body_energy = _ev_f("two_body_energy")
    jacobi = _ev_f("jacobi_constant")
    jacobi_sigma = _ev_f("jacobi_constant_sigma")
    jacobi_l1 = _ev_f("jacobi_constant_l1")
    jacobi_l2 = _ev_f("jacobi_constant_l2")
    n_periapses = np.asarray(ev.get("n_periapses", np.full(n_all, -1)), dtype=np.int32)
    impact_lat = _ev_f("impact_latitude_deg")
    impact_lon = _ev_f("impact_longitude_deg")
    impact_alt = _ev_f("impact_altitude_km")
    shadow_fraction = _ev_f("shadow_fraction")
    illumination = _ev_f("illumination")
    relative_x = _ev_f("relative_x")
    relative_y = _ev_f("relative_y")
    relative_z = _ev_f("relative_z")
    relative_vx = _ev_f("relative_vx")
    relative_vy = _ev_f("relative_vy")
    relative_vz = _ev_f("relative_vz")
    pi_effective_radius_au = _ev_f("effective_radius_au")
    pi_effective_radius_km = _ev_f("effective_radius_km")
    pi_sigma_distance_au = _ev_f("sigma_distance_au")
    pi_ip_linear = _ev_f("ip_linear")
    pi_ip_second_order = _ev_f("ip_second_order")
    pi_nonlinearity = _ev_f("nonlinearity")
    pi_ip_agm = _ev_f("ip_agm")
    pi_ip_mc = _ev_f("ip_mc")
    previous_kind = np.asarray(ev.get("previous_kind", np.full(n_all, -1)), dtype=np.int64)
    regime_resolved_kind = np.asarray(
        ev.get("regime_resolved_kind", np.full(n_all, -1)), dtype=np.int64
    )
    kappa = _ev_f("kappa")
    threshold_below = _ev_f("threshold_below")
    threshold_above = _ev_f("threshold_above")

    # Cross-cutting summary table: every event lands here.
    summary = EventSummary.from_kwargs(
        orbit_id=orbit_ids,
        object_id=_nullable_str_list(object_ids),
        event_type=event_types,
        body=bodies,
        epochs=Epochs.from_kwargs(mjd=epochs, scale="tdb").to_scale(request_scale),
    )

    # Filter helpers ---------------------------------------------------
    def _idx(tag: str) -> list[int]:
        return [i for i, t in enumerate(event_types) if t == tag]

    def _str(values: Sequence[str], idx: list[int]) -> list[str]:
        return [values[i] for i in idx]

    def _str_opt(values: Sequence[str], idx: list[int]) -> list[str | None]:
        return [values[i] if values[i] else None for i in idx]

    def _arr(values: np.ndarray, idx: list[int]) -> np.ndarray:
        return values[idx] if len(idx) > 0 else np.zeros(0, dtype=values.dtype)

    def _ev_epochs(idx: list[int]) -> Epochs:
        """The event epochs for ``idx`` as an :class:`Epochs` sub-table in
        the caller's request scale (converted from the engine's TDB)."""
        return Epochs.from_kwargs(mjd=_arr(epochs, idx), scale="tdb").to_scale(request_scale)

    def _common(tag: str, cls: type[_EventTableT]) -> _EventTableT:
        idx = _idx(tag)
        if not idx:
            return _empty_in_scale(cls, request_scale)
        return cls.from_kwargs(
            orbit_id=_str(orbit_ids, idx),
            object_id=_str_opt(object_ids, idx),
            body=_str(bodies, idx),
            epochs=_ev_epochs(idx),
            distance_au=_arr(distance_au, idx),
            distance_km=_arr(distance_km, idx),
        )

    close_approach_starts = _common("close_approach_start", CloseApproachStarts)
    close_approach_ends = _common("close_approach_end", CloseApproachEnds)

    # Periapses carry relative state vectors wired through the C ABI.
    per_idx = _idx("periapsis")
    if per_idx:
        periapses = Periapses.from_kwargs(
            orbit_id=_str(orbit_ids, per_idx),
            object_id=_str_opt(object_ids, per_idx),
            body=_str(bodies, per_idx),
            epochs=_ev_epochs(per_idx),
            distance_au=_arr(distance_au, per_idx),
            distance_km=_arr(distance_km, per_idx),
            relative_velocity_au_day=_arr(rel_v, per_idx),
            relative_x=_arr(relative_x, per_idx),
            relative_y=_arr(relative_y, per_idx),
            relative_z=_arr(relative_z, per_idx),
            relative_vx=_arr(relative_vx, per_idx),
            relative_vy=_arr(relative_vy, per_idx),
            relative_vz=_arr(relative_vz, per_idx),
        )
    else:
        periapses = _empty_in_scale(Periapses, request_scale)

    # Impacts: planetodetic surface-intercept lat/lon/alt now carried by
    # the flat schema (NaN -> null where the impact geometry was
    # unresolved).
    imp_idx = _idx("impact")
    if imp_idx:
        impacts = Impacts.from_kwargs(
            orbit_id=_str(orbit_ids, imp_idx),
            object_id=_str_opt(object_ids, imp_idx),
            body=_str(bodies, imp_idx),
            epochs=_ev_epochs(imp_idx),
            latitude_deg=_nullable_float(_arr(impact_lat, imp_idx)),
            longitude_deg=_nullable_float(_arr(impact_lon, imp_idx)),
            altitude_km=_nullable_float(_arr(impact_alt, imp_idx)),
            # Body-relative impact speed carried by the flat schema
            # (same column the periapses / atmospheric entries read);
            # NaN -> null where the ABI did not resolve a velocity.
            relative_velocity_au_day=_nullable_float(_arr(rel_v, imp_idx)),
        )
    else:
        impacts = _empty_in_scale(Impacts, request_scale)

    # Possible impacts: probabilistic fields not in the flat schema.
    pi_idx = _idx("possible_impact")
    if pi_idx:
        # PossibleImpact probability payload is wired through the C ABI.
        # ip_second_order / nonlinearity / ip_agm / ip_mc are absent
        # (NaN on the flat row) unless the matching uncertainty method
        # ran; they are the nullable columns and marshal to Arrow **null**,
        # matching compute_impact_probabilities' encoding, so
        # `row.ip_agm is None` is a true test for "AGM did not run"
        # rather than a false positive on every row. ip_linear /
        # effective_radius / sigma_distance are always populated and stay
        # dense.
        possible_impacts = PossibleImpacts.from_kwargs(
            orbit_id=_str(orbit_ids, pi_idx),
            object_id=_str_opt(object_ids, pi_idx),
            body=_str(bodies, pi_idx),
            epochs=_ev_epochs(pi_idx),
            miss_distance_au=_arr(distance_au, pi_idx),
            miss_distance_km=_arr(distance_km, pi_idx),
            effective_radius_au=_arr(pi_effective_radius_au, pi_idx),
            effective_radius_km=_arr(pi_effective_radius_km, pi_idx),
            sigma_distance_au=_arr(pi_sigma_distance_au, pi_idx),
            ip_linear=_arr(pi_ip_linear, pi_idx),
            relative_velocity_au_day=_arr(rel_v, pi_idx),
            ip_second_order=_nullable_float(_arr(pi_ip_second_order, pi_idx)),
            nonlinearity=_nullable_float(_arr(pi_nonlinearity, pi_idx)),
            ip_agm=_nullable_float(_arr(pi_ip_agm, pi_idx)),
            ip_mc=_nullable_float(_arr(pi_ip_mc, pi_idx)),
        )
    else:
        possible_impacts = _empty_in_scale(PossibleImpacts, request_scale)

    # Atmospheric entries: distance_au is the body-CENTER crossing
    # distance (the Karman radius), NOT an altitude. The true altitude
    # above the reference ellipsoid and the surface lat/lon come from the
    # planetodetic ground track (impact_altitude_km / impact_*_deg on the
    # flat event), NaN -> null when the ground track is unresolved. The
    # entry speed rides in relative_velocity_au_day.
    ae_idx = _idx("atmospheric_entry")
    if ae_idx:
        atmospheric_entries = AtmosphericEntries.from_kwargs(
            orbit_id=_str(orbit_ids, ae_idx),
            object_id=_str_opt(object_ids, ae_idx),
            body=_str(bodies, ae_idx),
            epochs=_ev_epochs(ae_idx),
            distance_au=_arr(distance_au, ae_idx),
            altitude_km=_nullable_float(_arr(impact_alt, ae_idx)),
            relative_velocity_au_day=_nullable_float(_arr(rel_v, ae_idx)),
            latitude_deg=_nullable_float(_arr(impact_lat, ae_idx)),
            longitude_deg=_nullable_float(_arr(impact_lon, ae_idx)),
        )
    else:
        atmospheric_entries = _empty_in_scale(AtmosphericEntries, request_scale)

    def _simple_entry_exit(tag: str, cls: type[_EventTableT]) -> _EventTableT:
        idx = _idx(tag)
        if not idx:
            return _empty_in_scale(cls, request_scale)
        return cls.from_kwargs(
            orbit_id=_str(orbit_ids, idx),
            object_id=_str_opt(object_ids, idx),
            body=_str(bodies, idx),
            epochs=_ev_epochs(idx),
            distance_au=_arr(distance_au, idx),
        )

    atmospheric_exits = _simple_entry_exit("atmospheric_exit", AtmosphericExits)

    # Capture starts/ends: two-body energy + CR3BP Jacobi constants (and
    # the escape periapsis count) now carried by the flat schema.
    def _capture(tag: str, cls: type[_EventTableT], with_n_periapses: bool = False) -> _EventTableT:
        idx = _idx(tag)
        if not idx:
            return _empty_in_scale(cls, request_scale)
        kwargs: dict[str, Any] = {
            "orbit_id": _str(orbit_ids, idx),
            "object_id": _str_opt(object_ids, idx),
            "body": _str(bodies, idx),
            "epochs": _ev_epochs(idx),
            "distance_au": _arr(distance_au, idx),
            "distance_km": _arr(distance_km, idx),
            "relative_velocity_au_day": _arr(rel_v, idx),
            "two_body_energy": _arr(two_body_energy, idx),
            "jacobi_constant": _nullable_float(_arr(jacobi, idx)),
            "jacobi_constant_sigma": _nullable_float(_arr(jacobi_sigma, idx)),
            "jacobi_constant_l1": _nullable_float(_arr(jacobi_l1, idx)),
            "jacobi_constant_l2": _nullable_float(_arr(jacobi_l2, idx)),
        }
        if with_n_periapses:
            kwargs["n_periapses"] = _arr(n_periapses, idx)
        return cls.from_kwargs(**kwargs)

    capture_starts = _capture("capture_start", CaptureStarts)
    capture_ends = _capture("capture_end", CaptureEnds, with_n_periapses=True)

    # Shadow events: shadow_fraction / illumination are carried through the
    # C ABI.
    def _shadow(tag: str, cls: type[_EventTableT]) -> _EventTableT:
        idx = _idx(tag)
        if not idx:
            return _empty_in_scale(cls, request_scale)
        return cls.from_kwargs(
            orbit_id=_str(orbit_ids, idx),
            object_id=_str_opt(object_ids, idx),
            body=_str(bodies, idx),
            epochs=_ev_epochs(idx),
            shadow_fraction=_arr(shadow_fraction, idx),
            illumination=_arr(illumination, idx),
        )

    shadow_entries = _shadow("shadow_entry", ShadowEntries)
    shadow_exits = _shadow("shadow_exit", ShadowExits)

    # Covariance-regime-change events: the UncertaintyMethod.AUTO audit
    # trail (linear <-> second-order transitions at CA-window boundaries).
    # Kind codes: -1 = not applicable, else EMPYREAN_COVARIANCE_KIND_*.
    def _kind_label(code: int) -> str | None:
        return _KIND_BY_CODE[int(code)].value if int(code) >= 0 else None

    crc_idx = _idx("covariance_regime_change")
    if crc_idx:
        covariance_regime_changes = CovarianceRegimeChanges.from_kwargs(
            orbit_id=_str(orbit_ids, crc_idx),
            object_id=_str_opt(object_ids, crc_idx),
            body=_str_opt(bodies, crc_idx),
            epochs=_ev_epochs(crc_idx),
            previous_kind=[_kind_label(c) for c in _arr(previous_kind, crc_idx)],
            resolved_kind=[_kind_label(c) for c in _arr(regime_resolved_kind, crc_idx)],
            kappa=_nullable_float(_arr(kappa, crc_idx)),
            threshold_below=_nullable_float(_arr(threshold_below, crc_idx)),
            threshold_above=_nullable_float(_arr(threshold_above, crc_idx)),
        )
    else:
        covariance_regime_changes = _empty_in_scale(CovarianceRegimeChanges, request_scale)

    # ── Surface egress, sampled contacts, capture records, diagnostics ──
    # Coded fields arrive as the C ABI's integer codes (-1 = not
    # applicable); a code this build has no name for is refused, never
    # relabelled.
    def _ev_i(key: str, fill: int = -1) -> np.ndarray:
        return np.asarray(ev.get(key, np.full(n_all, fill)), dtype=np.int64)

    def _label(table: dict[int, str], code: int, what: str) -> str:
        try:
            return table[int(code)]
        except KeyError:
            raise ValueError(f"engine returned an unknown {what} code: {int(code)}") from None

    def _label_opt(table: dict[int, str], code: int, what: str) -> str | None:
        return None if int(code) == -1 else _label(table, code, what)

    def _nullable_int(values: np.ndarray, idx: list[int]) -> pa.Array:
        sel = _arr(values, idx)
        return pa.array(sel.tolist(), type=pa.int64(), mask=(sel < 0))

    details = list(ev.get("detail", [""] * n_all))
    capture_criterion = list(ev.get("capture_criterion", [""] * n_all))
    episode_start = _ev_f("episode_start_mjd_tdb")
    end_epoch = _ev_f("end_epoch_mjd_tdb")
    starts_captured = _ev_i("starts_captured")
    episode_method = _ev_i("episode_method")
    episode_status = _ev_i("episode_status")
    episode_probability = _ev_f("episode_probability")
    episode_interval_lo = _ev_f("episode_interval_lo")
    episode_interval_hi = _ev_f("episode_interval_hi")
    contact_surface = _ev_i("contact_surface")
    sample_method = _ev_i("sample_method")
    contact_kind = _ev_i("contact_kind")
    member_index = _ev_i("member_index")
    drawn = _ev_i("drawn")
    unattributed_reason = _ev_i("unattributed_reason")
    reason_start = _ev_f("reason_start_mjd_tdb")
    reason_end = _ev_f("reason_end_mjd_tdb")
    periapsis_probability = _ev_f("periapsis_probability")
    validity_kind = _ev_i("validity_kind")
    validity_index = _ev_f("validity_index")
    validity_bound = _ev_f("validity_bound")
    diagnostic_value = _ev_f("diagnostic_value")
    diagnostic_threshold = _ev_f("diagnostic_threshold")
    keyhole_width_km = _ev_f("keyhole_width_km")
    periapsis_below_surface = _ev_i("periapsis_below_surface")
    plane_region = _ev_i("plane_region")
    plane_disc_refusal = _ev_i("plane_disc_refusal")
    plane_state_point = _ev_i("plane_state_point")

    se_idx = _idx("surface_exit")
    if se_idx:
        surface_exits = SurfaceExits.from_kwargs(
            orbit_id=_str(orbit_ids, se_idx),
            object_id=_str_opt(object_ids, se_idx),
            body=_str(bodies, se_idx),
            epochs=_ev_epochs(se_idx),
            latitude_deg=_nullable_float(_arr(impact_lat, se_idx)),
            longitude_deg=_nullable_float(_arr(impact_lon, se_idx)),
            altitude_km=_nullable_float(_arr(impact_alt, se_idx)),
            relative_velocity_au_day=_nullable_float(_arr(rel_v, se_idx)),
        )
    else:
        surface_exits = _empty_in_scale(SurfaceExits, request_scale)

    sc_idx = _idx("sampled_contact_outside_encounters")
    if sc_idx:
        sampled_contacts_outside_encounters = SampledContactsOutsideEncounters.from_kwargs(
            orbit_id=_str(orbit_ids, sc_idx),
            object_id=_str_opt(object_ids, sc_idx),
            body=_str(bodies, sc_idx),
            epochs=_ev_epochs(sc_idx),
            distance_au=_arr(distance_au, sc_idx),
            distance_km=_arr(distance_km, sc_idx),
            relative_velocity_au_day=_arr(rel_v, sc_idx),
            relative_x=_arr(relative_x, sc_idx),
            relative_y=_arr(relative_y, sc_idx),
            relative_z=_arr(relative_z, sc_idx),
            relative_vx=_arr(relative_vx, sc_idx),
            relative_vy=_arr(relative_vy, sc_idx),
            relative_vz=_arr(relative_vz, sc_idx),
            contact_kind=[
                _label(_CONTACT_KIND, c, "contact kind") for c in _arr(contact_kind, sc_idx)
            ],
            sample_method=[
                _label(_SAMPLE_METHOD, c, "sample method") for c in _arr(sample_method, sc_idx)
            ],
            member_index=_arr(member_index, sc_idx),
            drawn=_arr(drawn, sc_idx),
            reason=[
                _label(_UNATTRIBUTED_REASON, c, "unattributed contact reason")
                for c in _arr(unattributed_reason, sc_idx)
            ],
            reason_start_mjd_tdb=_nullable_float(_arr(reason_start, sc_idx)),
            reason_end_mjd_tdb=_nullable_float(_arr(reason_end, sc_idx)),
        )
    else:
        sampled_contacts_outside_encounters = _empty_in_scale(
            SampledContactsOutsideEncounters, request_scale
        )

    ca_idx = _idx("captured_at_epoch")
    if ca_idx:
        captured_at_epochs = CapturedAtEpochs.from_kwargs(
            orbit_id=_str(orbit_ids, ca_idx),
            object_id=_str_opt(object_ids, ca_idx),
            body=_str(bodies, ca_idx),
            epochs=_ev_epochs(ca_idx),
            distance_au=_arr(distance_au, ca_idx),
            distance_km=_arr(distance_km, ca_idx),
            two_body_energy=_arr(two_body_energy, ca_idx),
            criterion=[capture_criterion[i] for i in ca_idx],
        )
    else:
        captured_at_epochs = _empty_in_scale(CapturedAtEpochs, request_scale)

    ep_idx = _idx("capture_episode")
    if ep_idx:
        capture_episodes = CaptureEpisodes.from_kwargs(
            orbit_id=_str(orbit_ids, ep_idx),
            object_id=_str_opt(object_ids, ep_idx),
            body=_str(bodies, ep_idx),
            epochs=_ev_epochs(ep_idx),
            end_mjd_tdb=_nullable_float(_arr(end_epoch, ep_idx)),
            starts_captured=[bool(c == 1) for c in _arr(starts_captured, ep_idx)],
            method=[_kind_label(c) for c in _arr(episode_method, ep_idx)],
            n_periapses=_arr(n_periapses, ep_idx),
            probability_status=[
                _label(_EPISODE_STATUS, c, "episode probability status")
                for c in _arr(episode_status, ep_idx)
            ],
            probability=_nullable_float(_arr(episode_probability, ep_idx)),
            interval_lo=_nullable_float(_arr(episode_interval_lo, ep_idx)),
            interval_hi=_nullable_float(_arr(episode_interval_hi, ep_idx)),
            contact_surface=[
                _label_opt(_CONTACT_SURFACE, c, "contact surface")
                for c in _arr(contact_surface, ep_idx)
            ],
            sample_method=[
                _label_opt(_SAMPLE_METHOD, c, "sample method") for c in _arr(sample_method, ep_idx)
            ],
            tally_impactors=_nullable_int(_ev_i("tally_impactors"), ep_idx),
            tally_atmospheric_entries=_nullable_int(_ev_i("tally_atmospheric_entries"), ep_idx),
            tally_periapsis_misses=_nullable_int(_ev_i("tally_periapsis_misses"), ep_idx),
            tally_wide_misses=_nullable_int(_ev_i("tally_wide_misses"), ep_idx),
            tally_absorbed=_nullable_int(_ev_i("tally_absorbed"), ep_idx),
            tally_unresolved=_nullable_int(_ev_i("tally_unresolved"), ep_idx),
            tally_failed=_nullable_int(_ev_i("tally_failed"), ep_idx),
            tally_bound_to_body=_nullable_int(_ev_i("tally_bound_to_body"), ep_idx),
            tally_near_parabolic=_nullable_int(_ev_i("tally_near_parabolic"), ep_idx),
            drawn=_nullable_int(drawn, ep_idx),
        )
    else:
        capture_episodes = _empty_in_scale(CaptureEpisodes, request_scale)

    cp_idx = _idx("capture_periapsis")
    if cp_idx:
        capture_periapses = CapturePeriapses.from_kwargs(
            orbit_id=_str(orbit_ids, cp_idx),
            object_id=_str_opt(object_ids, cp_idx),
            body=_str(bodies, cp_idx),
            epochs=_ev_epochs(cp_idx),
            episode_start_mjd_tdb=_arr(episode_start, cp_idx),
            distance_au=_arr(distance_au, cp_idx),
            distance_km=_arr(distance_km, cp_idx),
            impact_probability=_nullable_float(_arr(periapsis_probability, cp_idx)),
            validity=[
                _label(_EXPANSION_VALIDITY, c, "expansion validity")
                for c in _arr(validity_kind, cp_idx)
            ],
            validity_index=_nullable_float(_arr(validity_index, cp_idx)),
            validity_bound=_nullable_float(_arr(validity_bound, cp_idx)),
        )
    else:
        capture_periapses = _empty_in_scale(CapturePeriapses, request_scale)

    def _diag(tag: str, cls: type[_EventTableT], **cols: Any) -> _EventTableT:
        idx = _idx(tag)
        if not idx:
            return _empty_in_scale(cls, request_scale)
        kwargs: dict[str, Any] = {
            "orbit_id": _str(orbit_ids, idx),
            "object_id": _str_opt(object_ids, idx),
            "epochs": _ev_epochs(idx),
        }
        for name, source in cols.items():
            kwargs[name] = _arr(source, idx) if isinstance(source, np.ndarray) else source(idx)
        return cls.from_kwargs(**kwargs)

    high_sensitivities = _diag(
        "high_sensitivity",
        HighSensitivities,
        sensitivity=diagnostic_value,
        threshold=diagnostic_threshold,
    )
    chaotic_regions = _diag(
        "chaotic_region",
        ChaoticRegions,
        lyapunov_exponent=diagnostic_value,
        threshold=diagnostic_threshold,
    )
    high_nonlinearities = _diag(
        "high_nonlinearity",
        HighNonlinearities,
        index=diagnostic_value,
        threshold=diagnostic_threshold,
    )
    kh_idx = _idx("keyhole")
    if kh_idx:
        keyholes = Keyholes.from_kwargs(
            orbit_id=_str(orbit_ids, kh_idx),
            object_id=_str_opt(object_ids, kh_idx),
            body=_str(bodies, kh_idx),
            epochs=_ev_epochs(kh_idx),
            keyhole_metric=_arr(diagnostic_value, kh_idx),
            keyhole_width_km=_arr(keyhole_width_km, kh_idx),
        )
    else:
        keyholes = _empty_in_scale(Keyholes, request_scale)
    bf_idx = _idx("bifurcation")
    if bf_idx:
        bifurcations = Bifurcations.from_kwargs(
            orbit_id=_str(orbit_ids, bf_idx),
            object_id=_str_opt(object_ids, bf_idx),
            body=_str(bodies, bf_idx),
            epochs=_ev_epochs(bf_idx),
            detail=[details[i] for i in bf_idx],
        )
    else:
        bifurcations = _empty_in_scale(Bifurcations, request_scale)

    # The periapsis about the integration origin names no body; the
    # ephemeris overlap carries the position and velocity differences in the
    # flat row's distance and relative-velocity columns.
    cp_idx2 = _idx("central_periapse")
    if cp_idx2:
        central_periapses = CentralPeriapses.from_kwargs(
            orbit_id=_str(orbit_ids, cp_idx2),
            object_id=_str_opt(object_ids, cp_idx2),
            epochs=_ev_epochs(cp_idx2),
            distance_au=_arr(distance_au, cp_idx2),
            distance_km=_arr(distance_km, cp_idx2),
        )
    else:
        central_periapses = _empty_in_scale(CentralPeriapses, request_scale)
    eo_idx = _idx("ephemeris_overlap")
    if eo_idx:
        ephemeris_overlaps = EphemerisOverlaps.from_kwargs(
            orbit_id=_str(orbit_ids, eo_idx),
            object_id=_str_opt(object_ids, eo_idx),
            body=_str(bodies, eo_idx),
            epochs=_ev_epochs(eo_idx),
            position_delta_au=_arr(distance_au, eo_idx),
            position_delta_km=_arr(distance_km, eo_idx),
            velocity_delta_au_day=_arr(rel_v, eo_idx),
        )
    else:
        ephemeris_overlaps = _empty_in_scale(EphemerisOverlaps, request_scale)

    ne_idx = _idx("nominal_encounter")
    if ne_idx:
        from empyrean._empyrean_rs import _encounter_enum_names

        names = _encounter_enum_names()
        flags = _arr(periapsis_below_surface, ne_idx)
        if np.any(flags < 0):
            raise ValueError("a nominal encounter row carries no periapsis_below_surface flag")
        plane_floats: dict[str, Any] = {
            name: _nullable_float(_arr(_ev_f(name), ne_idx))
            for name in (
                "plane_center_1_km",
                "plane_center_2_km",
                "plane_radius_km",
                "plane_axis_1_x",
                "plane_axis_1_y",
                "plane_axis_1_z",
                "plane_axis_2_x",
                "plane_axis_2_y",
                "plane_axis_2_z",
                "plane_state_crossing_radius_au",
                "plane_state_epoch_mjd_tdb",
                "plane_state_x",
                "plane_state_y",
                "plane_state_z",
                "plane_state_vx",
                "plane_state_vy",
                "plane_state_vz",
            )
        }
        nominal_encounters = NominalEncounters.from_kwargs(
            orbit_id=_str(orbit_ids, ne_idx),
            object_id=_str_opt(object_ids, ne_idx),
            body=_str(bodies, ne_idx),
            epochs=_ev_epochs(ne_idx),
            distance_au=_arr(distance_au, ne_idx),
            distance_km=_arr(distance_km, ne_idx),
            periapsis_below_surface=[bool(v) for v in flags],
            plane_region=[
                _label(names["plane_region"], c, "plane region") for c in _arr(plane_region, ne_idx)
            ],
            plane_disc_refusal=[
                _label_opt(names["disc_refusal"], c, "disc refusal")
                for c in _arr(plane_disc_refusal, ne_idx)
            ],
            plane_state_point=[
                _label_opt(names["plane_state_point"], c, "plane state point")
                for c in _arr(plane_state_point, ne_idx)
            ],
            detail=[details[i] for i in ne_idx],
            **plane_floats,
        )
    else:
        nominal_encounters = _empty_in_scale(NominalEncounters, request_scale)

    # Every event type the engine reports has a table above; a type this
    # build has no table for is refused rather than counted in the summary
    # alone.
    unhandled = sorted(set(event_types) - _KNOWN_EVENT_TYPES)
    if unhandled:
        raise ValueError(f"engine returned event types this build cannot place: {unhandled}")

    return Events(
        summary=summary,
        close_approach_starts=close_approach_starts,
        close_approach_ends=close_approach_ends,
        periapses=periapses,
        impacts=impacts,
        possible_impacts=possible_impacts,
        atmospheric_entries=atmospheric_entries,
        atmospheric_exits=atmospheric_exits,
        capture_starts=capture_starts,
        capture_ends=capture_ends,
        shadow_entries=shadow_entries,
        shadow_exits=shadow_exits,
        covariance_regime_changes=covariance_regime_changes,
        surface_exits=surface_exits,
        sampled_contacts_outside_encounters=sampled_contacts_outside_encounters,
        captured_at_epochs=captured_at_epochs,
        capture_episodes=capture_episodes,
        capture_periapses=capture_periapses,
        high_sensitivities=high_sensitivities,
        chaotic_regions=chaotic_regions,
        high_nonlinearities=high_nonlinearities,
        keyholes=keyholes,
        bifurcations=bifurcations,
        central_periapses=central_periapses,
        ephemeris_overlaps=ephemeris_overlaps,
        nominal_encounters=nominal_encounters,
    )
