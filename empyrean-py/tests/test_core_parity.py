"""Cross-channel parity: empyrean-core (oracle) vs the empyrean-py channel.

Companion to :mod:`test_no_silent_drops`. That test walks the channel's
output columns for *nulls*; it is structurally blind to a dropped field
the channel backfills with a non-null **sentinel** (``0.0``). This test
closes that gap by comparing the channel's values, field by field, against
**empyrean-core**, the only layer that still carries every field (it reads
villeneuve directly, upstream of the C-ABI chokepoint). Any field core
populates that the channel drops, NaNs, or hardcodes to ``0.0`` is a C-ABI
contract violation, caught here as a value mismatch with no
"expected-populated" list to maintain.

The two channels can't run in one process (empyrean-sys links a prebuilt
``libempyrean`` dylib with its own statically-linked engine, while
empyrean-core compiles a second copy, a dual-engine init hazard), so the
oracle is a **committed fixture**: ``tests/fixtures/core_parity_oracle.json``,
a flat ``"<scenario>/<op>/<table>/<index>/<field>" -> scalar`` projection
emitted by ``empyrean-core``'s ``parity-oracle`` binary over the same
manifest scenarios this test runs through empyrean-py. Regenerate it with::

    cd empyrean-core && cargo run --features validate --bin parity-oracle -- \\
      --manifest ../empyrean/empyrean-py/tests/fixtures/parity_manifest.json \\
      --output ../empyrean/empyrean-py/tests/fixtures/core_parity_oracle.json

Cross-channel parity design:

- Both sides start from **byte-identical** inputs, each scenario an object's
  own published solution (``input_cov``: the state and the full joint, with
  the published non-gravitational point values; no covariance here is made
  up), and run identical physics (ForceModelTier.Standard, all event
  detectors on), so any value divergence is a marshaling fault, not a
  physics difference.
- Events are bucketed by sub-table and sorted by epoch so the per-table
  index aligns across channels; epoch is an **alignment check** (a large Δ
  means the event streams diverged, which fails hard rather than comparing
  mismatched pairs).
- Known C-ABI drops go in :data:`KNOWN_DROPS` keyed ``(table, field)`` with a
  reason. The list is **reverse-enforced**: if every occurrence of a
  listed field starts matching core (the drop was fixed), the entry is stale
  and the test fails to force its removal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import empyrean
import numpy as np
from empyrean import (
    Epochs,
    NonGravParams,
    Origin,
    UncertaintyMethod,
    compute_b_planes,
    compute_impact_probabilities,
    generate_ephemeris,
)
from empyrean.coordinates.coordinates import CometaryCoordinates
from empyrean.observers.observers import Observers
from empyrean.orbits.joint import (
    AssertedSource,
    CovarianceKind,
    JointFunctional,
    JointProvenance,
    JointQuality,
    PackedJoint,
    PackedJoints,
)
from empyrean.orbits.orbits import CometaryOrbits

_DATA = Path(__file__).parent / "fixtures"
ORACLE_PATH = _DATA / "core_parity_oracle.json"
MANIFEST_PATH = _DATA / "parity_manifest.json"

# ── Shared manifest: single source of truth across all channels ─────
#
# Scenarios (fixture inputs), known_drops (allow-list), and tolerances all
# live in parity_manifest.json and are consumed identically by the core
# oracle (parity-oracle.rs), this test, the wrapper test, and the cli test.
# Add a scenario / drop ONCE there and every channel picks it up.

_MANIFEST = json.loads(MANIFEST_PATH.read_text())

SCENARIOS: dict[str, dict] = {}
for _s in _MANIFEST["scenarios"]:
    _g = _s["grid"]
    SCENARIOS[_s["name"]] = {
        "published": _s,
        "grid": [_g["start"] + _g["step"] * i for i in range(_g["n"])],
        "ip_end": _s["ip_end_mjd"],
        "eph_obs_code": _s.get("ephemeris_obs_code"),
        "eph_epochs": _s.get("ephemeris_epochs", []),
    }

# Per event sub-table, the value columns to compare (epoch handled
# separately, as an alignment check). Field names match the parity-oracle
# emission exactly.
TABLE_FIELDS: dict[str, list[str]] = {
    "close_approach_starts": ["distance_au", "distance_km"],
    "close_approach_ends": ["distance_au", "distance_km"],
    "periapses": [
        "distance_au",
        "distance_km",
        "relative_velocity_au_day",
        "relative_x",
        "relative_y",
        "relative_z",
        "relative_vx",
        "relative_vy",
        "relative_vz",
    ],
    "impacts": ["latitude_deg", "longitude_deg", "altitude_km"],
    "atmospheric_entries": ["distance_au"],
    "atmospheric_exits": ["distance_au"],
    "shadow_entries": ["shadow_fraction", "illumination"],
    "shadow_exits": ["shadow_fraction", "illumination"],
    "possible_impacts": [
        "miss_distance_au",
        "miss_distance_km",
        "effective_radius_au",
        "effective_radius_km",
        "sigma_distance_au",
        "ip_linear",
        "relative_velocity_au_day",
        "ip_second_order",
        "nonlinearity",
        "ip_agm",
        "ip_mc",
    ],
}

# Standalone-op field lists (op -> comparable columns). These ops are fully
# wired through the C ABI, positive controls where the channel must match
# core exactly. The standalone compute_impact_probabilities path carrying
# effective_radius / sigma_distance is the direct contrast to the events
# path zeroing them.
IP_FIELDS = [
    "miss_distance_au",
    "miss_distance_km",
    "effective_radius_au",
    "effective_radius_km",
    "sigma_distance_au",
    "sigma_distance_km",
    "ip_linear",
    "relative_velocity_au_day",
    "ip_second_order",
    "nonlinearity",
    "ip_agm",
    "ip_mc",
]
BPLANE_FIELDS = [
    "b_dot_t_km",
    "b_dot_r_km",
    "b_mag_km",
    "v_inf_km_s",
    "effective_radius_km",
    "body_radius_km",
    "cov_tt_km2",
    "cov_tr_km2",
    "cov_rr_km2",
    "semi_major_3sig_km",
    "semi_minor_3sig_km",
    "ellipse_angle_rad",
    "ip_linear",
]
# Ephemeris sky-position scalars. The aberrated-state / sky-covariance drops
# are all-null and owned by test_no_silent_drops, so
# they are intentionally not projected here.
EPH_COORD_FIELDS = ["lon", "lat", "rho", "vrho", "vlon", "vlat"]
EPH_TOP_FIELDS = [
    "light_time",
    "phase_angle",
    "elongation",
    "heliocentric_distance",
    "mag",
    "mag_sigma",
    "zenith_angle",
    "azimuth",
    "hour_angle",
    "lunar_elongation",
    "position_angle",
    "sky_rate",
]

# Fields the C ABI drops, by (table, field) -> reason. Each is a
# value core populates but the channel hardcodes to a sentinel
# (np.nan / 0.0). Remove an entry when the drop is fixed; the test
# reverse-enforces (fails if every occurrence starts matching core).
# Known C-ABI drops (table, field) -> reason, from the shared manifest.
# Reverse-enforced below: if every occurrence of a listed field starts
# matching core (the drop was fixed), the entry is stale and the test fails
# to force its removal from the manifest.
KNOWN_DROPS: dict[tuple[str, str], str] = {
    (d["table"], d["field"]): d["issue"] for d in _MANIFEST["known_drops"]
}

# Tolerances from the manifest. The default rtol is tight; a scenario may
# override it (the chaotic impactor needs a loose rtol, the oracle and the
# channel dylib are separately compiled, so ULP-level codegen differences
# amplify through its near-surface encounter).
RTOL = _MANIFEST["tolerances"]["rtol"]
ATOL = _MANIFEST["tolerances"]["atol"]
SCENARIO_RTOL = {s["name"]: s.get("rtol", RTOL) for s in _MANIFEST["scenarios"]}
# Epoch alignment: events paired by index must be the same event. A Δ
# beyond this means the streams diverged (pairing is meaningless).
EPOCH_TOL_DAYS = _MANIFEST["tolerances"]["epoch_tol_days"]


_QUALITY = {
    "positive_definite": JointQuality.POSITIVE_DEFINITE,
    "positive_semidefinite": JointQuality.POSITIVE_SEMIDEFINITE,
}
_NON_GRAV = ("ic_a1", "ic_a2", "ic_a3", "ic_g_alpha", "ic_g_r0", "ic_g_m", "ic_g_n", "ic_g_k")


def _build_orbit(s: dict) -> CometaryOrbits:
    """The scenario's published solution: the cometary state at the
    covariance epoch, the full joint as published (with the quality the
    manifest states, which the core oracle checks against the engine), and
    the published non-gravitational point values, all eight or none, as
    empyrean-core's ``build_seeded_orbit`` attaches them."""
    p = s["published"]
    seed = p["input_cov"]
    assert p["input_cov_source"] == f"sbdb:{seed['orbit_id']}", "the source must name its seed"
    quality = p["joint_quality"]
    joint = PackedJoint(
        layout_present=int(seed["layout_present"]),
        layout_considered=0,
        layout_marginalized=0,
        width=int(seed["width"]),
        tri=np.asarray(seed["tri"], dtype=np.float64),
        kind=CovarianceKind.LINEAR,
        quality=_QUALITY[quality["kind"]],
        cov_rank=int(quality.get("rank", 0)),
        cov_null_axes=int(quality.get("null_axes", 0)),
        cov_min_eig_corr=float("nan"),
        functional=JointFunctional.STATE,
        provenance=JointProvenance.ASSERTED,
        asserted_source=AssertedSource.SBDB,
    )
    q, e, i, node, peri, tp = seed["elements"]
    coords = CometaryCoordinates.from_kwargs(
        epochs=Epochs.from_kwargs(mjd=[seed["epoch_mjd_tdb"]], scale="tdb"),
        q=[q],
        e=[e],
        i=[i],
        raan=[node],
        ap=[peri],
        perihelion_epochs=Epochs.from_kwargs(mjd=[tp], scale="tdb"),
        frame="ecliptic_j2000",
        origin=[str(Origin.SUN)],
    )
    stated = [k for k in _NON_GRAV if p.get(k) is not None]
    assert len(stated) in (0, len(_NON_GRAV)), "all eight non-gravitational values or none"
    columns: dict[str, Any] = {}
    if stated:
        columns["non_grav"] = NonGravParams.from_kwargs(
            a1=[p["ic_a1"]],
            a2=[p["ic_a2"]],
            a3=[p["ic_a3"]],
            model=["marsden"],
            alpha=[p["ic_g_alpha"]],
            r0=[p["ic_g_r0"]],
            m=[p["ic_g_m"]],
            n=[p["ic_g_n"]],
            k=[p["ic_g_k"]],
        )
    return CometaryOrbits.from_kwargs(
        orbit_id=["parity"],
        object_id=["parity"],
        coordinates=coords,
        covariance=PackedJoints.from_joints([joint]),
        **columns,
    )


def _scalar(x) -> float | None:
    """A single arrow/numpy cell -> finite float or None (NaN -> None, so
    the channel's NaN sentinels compare equal to core's null)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _emit_rows(
    fp: dict[str, float | None],
    name: str,
    op: str,
    table: str,
    epochs: np.ndarray,
    cols: dict[str, np.ndarray],
) -> None:
    """Sort rows by epoch (so the per-table index aligns with the oracle)
    and flatten to fingerprint entries."""
    order = np.argsort(epochs, kind="stable")
    for idx, row in enumerate(order):
        base = f"{name}/{op}/{table}/{idx}"
        fp[f"{base}/epoch_mjd_tdb"] = _scalar(epochs[row])
        for f, arr in cols.items():
            fp[f"{base}/{f}"] = _scalar(arr[row])


def _channel_fingerprint() -> dict[str, float | None]:
    """Project the empyrean-py channel into the oracle's flat vocabulary."""
    fp: dict[str, float | None] = {}
    for name, s in SCENARIOS.items():
        orbit = _build_orbit(s)

        # propagate -> events
        events = empyrean.propagate(orbit, Epochs.from_mjd(np.array(s["grid"]), scale="tdb")).events
        for table, fields in TABLE_FIELDS.items():
            t = getattr(events, table)
            if len(t) == 0:
                continue
            _emit_rows(
                fp,
                name,
                "propagate",
                table,
                np.asarray(t.epochs.mjd, dtype=float),
                {f: np.asarray(getattr(t, f)) for f in fields},
            )

        # standalone compute_impact_probabilities (fully wired)
        ips = compute_impact_probabilities(
            orbit,
            end_epoch=Epochs.from_mjd([s["ip_end"]], scale="tdb"),
            methods=[UncertaintyMethod.FIRST_ORDER],
            body_filter=[Origin.EARTH],
        ).probabilities
        if len(ips) > 0:
            _emit_rows(
                fp,
                name,
                "compute_impact_probabilities",
                "impact_probabilities",
                np.asarray(ips.epochs.mjd, dtype=float),
                {f: np.asarray(getattr(ips, f)) for f in IP_FIELDS},
            )

        # standalone compute_b_planes (fully wired)
        bps = compute_b_planes(
            orbit,
            end_epoch=Epochs.from_mjd([s["ip_end"]], scale="tdb"),
            methods=[UncertaintyMethod.FIRST_ORDER],
            body_filter=[Origin.EARTH],
        ).b_planes
        if len(bps) > 0:
            _emit_rows(
                fp,
                name,
                "compute_b_planes",
                "b_planes",
                np.asarray(bps.epochs.mjd, dtype=float),
                {f: np.asarray(getattr(bps, f)) for f in BPLANE_FIELDS},
            )

        # generate_ephemeris sky-position scalars (per-manifest obs code/epochs)
        if s["eph_obs_code"] and s["eph_epochs"]:
            observers = Observers.from_code(
                s["eph_obs_code"], Epochs.from_mjd(s["eph_epochs"], scale="tdb")
            )
            eph = generate_ephemeris(orbit, observers).ephemeris
            if len(eph) > 0:
                cols = {f: np.asarray(getattr(eph.coordinates, f)) for f in EPH_COORD_FIELDS}
                cols.update({f: np.asarray(getattr(eph, f)) for f in EPH_TOP_FIELDS})
                _emit_rows(
                    fp,
                    name,
                    "generate_ephemeris",
                    "ephemeris",
                    np.asarray(eph.coordinates.epochs.mjd_tdb(), dtype=float),
                    cols,
                )
    return fp


def _band(key: str, core: float, rtol: float) -> float:
    """The largest difference allowed between core's value and the channel's.

    A sigma, a length in au, and the encounter's relative state (au and
    au/day) are far below 1 in their own unit, so each is held to ``rtol`` of
    its own size: a floor of 1 would allow a sigma of 1e-8 au to be wrong by a
    hundred times itself. Every other field keeps
    ``ATOL + rtol * max(|core|, 1)``."""
    field = key.rsplit("/", 1)[-1]
    if field.startswith(("sigma_", "relative_")) or field.endswith("_au"):
        return rtol * abs(core)
    return ATOL + rtol * max(1.0, abs(core))


def _close(key: str, a: float | None, b: float | None, rtol: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(a - b) <= _band(key, a, rtol)


class _Agreement:
    """How closely the channel agreed with the oracle: the largest difference
    seen as a fraction of the band the comparison allows (``_band``, so at
    most 1 inside the tolerance) and the largest
    epoch offset between paired events. Printed so a run states its margin,
    not only its verdict."""

    def __init__(self) -> None:
        self.values = 0
        self.worst = 0.0
        self.worst_key = ""
        self.worst_epoch_days = 0.0

    def value(self, key: str, core: float | None, chan: float | None, rtol: float) -> None:
        if core is None or chan is None:
            return
        self.values += 1
        diff = abs(core - chan)
        r = diff / _band(key, core, rtol) if diff else 0.0
        if not self.worst_key or r > self.worst:
            self.worst, self.worst_key = r, key

    def epoch(self, core: float | None, chan: float | None) -> None:
        if core is not None and chan is not None:
            self.worst_epoch_days = max(self.worst_epoch_days, abs(core - chan))

    def line(self) -> str:
        return (
            f"parity agreement (python): {self.values} values compared; worst "
            f"|core - python| / band = {self.worst:.3e} at {self.worst_key}; worst epoch "
            f"offset {self.worst_epoch_days:.3e} d (tolerance {EPOCH_TOL_DAYS} d)"
        )


def test_core_parity_no_silent_value_drops() -> None:
    assert ORACLE_PATH.exists(), (
        f"Missing oracle fixture {ORACLE_PATH}. Regenerate with:\n"
        "  cd empyrean-core && cargo run --features validate --bin parity-oracle -- "
        f"--manifest {MANIFEST_PATH} --output {ORACLE_PATH}"
    )
    oracle: dict[str, float | None] = json.loads(ORACLE_PATH.read_text())
    channel = _channel_fingerprint()

    def parse(key: str) -> tuple[str, str]:
        # "<scenario>/propagate/<table>/<index>/<field>"
        parts = key.split("/")
        return parts[2], parts[-1]  # (table, field)

    new_violations: list[str] = []
    misalignments: list[str] = []
    # (table, field) -> did EVERY occurrence match core? (for reverse-enforce)
    drop_all_match: dict[tuple[str, str], bool] = {}
    agreement = _Agreement()

    all_keys = set(oracle) | set(channel)
    for key in sorted(all_keys):
        table, field = parse(key)
        core = oracle.get(key)
        chan = channel.get(key, "__missing__")

        if field == "epoch_mjd_tdb":
            # Pure alignment guard, never a drop, never allow-listed.
            agreement.epoch(core, None if isinstance(chan, str) else chan)
            if chan == "__missing__" or core is None or chan is None:
                misalignments.append(f"{key}: core={core} chan={chan} (event stream divergence)")
            elif abs(core - chan) > EPOCH_TOL_DAYS:
                misalignments.append(f"{key}: |Δepoch|={abs(core - chan):.3e} d > {EPOCH_TOL_DAYS}")
            continue

        if chan == "__missing__":
            # Core emitted a field the channel has no column for.
            if (table, field) in KNOWN_DROPS:
                drop_all_match[(table, field)] = False
            else:
                new_violations.append(f"{key}: core={core} but channel has no such field")
            continue
        if key not in oracle:
            new_violations.append(f"{key}: channel emitted a field core does not")
            continue

        assert not isinstance(chan, str)  # "__missing__" was handled above
        key_rtol = SCENARIO_RTOL.get(key.split("/")[0], RTOL)
        agreement.value(key, core, chan, key_rtol)
        matched = _close(key, core, chan, key_rtol)
        if (table, field) in KNOWN_DROPS:
            # Track whether the drop is fully fixed (all occurrences match).
            prev = drop_all_match.get((table, field), True)
            drop_all_match[(table, field)] = prev and matched
        elif not matched:
            new_violations.append(f"{key}: core={core!r} channel={chan!r}")

    # Reverse-enforce: a known drop whose every occurrence now matches core
    # has been fixed; force the stale entry out.
    stale = [
        f"{tf} (was {KNOWN_DROPS[tf]})"
        for tf, all_match in drop_all_match.items()
        if all_match and tf in KNOWN_DROPS
    ]

    print(agreement.line())
    msgs: list[str] = []
    if misalignments:
        msgs.append(
            "Event-stream MISALIGNMENT (core vs channel paired different events; "
            "the rest of the diff is meaningless):\n  " + "\n  ".join(misalignments)
        )
    if new_violations:
        msgs.append(
            "NEW core-vs-channel value drops/divergences (a field core populates "
            "that the channel drops, NaNs, 0.0s, or computes differently; wire it "
            "through the C ABI or, if a by-design drop, add to KNOWN_DROPS with an "
            "issue):\n  " + "\n  ".join(new_violations)
        )
    if stale:
        msgs.append(
            "STALE KNOWN_DROPS (every occurrence now matches core; the drop was "
            "fixed; remove the entry):\n  " + "\n  ".join(stale)
        )
    assert not msgs, "\n\n".join(msgs)
