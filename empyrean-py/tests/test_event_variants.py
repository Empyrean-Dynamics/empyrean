"""Every engine event reaches the caller: none vanishes in the conversion.

The engine reports capture episodes (with their periapsis records), arcs
that start captured, a sampled member's contact outside every encounter,
surface egress, and the per-trajectory diagnostics. The C ABI row for each
is decoded here into its own table. Two kinds of test:

* the row-to-table decode, driven with the exact flat dict the extension
  returns (so every event kind is covered, including the ones a given
  propagation cannot be made to produce cheaply);
* a real propagation, where the number of table rows must equal the number
  of events the engine reported.
"""

from __future__ import annotations

from typing import Any

import empyrean
import numpy as np
import pyarrow.parquet as pq
import pytest
from empyrean import (
    CartesianCoordinates,
    CartesianOrbits,
    Epochs,
    KeplerianCoordinates,
    Origin,
    transform_coordinates,
)
from empyrean.io.events import write_events_parquet
from empyrean.propagation.events import Events
from empyrean.propagation.propagate import _build_events

_NAN = float("nan")


def _result(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The flat ``result["events"]`` dict for the given rows.

    Each row sets only the fields its event kind carries; the rest take the
    C ABI's "not applicable" sentinel (NaN, -1, empty string).
    """
    floats = [
        "epochs",
        "distance_au",
        "distance_km",
        "relative_velocity_au_day",
        "two_body_energy",
        "relative_x",
        "relative_y",
        "relative_z",
        "relative_vx",
        "relative_vy",
        "relative_vz",
        "impact_latitude_deg",
        "impact_longitude_deg",
        "impact_altitude_km",
        "episode_start_mjd_tdb",
        "end_epoch_mjd_tdb",
        "episode_probability",
        "episode_interval_lo",
        "episode_interval_hi",
        "reason_start_mjd_tdb",
        "reason_end_mjd_tdb",
        "periapsis_probability",
        "validity_index",
        "validity_bound",
        "diagnostic_value",
        "diagnostic_threshold",
        "keyhole_width_km",
    ]
    ints = [
        "starts_captured",
        "episode_method",
        "episode_status",
        "contact_surface",
        "sample_method",
        "contact_kind",
        "unattributed_reason",
        "validity_kind",
        "n_periapses",
        "member_index",
        "drawn",
        "tally_impactors",
        "tally_atmospheric_entries",
        "tally_periapsis_misses",
        "tally_wide_misses",
        "tally_absorbed",
        "tally_unresolved",
        "tally_failed",
        "tally_bound_to_body",
        "tally_near_parabolic",
    ]
    n = len(rows)
    ev: dict[str, Any] = {
        "orbit_ids": [r["orbit_id"] for r in rows],
        "object_ids": [""] * n,
        "event_types": [r["event_type"] for r in rows],
        "bodies": [r.get("body", "") for r in rows],
        "detail": [r.get("detail", "") for r in rows],
        "capture_criterion": [r.get("capture_criterion", "") for r in rows],
    }
    for f in floats:
        ev[f] = np.array([r.get(f, _NAN) for r in rows], dtype=np.float64)
    for i in ints:
        ev[i] = np.array([r.get(i, -1) for r in rows], dtype=np.int64)
    return {"events": ev}


def _row(event_type: str, **kw: Any) -> dict[str, Any]:
    return {"orbit_id": "o1", "event_type": event_type, "epochs": 59000.0, **kw}


def test_surface_exit_lands_in_its_table() -> None:
    ev = _build_events(
        _result(
            [
                _row(
                    "surface_exit",
                    body="Moon",
                    impact_latitude_deg=12.5,
                    impact_longitude_deg=-40.0,
                    impact_altitude_km=0.0,
                    relative_velocity_au_day=2.0e-3,
                )
            ]
        ),
        "tdb",
    )
    t = ev.surface_exits
    assert len(t) == 1
    assert t.body.to_pylist() == ["Moon"]
    assert t.latitude_deg.to_pylist() == [12.5]
    assert t.longitude_deg.to_pylist() == [-40.0]
    assert t.relative_velocity_au_day.to_pylist() == [2.0e-3]
    assert len(ev.summary) == 1


def test_sampled_contact_outside_encounters_carries_its_payload() -> None:
    ev = _build_events(
        _result(
            [
                _row(
                    "sampled_contact_outside_encounters",
                    body="Earth",
                    distance_au=4.0e-5,
                    distance_km=5985.0,
                    relative_velocity_au_day=3.0e-3,
                    relative_x=4.0e-5,
                    contact_kind=1,
                    sample_method=0,
                    member_index=17,
                    drawn=13,
                    unattributed_reason=1,
                    reason_start_mjd_tdb=58990.0,
                ),
                _row(
                    "sampled_contact_outside_encounters",
                    body="Earth",
                    distance_au=4.0e-5,
                    distance_km=5985.0,
                    relative_velocity_au_day=3.0e-3,
                    contact_kind=0,
                    sample_method=1,
                    member_index=2,
                    drawn=13,
                    unattributed_reason=0,
                ),
            ]
        ),
        "tdb",
    )
    t = ev.sampled_contacts_outside_encounters
    assert len(t) == 2
    assert t.contact_kind.to_pylist() == ["atmospheric_entry", "surface"]
    assert t.sample_method.to_pylist() == ["sigma_point", "monte_carlo"]
    assert t.member_index.to_pylist() == [17, 2]
    assert t.drawn.to_pylist() == [13, 13]
    assert t.reason.to_pylist() == ["inside_nominal_capture", "no_nominal_close_approach"]
    assert t.reason_start_mjd_tdb.to_pylist() == [58990.0, None]
    assert t.reason_end_mjd_tdb.to_pylist() == [None, None]
    assert t.relative_x.to_pylist()[0] == 4.0e-5


def test_captured_at_epoch_carries_the_criterion() -> None:
    ev = _build_events(
        _result(
            [
                _row(
                    "captured_at_epoch",
                    body="Earth",
                    distance_au=0.004,
                    distance_km=598_000.0,
                    two_body_energy=-1.0e-6,
                    capture_criterion="individual",
                )
            ]
        ),
        "tdb",
    )
    t = ev.captured_at_epochs
    assert t.criterion.to_pylist() == ["individual"]
    assert t.two_body_energy.to_pylist() == [-1.0e-6]
    assert t.distance_au.to_pylist() == [0.004]


def test_capture_episode_and_its_periapses() -> None:
    mc = _row(
        "capture_episode",
        body="Earth",
        episode_start_mjd_tdb=59000.0,
        end_epoch_mjd_tdb=59100.0,
        starts_captured=1,
        episode_method=4,
        n_periapses=2,
        episode_status=0,
        episode_probability=0.03,
        episode_interval_lo=0.01,
        episode_interval_hi=0.07,
        contact_surface=1,
        sample_method=1,
        tally_impactors=3,
        tally_atmospheric_entries=1,
        tally_periapsis_misses=40,
        tally_wide_misses=50,
        tally_absorbed=2,
        tally_unresolved=4,
        tally_failed=5,
        tally_bound_to_body=6,
        tally_near_parabolic=7,
        drawn=105,
    )
    withheld = _row(
        "capture_episode",
        body="Earth",
        episode_start_mjd_tdb=59000.0,
        starts_captured=0,
        episode_method=0,
        n_periapses=0,
        episode_status=1,
    )
    per = _row(
        "capture_periapsis",
        body="Earth",
        epochs=59001.0,
        episode_start_mjd_tdb=59000.0,
        distance_au=0.002,
        distance_km=299_000.0,
        periapsis_probability=0.01,
        validity_kind=0,
        validity_index=0.25,
        validity_bound=1.0,
    )
    per2 = _row(
        "capture_periapsis",
        body="Earth",
        epochs=59002.0,
        episode_start_mjd_tdb=59000.0,
        distance_au=0.003,
        distance_km=449_000.0,
        validity_kind=5,
    )
    ev = _build_events(_result([mc, per, per2, withheld]), "tdb")
    e = ev.capture_episodes
    assert len(e) == 2
    assert e.starts_captured.to_pylist() == [True, False]
    assert e.end_mjd_tdb.to_pylist() == [59100.0, None]
    assert e.probability_status.to_pylist() == ["monte_carlo", "withheld_not_an_estimator"]
    assert e.probability.to_pylist() == [0.03, None]
    assert (e.interval_lo.to_pylist(), e.interval_hi.to_pylist()) == ([0.01, None], [0.07, None])
    assert e.method.to_pylist()[0] == "monte_carlo"
    assert e.contact_surface.to_pylist() == ["sphere", None]
    assert e.sample_method.to_pylist() == ["monte_carlo", None]
    assert e.tally_impactors.to_pylist() == [3, None]
    assert e.tally_near_parabolic.to_pylist() == [7, None]
    assert e.drawn.to_pylist() == [105, None]
    assert e.n_periapses.to_pylist() == [2, 0]
    p = ev.capture_periapses
    assert len(p) == 2
    assert p.episode_start_mjd_tdb.to_pylist() == [59000.0, 59000.0]
    assert p.impact_probability.to_pylist() == [0.01, None]
    assert p.validity.to_pylist() == ["assessed", "velocity_block_not_positive_definite"]
    assert p.validity_index.to_pylist() == [0.25, None]
    assert p.validity_bound.to_pylist() == [1.0, None]


def test_diagnostics_land_in_their_tables() -> None:
    ev = _build_events(
        _result(
            [
                _row("high_sensitivity", diagnostic_value=1.5e6, diagnostic_threshold=1.0e6),
                _row("chaotic_region", diagnostic_value=0.4, diagnostic_threshold=0.1),
                _row("high_nonlinearity", diagnostic_value=3.0, diagnostic_threshold=2.0),
                _row("keyhole", body="Earth", diagnostic_value=0.7, keyhole_width_km=12.5),
                _row("bifurcation", body="Earth", detail="fold: rho_dot below tau * scale"),
            ]
        ),
        "tdb",
    )
    assert ev.high_sensitivities.sensitivity.to_pylist() == [1.5e6]
    assert ev.high_sensitivities.threshold.to_pylist() == [1.0e6]
    assert ev.chaotic_regions.lyapunov_exponent.to_pylist() == [0.4]
    assert ev.high_nonlinearities.index.to_pylist() == [3.0]
    assert ev.keyholes.keyhole_metric.to_pylist() == [0.7]
    assert ev.keyholes.keyhole_width_km.to_pylist() == [12.5]
    assert ev.bifurcations.detail.to_pylist() == ["fold: rho_dot below tau * scale"]


def test_an_unknown_code_or_event_type_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown contact kind"):
        _build_events(
            _result(
                [
                    _row(
                        "sampled_contact_outside_encounters",
                        body="Earth",
                        contact_kind=9,
                        sample_method=0,
                        unattributed_reason=0,
                    )
                ]
            ),
            "tdb",
        )
    with pytest.raises(ValueError, match="unknown expansion validity"):
        _build_events(_result([_row("capture_periapsis", body="Earth", validity_kind=42)]), "tdb")
    with pytest.raises(ValueError, match="cannot place"):
        _build_events(_result([_row("a_future_event", body="Earth")]), "tdb")


def _count_rows(events: Events) -> int:
    """Rows in every per-type table (the summary excluded)."""
    return sum(len(getattr(events, name)) for name in events.count_by_type() if name != "summary")


def _cd3_orbit() -> CartesianOrbits:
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
    return CartesianOrbits.from_kwargs(
        orbit_id=["2020 CD3"], object_id=["2020 CD3"], coordinates=cart
    )


def test_a_real_propagation_places_every_event(tmp_path: Any) -> None:
    """The summary lists each event the engine reported; the per-type tables
    hold exactly those rows, and the flat events file keeps every one."""
    config = empyrean.PropagationConfig(
        force_model=empyrean.ForceModelTier.APPROXIMATE,
        events=empyrean.EventConfig(close_approaches=True),
    )
    # 2020 CD3's real temporary capture by Earth, 2017-2020.
    target = Epochs.from_mjd(np.array([57000.0 + 50.0 * i for i in range(41)]), scale="tdb")
    result = empyrean.propagate(_cd3_orbit(), target, config=config)
    ev = result.events
    assert len(ev.capture_episodes) > 0, "the CD3 capture produced no capture episode"
    assert len(ev.capture_periapses) > 0, "the capture episode's periapsis records vanished"
    assert len(ev.captured_at_epochs) + len(ev.capture_starts) > 0
    assert _count_rows(ev) == len(ev.summary), "a reported event has no table row"
    # Every periapsis row ties to an episode of the same orbit and body.
    starts = {
        (o, b, float(m))
        for o, b, m in zip(
            ev.capture_episodes.orbit_id.to_pylist(),
            ev.capture_episodes.body.to_pylist(),
            ev.capture_episodes.epochs.mjd_tdb(),
            strict=True,
        )
    }
    for o, b, m in zip(
        ev.capture_periapses.orbit_id.to_pylist(),
        ev.capture_periapses.body.to_pylist(),
        ev.capture_periapses.episode_start_mjd_tdb.to_pylist(),
        strict=True,
    ):
        assert (o, b, float(m)) in starts
    for n, ep in zip(
        ev.capture_episodes.n_periapses.to_pylist(),
        ev.capture_episodes.epochs.mjd_tdb(),
        strict=True,
    ):
        got = sum(1 for m in ev.capture_periapses.episode_start_mjd_tdb.to_pylist() if m == ep)
        assert got == n, "the episode's periapsis count disagrees with its rows"

    path = str(tmp_path / "events.parquet")
    write_events_parquet(path, ev)
    written = pq.read_table(path)
    # The flat events file carries every event the summary lists, the
    # periapsis about the integration origin and the ephemeris overlap
    # included (test_event_files.py reads the file back whole).
    assert written.num_rows == len(ev.summary)
    types = set(written.column("event_type").to_pylist())
    assert "capture_episode" in types and "capture_periapsis" in types
