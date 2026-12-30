"""Radar rows through ``refine``, ``evaluate``, ``BuiltSystem`` and ``Session``.

One object with optical and radar rows: the module call and the built-system
call agree to the last bit, a radar row moved by ten sigma is seen, no radar
gives the optical-only bits, and a radar row of another object or radar with no
optical row is refused by name. The C ABI test proves the same calls equal to
core's own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from empyrean import (
    ADESRadarObservations,
    ODConfig,
    Session,
    determine,
    evaluate,
    od_system,
    read_ades,
    refine,
)

_FIXTURE = Path(__file__).parent / "fixtures" / "99942_apophis_multiapp.psv"
_DELAYS = [97.414680, 96.916238, 96.602469, 96.508365]
_SIGMA_SECONDS = 1.0e-6


def _radar(delays: list[float], object_id: str = "99942") -> ADESRadarObservations:
    n = len(delays)
    return ADESRadarObservations.from_kwargs(
        perm_id=[object_id] * n,
        prov_id=[None] * n,
        trk_sub=[None] * n,
        trx=["251"] * n,
        rcv=["251"] * n,
        obs_time=[
            "2013-01-03T16:00:00.000Z",
            "2013-01-05T16:10:00.000Z",
            "2013-01-07T16:20:00.000Z",
            "2013-01-09T16:30:00.000Z",
        ],
        observable=["delay"] * n,
        delay=delays,
        rms_delay=[1.0] * n,
        doppler=[None] * n,
        rms_doppler=[None] * n,
        frq=[2380.0] * n,
        com=[True] * n,
        log_snr=[None] * n,
        remarks=[None] * n,
    )


@pytest.fixture(scope="module")
def arc():
    optical, _ = read_ades(_FIXTURE)
    months = [t[:7] for t in optical.table.column("obs_time").to_pylist()]
    keep = np.array(
        [i for i, m in enumerate(months) if "2012-12" <= m <= "2013-02"], dtype=np.int64
    )
    return optical.take(keep)


@pytest.fixture(scope="module")
def seed(arc):
    return determine(arc, radar=_radar(_DELAYS)).single().orbit


def _state_bits(fit) -> list[int]:
    c = fit.orbit.coordinates
    values = np.array(
        [
            getattr(c, k).to_numpy(zero_copy_only=False)[0]
            for k in ("x", "y", "z", "vx", "vy", "vz")
        ],
        dtype=np.float64,
    )
    return [int(b) for b in values.view(np.uint64)]


def _radar_rows(observations) -> tuple[np.ndarray, np.ndarray]:
    kinds = observations.radar_kind.to_pylist()
    mask = np.array([k is not None for k in kinds])
    residual = np.asarray(observations.radar_residual.to_numpy(zero_copy_only=False), dtype=float)
    chi2 = np.asarray(observations.radar_chi2.to_numpy(zero_copy_only=False), dtype=float)
    return residual[mask], chi2[mask]


def test_refine_takes_radar_and_the_built_system_equals_the_module_call(arc, seed) -> None:
    one = refine(seed, arc, radar=_radar(_DELAYS))
    via = od_system().refine(seed, arc, radar=_radar(_DELAYS))
    assert _state_bits(one) == _state_bits(via)
    assert one.summary.num_radar_selected + one.summary.num_radar_rejected == 4
    residual, _ = _radar_rows(one.observations)
    assert len(residual) == 4, "radar rows are delivered"
    # No radar: the optical-only fit, and the radar moves the fit.
    none = refine(seed, arc)
    empty = refine(seed, arc, radar=_radar(_DELAYS)[:0])
    assert _state_bits(none) == _state_bits(empty)
    assert none.summary.num_radar_selected + none.summary.num_radar_rejected == 0
    assert _state_bits(none) != _state_bits(one), "the radar rows reach the fit"


def test_evaluate_sees_a_radar_row_moved_by_ten_sigma(arc, seed) -> None:
    base = evaluate(seed, arc, radar=_radar(_DELAYS))
    moved_delays = list(_DELAYS)
    moved_delays[0] += 10.0 * _SIGMA_SECONDS
    moved = evaluate(seed, arc, radar=_radar(moved_delays))
    via = od_system().evaluate(seed, arc, radar=_radar(moved_delays))
    b_res, b_chi = _radar_rows(base.observations)
    m_res, m_chi = _radar_rows(moved.observations)
    v_res, _ = _radar_rows(via.observations)
    assert len(b_res) == 4
    assert np.array_equal(m_res, v_res), "the built system equals the module call"
    assert abs(m_res[0] - b_res[0] - 10.0 * _SIGMA_SECONDS) < 1.0e-9
    assert m_chi[0] > b_chi[0] + 20.0
    assert moved.summary.radar_chi2 > base.summary.radar_chi2 + 20.0
    assert np.allclose(m_res[1:], b_res[1:], atol=1.0e-9)


def test_a_radar_row_of_another_object_and_radar_alone_are_refused_by_name(arc, seed) -> None:
    other = seed.set_column("object_id", pa.array(["433"], pa.large_string()))
    with pytest.raises(RuntimeError, match="radar row 0"):
        refine(other, arc, radar=_radar(_DELAYS))
    with pytest.raises(RuntimeError, match="radar row 0"):
        evaluate(other, arc, radar=_radar(_DELAYS))
    with pytest.raises(RuntimeError, match="radar"):
        refine(seed, arc[:0], radar=_radar(_DELAYS))
    with pytest.raises(RuntimeError, match="radar"):
        evaluate(seed, arc[:0], radar=_radar(_DELAYS))
    with pytest.raises(RuntimeError, match="radar"):
        Session(arc[:0], ODConfig(), radar=_radar(_DELAYS))


def test_a_session_counts_the_optical_rows_then_the_radar_rows(arc) -> None:
    session = Session(arc, ODConfig(), radar=_radar(_DELAYS))
    assert session.n_observations == len(arc) + 4
    session.mask(len(arc))
    assert session.n_masked == 1
    fit = session.refine()
    assert fit.summary.num_radar_selected + fit.summary.num_radar_rejected == 3
