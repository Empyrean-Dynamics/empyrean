"""A row the fit leaves out says why, by its own name.

The weights arc gets three rows the fit cannot place: station ``247`` and
station ``275`` (each carries its position with the observation, and these
rows state none) and spacecraft ``C51`` (no kernel loaded). Each comes back as
an unselected row naming its own reason, in the table and in the written
files. ``not_evaluated`` means only that no rejection pass ran; a code this
build does not name is written ``unknown_<code>`` and read back as the same
code, and a name the build does not write is refused.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from empyrean import ODConfig, determine, read_ades
from empyrean.io.residuals import write_residuals_json, write_residuals_parquet

ARC = Path(__file__).resolve().parents[2] / "empyrean-c" / "tests" / "fixtures" / "weights_arc.psv"
EXTRA = [("XR247", "247"), ("XRC51", "C51"), ("XR275", "275")]
WANT = {
    "XR247": "per_observation_site_required",
    "XRC51": "spacecraft_kernel_missing",
    "XR275": "per_observation_site_required",
}


def _arc() -> str:
    lines = ARC.read_text().splitlines()
    template = lines[6].split("|")
    for obs_id, station in EXTRA:
        cells = list(template)
        cells[3], cells[6] = obs_id, station
        lines.append("|".join(cells))
    return "\n".join(lines) + "\n"


@pytest.mark.slow
def test_a_row_the_fit_leaves_out_names_its_own_reason(tmp_path: Path) -> None:
    psv = tmp_path / "arc.psv"
    psv.write_text(_arc())
    fit = determine(read_ades(psv)[0], config=ODConfig()).single()
    rows = fit.observations
    ids = rows.obs_id.to_pylist()
    reasons = rows.rejection_reason.to_pylist()
    selected = rows.selected.to_pylist()
    for obs_id, name in WANT.items():
        k = ids.index(obs_id)
        assert reasons[k] == name
        assert not selected[k]
    assert "not_evaluated" not in reasons, "a fit ran rejection"

    # Every written file says the same.
    write_residuals_parquet(str(tmp_path / "residuals.parquet"), rows)
    write_residuals_json(str(tmp_path / "residuals.json"), rows)
    parquet = pq.read_table(tmp_path / "residuals.parquet")
    assert parquet.column("rejection_reason").to_pylist() == reasons
    written = {
        r["obs_id"]: r["rejection_reason"]
        for r in json.loads((tmp_path / "residuals.json").read_text())
    }
    assert {k: written[k] for k in WANT} == WANT

    # A code the build does not name keeps its number through a written table.
    odd = rows.set_column(
        "rejection_reason",
        pa.array(
            ["unknown_99" if i == ids.index("XRC51") else r for i, r in enumerate(reasons)],
            type=pa.large_string(),
        ),
    )
    write_residuals_json(str(tmp_path / "odd.json"), odd)
    back = {
        r["obs_id"]: r["rejection_reason"] for r in json.loads((tmp_path / "odd.json").read_text())
    }
    assert back["XRC51"] == "unknown_99"
    assert back["XR247"] == "per_observation_site_required"

    # A name the build does not write is refused, not read as another reason.
    bad = rows.set_column(
        "rejection_reason", pa.array(["bogus_reason"] * len(rows), type=pa.large_string())
    )
    with pytest.raises(ValueError, match="bogus_reason"):
        write_residuals_json(str(tmp_path / "bad.json"), bad)
