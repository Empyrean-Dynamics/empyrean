"""What the READMEs state as fact holds: column counts, the C function table,
the thrust file example, and every relative link and anchor.

Each fact is read from the thing it describes (a written file, the header, the
command line), so a README that falls behind the code fails here.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import empyrean
import pyarrow.parquet as pq
import pytest
from test_burn_fit import _run_cli

ROOT = Path(__file__).resolve().parents[2]
APOPHIS = Path(__file__).resolve().parent / "fixtures" / "99942_apophis_multiapp.psv"
READMES = [
    "README.md",
    "empyrean/README.md",
    "empyrean-c/README.md",
    "empyrean-cli/README.md",
    "empyrean-py/README.md",
    "empyrean-sys/README.md",
    "plugins/empyrean/README.md",
    "plugins/empyrean-evals/README.md",
]


def _text(readme: str) -> str:
    return (ROOT / readme).read_text(encoding="utf-8")


def test_the_column_counts_are_the_files_own(tmp_path) -> None:
    obs, _ = empyrean.read_ades(str(APOPHIS))
    fits = empyrean.determine(obs)
    empyrean.io.write_orbits_parquet(str(tmp_path / "o.parquet"), fits.orbits)
    empyrean.io.write_orbits_csv(str(tmp_path / "o.csv"), fits.orbits)
    empyrean.io.write_residuals_parquet(str(tmp_path / "r.parquet"), fits.residuals)
    orbit_parquet = pq.read_schema(tmp_path / "o.parquet")
    orbit_csv = next(csv.reader((tmp_path / "o.csv").open()))
    residual_file = pq.read_schema(tmp_path / "r.parquet")
    summary, residuals = fits.summary.table, fits.residuals.table
    measured = {
        len(orbit_parquet.names),
        len(orbit_csv),
        len(residual_file.names),
        len(summary.column_names),
        len(residuals.column_names),
    }
    seen = 0
    for readme in READMES:
        for m in re.finditer(r"\b(\d{2})[- ]columns?\b", _text(readme)):
            # The MPC's 80-column record is a format name, and the covariance
            # matrix's column limit is the engine's, not a file's.
            around = _text(readme)[max(0, m.start() - 40) : m.end() + 40]
            if "MPC" in around or "reader" in around or "solve guard" in around:
                continue
            seen += 1
            assert int(m[1]) in measured, f"{readme}: {' '.join(around.split())!r}"
    assert seen >= 10, "the READMEs state their column counts"


def test_the_c_function_table_is_the_header() -> None:
    header = (ROOT / "include/empyrean.h").read_text(encoding="utf-8")
    code = re.sub(r"/\*.*?\*/", "", header, flags=re.DOTALL)
    exported = set(re.findall(r"\b(empyrean_[a-z0-9_]+)\s*\(", code))
    section = _text("empyrean-c/README.md").split("## Functions by area")[1].split("\n## ")[0]
    listed = re.findall(r"`(empyrean_[a-z0-9_]+)`", section)
    assert len(listed) == len(set(listed)), "a function is listed twice"
    assert set(listed) == exported


def test_the_thrust_file_example_flies(tmp_path) -> None:
    (example,) = re.findall(
        r"^```json\n(.*?)^```", _text("empyrean-cli/README.md"), re.DOTALL | re.MULTILINE
    )
    assert json.loads(example)["arcs"]
    (tmp_path / "burn.json").write_text(example)
    obs, _ = empyrean.read_ades(str(APOPHIS))
    orbit = tmp_path / "orbit.json"
    empyrean.io.write_orbits_json(str(orbit), empyrean.determine(obs).orbits)
    r = _run_cli(
        *("propagate", "--input", str(orbit), "--epoch", "65020.0", "--scale", "tdb"),
        *("--thrust-arcs", str(tmp_path / "burn.json"), "--out-dir", str(tmp_path / "out")),
    )
    assert r.returncode == 0, r.stderr


def _slugs(text: str) -> set[str]:
    slugs: set[str] = set()
    for h in re.findall(
        r"^#{1,6}\s+(.+?)\s*$", re.sub(r"```.*?```", "", text, flags=re.DOTALL), re.MULTILINE
    ):
        h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", re.sub(r"<[^>]+>", "", h))
        kept = "".join(c for c in h.lower() if c.isalnum() or c in "-_ ").strip()
        slugs.add(kept.replace(" ", "-"))
    return slugs


@pytest.mark.parametrize("readme", READMES)
def test_every_relative_link_resolves(readme: str) -> None:
    body = re.sub(r"```.*?```", "", _text(readme), flags=re.DOTALL)
    links = re.findall(r"\]\(([^)\s]+)\)", body) + re.findall(r'(?:href|src)="([^"]+)"', body)
    home = "https://github.com/Empyrean-Dynamics/empyrean"
    for link in links:
        path, _, anchor = link.partition("#")
        if path == home:
            target = ROOT / "README.md"
        elif path.startswith(f"{home}/blob/main/"):
            target = ROOT / path.removeprefix(f"{home}/blob/main/")
        elif path.startswith("http"):
            continue
        else:
            target = (ROOT / readme).parent / path if path else ROOT / readme
        assert target.exists(), f"{readme}: {link}"
        if anchor and target.suffix == ".md":
            assert anchor in _slugs(target.read_text(encoding="utf-8")), f"{readme}: {link}"
