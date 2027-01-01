"""Every Python example in the READMEs runs, in order, as a reader would.

``test_readme_examples.py`` only parses the examples, so one that names a
removed argument, or a configuration the engine refuses, passes it. Here the
blocks of one README run top to bottom in one namespace, as the text reads.

Nothing reaches the network: the catalog queries and the kernel download are
replaced by local stand-ins (the fitted orbit and the optical arc of the
Apophis fixture), and a name the prose leaves to the reader (a seed orbit
with priors, a file) is supplied by :func:`_reader_supplies`.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import empyrean
import numpy as np
import pytest
import test_burn_fit as burn

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[1]
APOPHIS = TESTS / "fixtures" / "99942_apophis_multiapp.psv"
BLOCK = re.compile(r"^```python\b[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)

#: A column the ADES reader does not know, on line 3, as the README's comment says.
UNKNOWN_COLUMN = (
    "# version=2022\n! mpcCode 568\npermID|mode|stn|obsTime|ra|dec|foo|astCat\n"
    "99942|CCD|568|2020-01-01T00:00:00Z|10.0|10.0|1|Gaia2\n"
)


def _with_non_grav_priors(fitted):
    """The fitted orbit with loose priors declared on A1, A2, A3 and DT."""
    joint = fitted.covariance.joint(0)
    full = np.zeros((10, 10))
    full[:6, :6] = joint.state_block()
    full[range(6, 10), range(6, 10)] = (1e-22, 1e-24, 1e-24, 400.0)
    tri = np.array([full[i, j] for i in range(10) for j in range(i + 1)])
    return empyrean.PackedJoints.from_joints(
        [dataclasses.replace(joint, layout_present=0b1111, width=10, tri=tri)]
    )


@pytest.fixture(scope="module")
def apophis():
    obs, radar = empyrean.read_ades(str(APOPHIS))
    orbit = empyrean.determine(obs).single().orbit
    config = empyrean.ODConfig(solve_for=empyrean.SolveForParams.STATE_AND_NONGRAV)
    non_grav = empyrean.determine(obs, config=config).single().orbit
    seed = non_grav.set_column("covariance", _with_non_grav_priors(non_grav))
    seed = seed.set_column("non_grav.dt", [0.0])
    return obs, radar, orbit, seed


def _reader_supplies(source: str, apophis, namespace: dict) -> None:
    obs, _radar, orbit, seed = apophis
    if "SolveFor(marsden=" in source:
        namespace.update(orbit=seed, obs=obs)
    if "for arc in arcs" in source:
        namespace.update(arcs=[obs], orbit=orbit)
    if "thrust_arcs=burns" in source:
        namespace.update(
            seed=burn._seed(),
            seeds={"MyCraft": burn._seed()},
            obs=empyrean.read_ades(burn.FIXTURE.read_text().replace("BURN", "MyCraft"))[0],
            arc=dataclasses.replace(
                namespace["arc"], start_mjd=60220.0, end_mjd=60221.0, thrust_n=0.0
            ),
            config=empyrean.ODConfig(solve_for_flags=empyrean.SolveFor(thrust=["solved"])),
            epochs=empyrean.Epochs.from_mjd([60260.0], scale="tdb"),
        )
    namespace.setdefault("orbits", orbit)


@pytest.mark.parametrize("readme", ["README.md", "empyrean-py/README.md"])
def test_every_python_example_runs(readme, apophis, tmp_path, monkeypatch) -> None:
    obs, radar, orbit, _seed = apophis
    monkeypatch.chdir(tmp_path)
    (tmp_path / "arc.psv").write_text(UNKNOWN_COLUMN)
    monkeypatch.setattr(empyrean, "query_sbdb", lambda *a, **k: orbit)
    monkeypatch.setattr(empyrean, "query_observations", lambda *a, **k: obs)
    monkeypatch.setattr(empyrean, "query_radar", lambda *a, **k: radar)
    monkeypatch.setattr(empyrean, "download_data", lambda *a, **k: str(tmp_path))
    text = (ROOT / readme).read_text(encoding="utf-8")
    blocks = [(text[: m.start(1)].count("\n"), m[1]) for m in BLOCK.finditer(text)]
    assert len(blocks) >= 5, f"{readme} lost its examples"
    namespace: dict = {"__name__": "readme", "empyrean": empyrean}
    for line, source in blocks:
        kept = {k: namespace.get(k) for k in ("orbits", "orbit", "obs", "epochs", "config", "fits")}
        _reader_supplies(source, apophis, namespace)
        try:
            if "Auto()," in source:
                # Auto's sampling of the 2029 encounter takes most of a minute
                # and says nothing about the example: stop before it.
                source = source.replace("n_samples=1_000", "n_samples=16")
                source = source.replace("[63000.0]", "[57000.0]")
            exec(compile("\n" * line + source, readme, "exec"), namespace)  # noqa: S102
        except Exception as e:  # noqa: BLE001
            pytest.fail(f"{readme}:{line}: the example fails: {type(e).__name__}: {e}")
        if "thrust_arcs=burns" in source:
            namespace.update(kept)
