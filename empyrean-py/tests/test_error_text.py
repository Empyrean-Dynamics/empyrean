"""Error text states its message once.

A message that arrives twice in one rendering (``failed:code_9(<msg>)
<msg>``, a context that quotes its cause and then the cause again) is noise
in a traceback and a log. These tests render real engine failures as Python
exceptions and fail when any 24-character run of the text occurs twice. The
Rust wrapper and the CLI carry the same check in their own suites.
"""

from __future__ import annotations

import pytest
from empyrean import read_ades
from empyrean.od.determine import determine

_PSV = (
    "# version=2022\n"
    "permID|provID|trkSub|mode|stn|obsTime|ra|dec|rmsRA|rmsDec|astCat\n"
    "|SYNTH01||CCD|703|2024-01-10T08:00:00.000Z|120.000000|15.000000|0.5|0.5|Gaia2\n"
    "|SYNTH01||CCD|703|2024-01-10T09:00:00.000Z|120.010000|15.004000|0.5|0.5|Gaia2\n"
)


def repeated_run(text: str, window: int = 24) -> str | None:
    """The first run of ``window`` characters occurring at two positions."""
    if len(text) < 2 * window:
        return None
    for i in range(len(text) - window + 1):
        probe = text[i : i + window]
        if probe.strip() and probe in text[i + 1 :]:
            return probe
    return None


def test_the_detector_sees_a_repeated_message_and_passes_a_single_one() -> None:
    msg = "the arc is too short to fit"
    assert repeated_run(f"failed:code_9({msg}) {msg}") is not None
    assert repeated_run(f"determine failed: {msg} (code 9)") is None
    assert repeated_run("a short text") is None


def test_a_failed_object_renders_its_message_once(tmp_path) -> None:
    path = tmp_path / "obs.psv"
    path.write_text(_PSV)
    optical, _radar = read_ades(str(path))
    results = determine(optical)
    assert len(results.failures) == 1
    (failure,) = results.failures.values()
    assert failure.message
    assert repeated_run(failure.message) is None, failure.message
    with pytest.raises(ValueError) as exc:
        results["SYNTH01"]
    assert repeated_run(str(exc.value)) is None, str(exc.value)


def test_an_engine_error_renders_its_message_once() -> None:
    with pytest.raises(Exception) as exc:
        read_ades("/nonexistent/empyrean-error-text.psv")
    text = str(exc.value)
    assert text
    assert repeated_run(text) is None, text
