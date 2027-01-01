"""Every per-object failure code the C header defines has a Python name.

A kind the Rust wrapper could not name reached Python as ``unknown_<code>``.
The header is the list of codes; this test reads it and requires each one to
be named in the wrapper's mapping (``determine_failure_kind_str``) and in the
documented vocabulary of ``DetermineFailure.kind``, and runs the one failure
a user can reach with a made-up setting (a thread budget no machine has).
"""

from __future__ import annotations

import re
from pathlib import Path

import empyrean
import pytest
from empyrean import ODConfig, determine, read_ades
from empyrean.od.result import DetermineFailure

REPO = Path(__file__).resolve().parents[2]
HEADER = REPO / "include" / "empyrean.h"
LIB_RS = REPO / "empyrean-py" / "src" / "lib.rs"
FIXTURE = REPO / "empyrean-c" / "tests" / "fixtures" / "weights_arc.psv"


def _header_kinds() -> dict[int, str]:
    text = HEADER.read_text()
    out = {}
    for m in re.finditer(r"^#define EMPYREAN_OD_FAILURE_(\w+) (\d+)\s*$", text, re.MULTILINE):
        name, code = m.group(1), int(m.group(2))
        if name != "NONE":
            out[code] = name.lower()
    return out


def test_the_header_lists_the_failure_codes_this_test_expects_to_find() -> None:
    kinds = _header_kinds()
    assert len(kinds) >= 13
    assert kinds[10] == "thread_budget"
    assert kinds[11] == "missing_object_identifier"
    assert kinds[13] == "influence"


@pytest.mark.parametrize("code, kind", sorted(_header_kinds().items()))
def test_every_header_failure_code_has_a_python_name(code: int, kind: str) -> None:
    mapping = LIB_RS.read_text().split("fn determine_failure_kind_str", 1)[1].split("\n}\n", 1)[0]
    assert f'"{kind}"' in mapping, f"OD failure code {code} ({kind}) has no name in the wrapper"
    assert f'"{kind}"' in (DetermineFailure.__doc__ or "") + _kind_field_doc(), (
        f"OD failure kind {kind!r} is not in the documented vocabulary of DetermineFailure.kind"
    )


def _kind_field_doc() -> str:
    import inspect

    return inspect.getsource(DetermineFailure)


def test_a_thread_budget_no_machine_has_is_named_not_unknown() -> None:
    empyrean.initialize()
    optical, _radar = read_ades(FIXTURE)
    result = determine(optical, config=ODConfig(num_threads=10**6))
    kinds = (
        {f.kind for f in result.failures.values()} if hasattr(result.failures, "values") else set()
    )
    assert kinds, "the made-up thread budget was not refused"
    assert all(not k.startswith("unknown_") for k in kinds), kinds
