"""An observation file the reader refuses is a typed error: which refusal, at
which line, naming which column, over which value.

The cases are the Rust wrapper's, so the channels agree: the same file gives
the same kind, line, column and value.
"""

from __future__ import annotations

import empyrean
import pytest
from empyrean import AdesParseError

HEADER = "permID|mode|stn|obsTime|ra|dec|astCat"
ROW = "433|CCD|F51|2020-01-01T00:00:00.000Z|10.0|10.0|Gaia2016"


def _refused(text: str) -> AdesParseError:
    empyrean.initialize()
    with pytest.raises(AdesParseError) as info:
        empyrean.read_ades(text)
    return info.value


@pytest.mark.parametrize(
    ("text", "kind", "line", "column", "value"),
    [
        (f"# version=2017\n{HEADER}|fooBar\n{ROW}|1\n", "unknown_column", 2, "fooBar", None),
        (f"# version=2017\n{ROW}\n", "data_row_without_header", 2, None, None),
        (
            f"# version=2017\n{HEADER}|deprecated\n{ROW}|Y\n",
            "invalid_deprecated_mark",
            3,
            None,
            "Y",
        ),
        (
            f"# version=2017\n{HEADER}\n{ROW.replace('|10.0|10.0|', '|abc|10.0|')}\n",
            "parse_float",
            3,
            "ra",
            "abc",
        ),
        ("this is not an observation line\n", "mpc80_parse_error", 1, None, None),
    ],
)
def test_a_refusal_carries_its_kind_line_column_and_value(text, kind, line, column, value):
    e = _refused(text)
    assert (e.kind, e.line, e.column, e.value) == (kind, line, column, value)
    assert isinstance(e, ValueError)
    assert e.reader_message and str(e)


def test_a_failure_that_is_not_a_refusal_is_not_one():
    empyrean.initialize()
    with pytest.raises(Exception) as info:
        empyrean.read_ades("a\0b")
    assert not isinstance(info.value, AdesParseError)
