"""``download_data``: provisioning online, a named refusal offline.

Under ``EMPYREAN_OFFLINE`` the operation has no offline form (downloading the
kernel set is the whole of it), so the call refuses by name and says how to
proceed; CI runs these online, where it provisions.
"""

import os
from pathlib import Path

import empyrean
import pytest

OFFLINE = os.environ.get("EMPYREAN_OFFLINE", "") not in ("", "0")


def _refusal_is_named(err: RuntimeError) -> None:
    text = str(err)
    assert "EMPYREAN_OFFLINE" in text
    assert "refusing to provision kernels" in text
    assert "refresh=False" in text, "the refusal says how to proceed"


def test_download_data_provisions():
    if OFFLINE:
        with pytest.raises(RuntimeError) as raised:
            empyrean.download_data()
        _refusal_is_named(raised.value)
        return
    d = empyrean.download_data()
    assert (Path(d) / "de440.bsp").exists()


def test_download_data_accepts_path_argument():
    # Regression: an explicit pathlib.Path must not raise TypeError at the
    # Option<&str> FFI boundary. Coercion previously ran only on the
    # data_dir=None branch, so download_data(data_dir=Path(...)) raised.
    default = Path(empyrean.default_data_dir())
    if OFFLINE:
        # The Path is accepted (no TypeError); the refusal is the named one.
        with pytest.raises(RuntimeError) as raised:
            empyrean.download_data(data_dir=default)  # a real Path, not str
        _refusal_is_named(raised.value)
        return
    result = empyrean.download_data(data_dir=default)  # a real Path, not str
    assert Path(result) == default
    assert (default / "de440.bsp").exists()
