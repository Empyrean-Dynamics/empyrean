"""Staging the data packages never replaces a link the user made.

``initialize()`` without a data directory links the kernels the installed data
packages supply into the data directory. It replaces a link a package left (a
target that is gone, or one inside the directory the packages install under)
and keeps a real file and a link the user made to a file of their own. No
kernel is read: the files here are stand-ins, and the Earth-orientation slots
(which are verified by content) are left out of the packages dictionary.
"""

import os
from pathlib import Path

import empyrean
import pytest


def _stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    site = tmp_path / "site-packages"
    (site / "naif_de440").mkdir(parents=True)
    (site / "jpl_small_bodies").mkdir()
    de440 = site / "naif_de440" / "de440.bsp"
    sb441 = site / "jpl_small_bodies" / "sb441-n16.bsp"
    de440.write_bytes(b"package de440")
    sb441.write_bytes(b"package sb441")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("EMPYREAN_DATA_DIR", str(data))
    return site, data, {"de440": str(de440), "sb441_n16": str(sb441)}


def test_a_link_the_user_made_to_a_file_of_their_own_is_kept(tmp_path, monkeypatch):
    _site, data, b612 = _stage(tmp_path, monkeypatch)
    mine = tmp_path / "my_own_de440.bsp"
    mine.write_bytes(b"mine")
    (data / "de440.bsp").symlink_to(mine)

    empyrean._stage_b612_cache(b612)

    assert os.readlink(data / "de440.bsp") == str(mine), "the user's own link was replaced"
    assert (data / "de440.bsp").read_bytes() == b"mine"
    # The kernel with no link of the user's is linked to the package's file.
    assert os.readlink(data / "sb441-n16.bsp") == b612["sb441_n16"]


def test_a_link_a_package_left_is_replaced(tmp_path, monkeypatch):
    site, data, b612 = _stage(tmp_path, monkeypatch)
    # A link into an older copy of a package under the same install directory,
    # and a link whose target was removed with its package.
    old = site / "naif_de440_old" / "de440.bsp"
    old.parent.mkdir()
    old.write_bytes(b"older package")
    (data / "de440.bsp").symlink_to(old)
    (data / "sb441-n16.bsp").symlink_to(tmp_path / "removed_package" / "sb441-n16.bsp")

    empyrean._stage_b612_cache(b612)

    assert os.readlink(data / "de440.bsp") == b612["de440"]
    assert os.readlink(data / "sb441-n16.bsp") == b612["sb441_n16"]


def test_a_real_file_is_kept(tmp_path, monkeypatch):
    _site, data, b612 = _stage(tmp_path, monkeypatch)
    (data / "de440.bsp").write_bytes(b"fetched by hand")

    empyrean._stage_b612_cache(b612)

    assert not (data / "de440.bsp").is_symlink()
    assert (data / "de440.bsp").read_bytes() == b"fetched by hand"
