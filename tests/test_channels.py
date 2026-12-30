# SPDX-License-Identifier: MIT
"""Tests for rfbengine.channels — channel authority + overlap math (M1 wave 1).

Covers: catalog loads all three bands; is_valid rejects invalid
band/channel/width combos; overlap_fraction symmetry, same-channel = 1.0,
disjoint = 0.0, monotonicity for adjacent widths; ambiguous plain channel
numbers raise instead of guessing; headless import (no PyQt6).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import rfbengine.channels as channels_mod
from rfbengine.channels import ChannelCatalog, ChannelInfo, default_channels_path

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANNELS_JSON = REPO_ROOT / "data" / "channels.json"

EXPECTED_24 = set(range(1, 15))                      # 1..14
EXPECTED_5 = {36, 40, 44, 48, 52, 56, 60, 64,
              100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144,
              149, 153, 157, 161, 165}
EXPECTED_6 = set(range(1, 234, 4))                    # 1,5,...,233 (59 channels)


@pytest.fixture(scope="module")
def catalog() -> ChannelCatalog:
    return ChannelCatalog.load(CHANNELS_JSON)


# --------------------------------------------------------------- catalog load

def test_default_path_points_at_data_file():
    assert default_channels_path() == CHANNELS_JSON
    assert CHANNELS_JSON.exists()


def test_catalog_loads_all_three_bands(catalog: ChannelCatalog):
    assert set(catalog.bands) >= {"2.4", "5", "6"}
    assert set(catalog.channel_numbers("2.4")) == EXPECTED_24
    assert set(catalog.channel_numbers("5")) == EXPECTED_5
    assert set(catalog.channel_numbers("6")) == EXPECTED_6


def test_flattened_rows_consistent_with_indexes(catalog: ChannelCatalog):
    for band, expected in (("2.4", EXPECTED_24), ("5", EXPECTED_5), ("6", EXPECTED_6)):
        rows = catalog.channels_for_band(band)
        widths = catalog.widths_for_band(band)
        assert len(rows) == len(expected) * len(widths)
        assert {r.channel for r in rows} == expected
        for r in rows:
            assert isinstance(r, ChannelInfo)
            assert r.band == band
            assert r.width_mhz in widths
            assert isinstance(r.dfs, bool)
            assert isinstance(r.notes, str)
        # rows sorted by (channel, width)
        assert [(r.channel, r.width_mhz) for r in rows] == sorted(
            (r.channel, r.width_mhz) for r in rows)


def test_24ghz_center_formula(catalog: ChannelCatalog):
    for n in range(1, 14):
        assert catalog.center_mhz("2.4", n) == pytest.approx(2407 + 5 * n)
    assert catalog.center_mhz("2.4", 14) == pytest.approx(2484)


def test_5ghz_center_formula(catalog: ChannelCatalog):
    for n in sorted(EXPECTED_5):
        assert catalog.center_mhz("5", n) == pytest.approx(5000 + 5 * n)
    assert catalog.center_mhz("5", 36) == pytest.approx(5180)
    assert catalog.center_mhz("5", 165) == pytest.approx(5825)


def test_6ghz_center_formula(catalog: ChannelCatalog):
    assert len(EXPECTED_6) == 59
    for n in sorted(EXPECTED_6):
        assert catalog.center_mhz("6", n) == pytest.approx(5950 + 5 * n)
    assert catalog.center_mhz("6", 1) == pytest.approx(5955)
    assert catalog.center_mhz("6", 233) == pytest.approx(7115)


# ------------------------------------------------------------------- is_valid

VALID_COMBOS = [
    ("2.4", 1, 20), ("2.4", 14, 20), ("2.4", 13, 40),
    ("5", 36, 20), ("5", 52, 20), ("5", 100, 80), ("5", 149, 20), ("5", 165, 20),
    ("6", 1, 20), ("6", 5, 40), ("6", 233, 20), ("6", 1, 160),
]

INVALID_COMBOS = [
    ("x", 1, 20),          # unknown band
    ("", 1, 20),           # empty band
    ("2.4", 0, 20),        # channel below range
    ("2.4", 15, 20),       # channel above range
    ("2.4", 99, 20),       # nonsense channel
    ("2.4", 1, 80),        # width not allowed on 2.4 GHz
    ("2.4", 1, 0),         # zero width
    ("2.4", 1, -20),       # negative width
    ("5", 34, 20),         # not in US plan (documented omission)
    ("5", 96, 20),         # documented omission: not in US vendor lists
    ("5", 36, 30),         # non-standard width
    ("5", "36a", 20),      # malformed channel string
    ("6", 2, 20),          # 6 GHz plan steps by 4 from ch 1
    ("6", 3, 20),
    ("6", 237, 20),        # above ch 233
    ("6", 1, 320),          # 320 MHz not in catalog widths
]


@pytest.mark.parametrize("band,channel,width", VALID_COMBOS)
def test_is_valid_accepts(catalog: ChannelCatalog, band, channel, width):
    assert catalog.is_valid(band, channel, width) is True


@pytest.mark.parametrize("band,channel,width", INVALID_COMBOS)
def test_is_valid_rejects(catalog: ChannelCatalog, band, channel, width):
    assert catalog.is_valid(band, channel, width) is False


def test_is_valid_accepts_string_channel(catalog: ChannelCatalog):
    assert catalog.is_valid("5", "36", 20) is True
    assert catalog.is_valid("2.4", "14", 20) is True


def test_dfs_flags(catalog: ChannelCatalog):
    dfs_5 = {c for c in sorted(EXPECTED_5) if catalog.is_dfs("5", c)}
    assert dfs_5 == {52, 56, 60, 64} | set(range(100, 145, 4))
    assert not any(catalog.is_dfs("2.4", c) for c in EXPECTED_24)
    assert not any(catalog.is_dfs("6", c) for c in EXPECTED_6)


# ---------------------------------------------------------- overlap_fraction

def test_overlap_symmetry(catalog: ChannelCatalog):
    pairs = [
        ("2.4:1", 20, "2.4:2", 20),
        ("2.4:1", 40, "2.4:2", 20),
        ("5:36", 20, "5:40", 40),
        ("5:36", 80, "5:149", 160),
        ("6:1", 20, "6:233", 20),
        ("2.4:1", 20, "6:1", 20),
        (36, 40, 40, 80),
    ]
    for a, wa, b, wb in pairs:
        assert catalog.overlap_fraction(a, wa, b, wb) == catalog.overlap_fraction(b, wb, a, wa)


def test_overlap_same_channel_same_width_is_one(catalog: ChannelCatalog):
    # unambiguous plain ints, string channels, qualified strings, tuples
    assert catalog.overlap_fraction(36, 20, 36, 20) == 1.0
    assert catalog.overlap_fraction("5:36", 20, "5:36", 20) == 1.0
    assert catalog.overlap_fraction(("6", 5), 40, "6:5", 40) == 1.0
    for w in (20, 40, 80, 160):
        assert catalog.overlap_fraction("2.4:1", w, "2.4:1", w) == 1.0
    # same channel, different widths: narrower fully contained -> 1.0
    assert catalog.overlap_fraction("5:36", 20, "5:36", 160) == 1.0


def test_overlap_disjoint_is_zero(catalog: ChannelCatalog):
    # 2.4 GHz ch 1 vs ch 5: centers 20 MHz apart, 20 MHz widths -> touching, zero overlap
    assert catalog.overlap_fraction("2.4:1", 20, "2.4:5", 20) == 0.0
    # 5 GHz adjacent channels are orthogonal at 20 MHz
    assert catalog.overlap_fraction("5:36", 20, "5:40", 20) == 0.0
    # cross-band pairs are always disjoint (2.4/5/6 spectra do not overlap)
    assert catalog.overlap_fraction("2.4:1", 40, "6:1", 40) == 0.0
    assert catalog.overlap_fraction("5:165", 20, "6:1", 20) == 0.0
    assert catalog.overlap_fraction("2.4:14", 20, "6:233", 20) == 0.0


def test_overlap_monotonic_in_width(catalog: ChannelCatalog):
    # 2.4 GHz adjacent channels (5 MHz spacing): overlap grows with width
    fracs = [catalog.overlap_fraction("2.4:1", w, "2.4:2", w) for w in (20, 40)]
    assert fracs == [0.75, 0.875]
    assert all(x <= y for x, y in zip(fracs, fracs[1:]))
    # 5 GHz adjacent channels (20 MHz spacing): non-decreasing as width grows
    fracs = [catalog.overlap_fraction("5:36", w, "5:40", w) for w in (20, 40, 80, 160)]
    assert fracs == [0.0, 0.5, 0.75, 0.875]
    assert all(x <= y for x, y in zip(fracs, fracs[1:]))
    # mixed widths stay within [0, 1] and are symmetric
    for wa in (20, 40, 80, 160):
        for wb in (20, 40, 80, 160):
            f = catalog.overlap_fraction("2.4:1", wa, "2.4:3", wb)
            assert 0.0 <= f <= 1.0
            assert f == catalog.overlap_fraction("2.4:3", wb, "2.4:1", wa)


def test_overlap_ambiguous_plain_number_raises(catalog: ChannelCatalog):
    # channel number 1 exists in both 2.4 GHz and 6 GHz
    with pytest.raises(ValueError, match="ambiguous"):
        catalog.overlap_fraction(1, 20, 1, 20)
    # channel numbers 149-165 exist in both 5 GHz and 6 GHz
    with pytest.raises(ValueError, match="ambiguous"):
        catalog.overlap_fraction(149, 20, 149, 20)
    # ...but band-qualified identifiers resolve exactly
    assert catalog.overlap_fraction("2.4:1", 20, "6:1", 20) == 0.0
    assert catalog.overlap_fraction("5:149", 20, "5:149", 20) == 1.0


def test_overlap_unknown_channel_raises(catalog: ChannelCatalog):
    with pytest.raises(ValueError):
        catalog.overlap_fraction(999, 20, 999, 20)
    with pytest.raises(ValueError):
        catalog.overlap_fraction("6:999", 20, "6:1", 20)
    with pytest.raises(ValueError):
        catalog.overlap_fraction("x:1", 20, "x:1", 20)


def test_overlap_invalid_width_raises(catalog: ChannelCatalog):
    for bad_width in (0, -20, "abc", None):
        with pytest.raises(ValueError):
            catalog.overlap_fraction("5:36", bad_width, "5:40", 20)


# ------------------------------------------------------------- robustness

def test_load_rejects_malformed(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        ChannelCatalog.load(bad)
    wrong_shape = tmp_path / "shape.json"
    wrong_shape.write_text('{"hello": 1}', encoding="utf-8")
    with pytest.raises(ValueError):
        ChannelCatalog.load(wrong_shape)
    with pytest.raises(ValueError):
        ChannelCatalog.load(tmp_path / "missing.json")


def test_headless_import_without_qt():
    # Hard rule: rfbengine is Qt-free. This test module itself only imports
    # rfbengine.channels, so PyQt6 must not be present in sys.modules.
    assert "PyQt6" not in sys.modules
    assert channels_mod.__name__ == "rfbengine.channels"
