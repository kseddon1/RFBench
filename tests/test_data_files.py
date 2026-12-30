# SPDX-License-Identifier: MIT
"""Schema-shape tests for the static data catalogs (M1 wave 1).

Parses data/channels.json, data/materials.json, data/antennas.json and checks
the pinned shapes: band/channel/width structure, material loss_db keys and
estimate labeling, antenna omnidirectional/directional coverage, and that every
material_id referenced by the test suite exists in materials.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data"

CHANNELS_JSON = DATA / "channels.json"
MATERIALS_JSON = DATA / "materials.json"
ANTENNAS_JSON = DATA / "antennas.json"

EXPECTED_24 = set(range(1, 15))
EXPECTED_5 = {36, 40, 44, 48, 52, 56, 60, 64,
              100, 104, 108, 112, 116, 120, 124, 128, 132, 136, 140, 144,
              149, 153, 157, 161, 165}
EXPECTED_6 = set(range(1, 234, 4))

#: Material ids referenced by the RFBench test suite (spec §8 minimum set).
MATERIAL_IDS_USED_BY_TESTS = {"drywall", "concrete", "brick", "glass",
                              "metal_stud", "wood"}


def _load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ----------------------------------------------------------- JSON validity

@pytest.mark.parametrize("path", [CHANNELS_JSON, MATERIALS_JSON, ANTENNAS_JSON])
def test_data_file_is_valid_json(path: Path):
    assert path.exists(), f"missing {path}"
    doc = _load(path)
    assert isinstance(doc, dict)
    assert isinstance(doc.get("version"), str)
    assert isinstance(doc.get("generated"), str)


# ------------------------------------------------------------ channels.json

def test_channels_bands_shape():
    doc = _load(CHANNELS_JSON)
    bands = doc["bands"]
    assert set(bands) == {"2.4", "5", "6"}
    for band, bdata in bands.items():
        widths = bdata["widths_mhz"]
        assert isinstance(widths, list) and widths
        assert all(isinstance(w, int) and w > 0 for w in widths)
        assert len(set(widths)) == len(widths)
        channels = bdata["channels"]
        assert isinstance(channels, list) and channels
        seen = set()
        for entry in channels:
            assert isinstance(entry["channel"], int)
            assert isinstance(entry["center_mhz"], (int, float))
            assert isinstance(entry["dfs"], bool)
            assert isinstance(entry["notes"], str)
            assert entry["channel"] not in seen
            seen.add(entry["channel"])
    assert {e["channel"] for e in bands["2.4"]["channels"]} == EXPECTED_24
    assert {e["channel"] for e in bands["5"]["channels"]} == EXPECTED_5
    assert {e["channel"] for e in bands["6"]["channels"]} == EXPECTED_6
    assert len(EXPECTED_6) == 59


def test_channels_widths_per_band():
    bands = _load(CHANNELS_JSON)["bands"]
    assert bands["2.4"]["widths_mhz"] == [20, 40]
    assert bands["5"]["widths_mhz"] == [20, 40, 80, 160]
    assert bands["6"]["widths_mhz"] == [20, 40, 80, 160]


def test_channels_center_formulas_in_data():
    bands = _load(CHANNELS_JSON)["bands"]
    centers_24 = {e["channel"]: e["center_mhz"] for e in bands["2.4"]["channels"]}
    centers_5 = {e["channel"]: e["center_mhz"] for e in bands["5"]["channels"]}
    centers_6 = {e["channel"]: e["center_mhz"] for e in bands["6"]["channels"]}
    # 2.4 GHz: 2407 + 5*n for n = 1..13; ch 14 = 2484
    assert all(centers_24[n] == 2407 + 5 * n for n in range(1, 14))
    assert centers_24[14] == 2484
    # 5 GHz: 5000 + 5*n
    assert all(c == 5000 + 5 * n for n, c in centers_5.items())
    # 6 GHz: 5950 + 5*n for n = 1, 5, ..., 233
    assert all(c == 5950 + 5 * n for n, c in centers_6.items())
    # spot anchors from vendor tables
    assert centers_24[1] == 2412 and centers_24[11] == 2462
    assert centers_5[36] == 5180 and centers_5[165] == 5825
    assert centers_6[1] == 5955 and centers_6[233] == 7115


def test_channels_dfs_flags():
    bands = _load(CHANNELS_JSON)["bands"]
    dfs_5 = {e["channel"] for e in bands["5"]["channels"] if e["dfs"]}
    assert dfs_5 == {52, 56, 60, 64} | set(range(100, 145, 4))
    assert not any(e["dfs"] for e in bands["2.4"]["channels"])
    assert not any(e["dfs"] for e in bands["6"]["channels"])
    # 2.4 GHz ch 12-14 flagged region-dependent per spec §8
    notes_24 = {e["channel"]: e["notes"] for e in bands["2.4"]["channels"]}
    for n in (12, 13, 14):
        assert "not FCC" in notes_24[n] or "Japan" in notes_24[n]


def test_channels_provenance_records_vendor_sources():
    doc = _load(CHANNELS_JSON)
    prov = doc["provenance"]
    sources = prov["sources"]
    assert len(sources) >= 2
    hosts = set()
    for src in sources:
        assert src["url"].startswith("https://")
        assert isinstance(src["accessed"], str) and src["accessed"]
        host = src["url"].split("/")[2]
        hosts.add(host)
    # two-vendor rule: at least two independent vendor domains reproduced
    assert len(hosts) >= 2
    vendors = {"cisco.com", "ruckusnetworks.com", "ruckuswireless.com",
               "arista.com", "arista.my.site.com", "electronics-notes.com",
               "espressif.com", "huawei.com", "rftools.io"}
    assert any(v in h for h in hosts for v in vendors)
    assert isinstance(doc["overlap"]["formula"], str)


# ---------------------------------------------------------- materials.json

def test_materials_schema_shape():
    doc = _load(MATERIALS_JSON)
    materials = doc["materials"]
    assert isinstance(materials, list) and materials
    ids = [m["id"] for m in materials]
    assert len(ids) == len(set(ids)), "duplicate material ids"
    for m in materials:
        assert isinstance(m["id"], str) and m["id"]
        assert isinstance(m["name"], str) and m["name"]
        loss = m["loss_db"]
        assert isinstance(loss, dict)
        assert set(loss) >= {"2.4", "5", "6"}
        for band, db in loss.items():
            assert band in {"2.4", "5", "6"}
            assert isinstance(db, (int, float)) and db >= 0
        # hard rule: estimates must be labeled as estimates
        assert "estimate" in m["notes"].lower()


def test_materials_required_ids_exist():
    """Every material_id referenced by the test suite exists in the catalog."""
    ids = {m["id"] for m in _load(MATERIALS_JSON)["materials"]}
    missing = MATERIAL_IDS_USED_BY_TESTS - ids
    assert not missing, f"missing material ids: {missing}"
    # sanity: the spec §8 minimum set is present
    assert MATERIAL_IDS_USED_BY_TESTS <= ids


# ----------------------------------------------------------- antennas.json

def test_antennas_schema_shape():
    doc = _load(ANTENNAS_JSON)
    antennas = doc["antennas"]
    assert isinstance(antennas, list) and antennas
    ids = [a["id"] for a in antennas]
    assert len(ids) == len(set(ids)), "duplicate antenna ids"
    for a in antennas:
        assert isinstance(a["id"], str) and a["id"]
        assert isinstance(a["name"], str) and a["name"]
        assert isinstance(a["gain_dbi"], (int, float))
        bw = a["beamwidth_deg"]
        assert bw is None or (isinstance(bw, (int, float)) and bw > 0)
        side = a["sidelobe_db"]
        assert side is None or isinstance(side, (int, float))
        assert isinstance(a["notes"], str) and a["notes"]


def test_antennas_omni_and_directional_present():
    antennas = _load(ANTENNAS_JSON)["antennas"]
    omni = [a for a in antennas if a["beamwidth_deg"] is None]
    directional = [a for a in antennas if a["beamwidth_deg"] is not None]
    assert omni, "at least one omnidirectional entry required"
    assert directional, "at least one directional entry required"
