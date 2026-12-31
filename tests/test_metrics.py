# SPDX-License-Identifier: MIT
"""Wave-2 tests for rfbengine.metrics (M1 RF core).

Covers the pinned MetricsPacket semantics (PROJECT_PLAN decision log):
* coverage_pct — % of cells whose max-over-enabled-radios signal >= cutoff.
* cci_score — mean pairwise channel overlap_fraction over enabled AP pairs.
* roaming_overlap_pct — % of cells covered by >= 2 enabled radios.
* ap_count / per_ap — enabled APs only, floor.aps order.
* cell_edge_radius_ft — closed-form FSPL crossing along the +x ray, with the
  wall-threshold step case (r_sol <= lo) verified against an exact expectation.
* estimate_phy_mbps — monotonic in SNR, width, NSS; GI-adjusted; validates enums.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rfbengine.floor import VALID_BANDS, Wall
from rfbengine.geometry import FT_PER_M
from rfbengine.metrics import (
    ETA_PLANNING,
    GI_REFERENCE_US,
    MetricsPacket,
    PerApSummary,
    estimate_phy_mbps,
    metrics_packet,
)
from rfbengine.propagation import _CLIENT_HEIGHT_FT, compute_signal
from tests.rf_core_fixtures import (
    OMNI,
    OMNI_6,
    SECTOR,
    YAGI,
    golden_floor,
    make_ap_record,
    make_rf_floor,
)


# --------------------------------------------------------------------- coverage


def test_coverage_pct_on_synthetic_tensor():
    # 2x2 grid, 1 radio, cutoff -67: cells -60 and -67 meet >= cutoff -> 50%.
    floor = make_rf_floor([make_ap_record("ap-1")])
    t = np.array([[[-60.0], [-80.0]], [[-67.0], [-90.0]]], dtype=np.float32)
    pkt = metrics_packet(t, floor, cutoff_dbm=-67.0)
    assert pkt.coverage_pct == pytest.approx(50.0)  # -60 and -67 meet >= cutoff
    assert pkt.ap_count == 1
    assert pkt.cci_score == 0.0  # single AP -> no pairs
    assert pkt.roaming_overlap_pct == 0.0  # single radio -> never >= 2


def test_coverage_max_over_radios():
    # 1x4 grid, 2 radios: coverage uses the MAX over radios per cell.
    floor = make_rf_floor([make_ap_record("ap-1"), make_ap_record("ap-2")])
    t = np.array([[[ -80.0, -60.0], [-90.0, -80.0],
                    [-70.0, -70.0], [-100.0, -66.0]]], dtype=np.float32).reshape(1, 4, 2)
    pkt = metrics_packet(t, floor, cutoff_dbm=-67.0)
    # cells: max(-80,-60)=-60 OK; max(-90,-80)=-80 no; max(-70,-70)=-70 no
    # (-70 < -67); max(-100,-66)=-66 OK -> 2/4 = 50%
    assert pkt.coverage_pct == pytest.approx(50.0)
    # roaming: cells with >= 2 radios >= cutoff: cell0 has 1, cell3 has 1 -> 0%
    assert pkt.roaming_overlap_pct == 0.0


def test_roaming_overlap_pct():
    # 1x3 grid, 2 radios: cell1 covered by both -> 1/3.
    floor = make_rf_floor([make_ap_record("ap-1"), make_ap_record("ap-2")])
    t = np.array([[[ -60.0, -80.0],   # 1 radio covers
                    [ -60.0, -60.0],  # both cover
                    [ -80.0, -60.0]]], dtype=np.float32).reshape(1, 3, 2)
    pkt = metrics_packet(t, floor, cutoff_dbm=-67.0)
    assert pkt.coverage_pct == pytest.approx(100.0)
    assert pkt.roaming_overlap_pct == pytest.approx(100.0 / 3.0)


def test_stale_tensor_raises():
    floor = make_rf_floor([make_ap_record("ap-1"), make_ap_record("ap-2")])
    t = np.zeros((4, 4, 1), dtype=np.float32)  # only 1 radio slice
    with pytest.raises(ValueError, match="stale tensor"):
        metrics_packet(t, floor)


# --------------------------------------------------------------------- CCI


def test_cci_score_same_channel_pairs():
    # Two APs, same band+channel+width -> overlap_fraction 1.0 per pair.
    floor = make_rf_floor([make_ap_record("ap-1", band="5", channel=36),
                           make_ap_record("ap-2", band="5", channel=36)])
    t = np.zeros((8, 8, 2), dtype=np.float32)
    pkt = metrics_packet(t, floor)
    assert pkt.cci_score == pytest.approx(1.0)


def test_cci_score_mixed_pairs_mean():
    # Three APs on 5 GHz: ch36@40, ch40@40 (overlap 0.5), ch52@20 (disjoint).
    # Pairs: (36,40)=0.5, (36,52)=0.0, (40,52)=0.0 -> mean 0.5/3.
    floor = make_rf_floor([make_ap_record("ap-1", band="5", channel=36, width_mhz=40),
                           make_ap_record("ap-2", band="5", channel=40, width_mhz=40),
                           make_ap_record("ap-3", band="5", channel=52, width_mhz=20)])
    t = np.zeros((8, 8, 3), dtype=np.float32)
    pkt = metrics_packet(t, floor)
    assert pkt.cci_score == pytest.approx((0.5 + 0.0 + 0.0) / 3.0)
    assert pkt.ap_count == 3


def test_cci_disabled_aps_excluded():
    # A disabled AP must not contribute to CCI or per_ap.
    floor = make_rf_floor([make_ap_record("ap-1", band="5", channel=36),
                           make_ap_record("ap-2", band="5", channel=36, enabled=False)])
    t = np.zeros((8, 8, 1), dtype=np.float32)
    pkt = metrics_packet(t, floor)
    assert pkt.ap_count == 1
    assert pkt.cci_score == 0.0
    assert [s.ap_id for s in pkt.per_ap] == ["ap-1"]


# --------------------------------------------------------------------- per_ap / cell edge


def test_per_ap_order_and_fields():
    floor = golden_floor()
    t = compute_signal(floor, 1.0)
    pkt = metrics_packet(t, floor)
    assert pkt.ap_count == 3
    assert [s.ap_id for s in pkt.per_ap] == ["ap-g1", "ap-g2", "ap-g3"]
    for s, ap in zip(pkt.per_ap, [a for a in floor.aps if a.enabled]):
        assert s.position_ft == (float(ap.x_ft), float(ap.y_ft))
        enabled_band = next(b for b in VALID_BANDS if ap.bands[b].enabled)
        assert s.channel == ap.bands[enabled_band].channel
        assert s.tx_power_dbm == pytest.approx(ap.tx_power_dbm)


def test_cell_edge_radius_free_space_closed_form():
    # Single isotropic AP, no walls: signal(r) = tx + gain - FSPL(r) crosses the
    # cutoff at r where FSPL(r) = tx + gain - cutoff. Solve in closed form.
    ap = make_ap_record("ap-1", x_ft=5.0, y_ft=5.0, band="5", antenna_id=OMNI,
                        tx_power_dbm=20.0)
    floor = make_rf_floor([ap])
    t = compute_signal(floor, 1.0)
    # cutoff -50 -> crossing at ~60 ft, inside the 100 ft extent (r_max = 95).
    pkt = metrics_packet(t, floor, cutoff_dbm=-50.0)
    edge = pkt.per_ap[0].cell_edge_radius_ft
    assert edge is not None
    # Closed form: 20log10(r_m) + 20log10(f) - 27.55 = tx + gain - cutoff
    freq = 5180.0  # 5 GHz ch36 center (catalog authority)
    budget = 20.0 + 2.0 - (-50.0)  # tx + gain - cutoff
    r_m = 10.0 ** ((budget - 20.0 * math.log10(freq) + 27.55) / 20.0)
    # FSPL is over slant range: horizontal r = sqrt(slant^2 - v^2), with the
    # fixture AP at 9 ft and the 5 ft client height -> v = 4 ft.
    slant_ft = r_m / FT_PER_M
    v = 9.0 - _CLIENT_HEIGHT_FT
    expected = math.sqrt(slant_ft ** 2 - v ** 2)
    assert edge == pytest.approx(expected, rel=1e-9)
    # Sanity: the edge sits inside the floor extent and matches the tensor's
    # first cutoff crossing along +x.
    assert 0.0 < edge < 100.0
    # With the default cutoff (-67) the same AP never reaches the cutoff within
    # the extent (solution ~426 ft > r_max=95) -> None.
    pkt67 = metrics_packet(t, floor, cutoff_dbm=-67.0)
    assert pkt67.per_ap[0].cell_edge_radius_ft is None


def test_cell_edge_radius_wall_threshold_step():
    # Frozen regression: wall loss can push the solved crossing radius BELOW the
    # wall threshold itself (r_sol <= lo). The signal then first reaches the
    # cutoff exactly AT the wall step, so the edge must report the threshold,
    # not None. (Probe-verified: tx=20, gain=2, cutoff=-50, drywall@5GHz=4 dB,
    # wall at x=50 with AP at x=5 -> threshold 45 ft; free-space solution 60 ft.)
    ap = make_ap_record("ap-1", x_ft=5.0, y_ft=5.0, band="5", antenna_id=OMNI,
                        tx_power_dbm=20.0)
    wall = Wall(id="w-1", points_ft=[[50.0, 0.0], [50.0, 75.0]],
                material_id="drywall", snap="none")
    floor = make_rf_floor([ap], walls=[wall])
    t = compute_signal(floor, 1.0)
    pkt = metrics_packet(t, floor, cutoff_dbm=-50.0)
    assert pkt.per_ap[0].cell_edge_radius_ft == pytest.approx(45.0, rel=1e-9)


def test_cell_edge_radius_none_when_ap_at_edge():
    # AP at/past the floor's right edge -> no +x extent -> None.
    ap = make_ap_record("ap-1", x_ft=100.0, y_ft=5.0, band="5")
    floor = make_rf_floor([ap])  # extent 100 ft wide
    t = compute_signal(floor, 1.0)
    pkt = metrics_packet(t, floor)
    assert pkt.per_ap[0].cell_edge_radius_ft is None


def test_cell_edge_directional_gain_rotates():
    # yagi_30deg (gain 14, sidelobe -15): bore-sight along rotation_deg. An AP
    # rotated 180 deg points its main lobe at -x; the +x ray sees the sidelobe,
    # shrinking the cell edge by exactly 15 dB of budget (FSPL ratio 10^(15/20)).
    ap_main = make_ap_record("ap-1", x_ft=5.0, y_ft=5.0, band="5",
                             antenna_id=YAGI, rotation_deg=0.0)
    ap_rot = make_ap_record("ap-1", x_ft=5.0, y_ft=5.0, band="5",
                            antenna_id=YAGI, rotation_deg=180.0)
    # cutoff -35 keeps both the main-lobe (~42 ft) and sidelobe (~6.4 ft)
    # solutions inside the 100 ft extent (r_max = 95 ft) and above the 1 m
    # FSPL clamp.
    e_main = metrics_packet(compute_signal(make_rf_floor([ap_main]), 1.0),
                            make_rf_floor([ap_main]), cutoff_dbm=-35.0
                            ).per_ap[0].cell_edge_radius_ft
    e_rot = metrics_packet(compute_signal(make_rf_floor([ap_rot]), 1.0),
                           make_rf_floor([ap_rot]), cutoff_dbm=-35.0
                           ).per_ap[0].cell_edge_radius_ft
    assert e_main is not None and e_rot is not None
    # 15 dB less budget -> SLANT range smaller by 10^(15/20); horizontal radii
    # relate through the 4 ft vertical separation (fixture 9 ft, client 5 ft).
    v = 9.0 - _CLIENT_HEIGHT_FT
    slant_main = math.hypot(e_main, v)
    slant_rot = math.hypot(e_rot, v)
    assert slant_rot == pytest.approx(slant_main * 10.0 ** (-15.0 / 20.0), rel=1e-9)


# --------------------------------------------------------------------- estimate_phy_mbps


def test_estimate_phy_mbps_monotonic():
    base = estimate_phy_mbps("5", 80, 2, 800, 20.0)
    # Monotonic in SNR.
    snrs = [v * 2.0 for v in range(1, 11)]
    prev = -math.inf
    for s in snrs:
        v = estimate_phy_mbps("5", 80, 2, 800, s)
        assert v > prev
        prev = v
    # Monotonic in width (same band, valid widths).
    prev = -math.inf
    for w in (20, 40, 80, 160):
        v = estimate_phy_mbps("5", w, 2, 800, 20.0)
        assert v > prev
        prev = v
    # Monotonic in spatial streams.
    prev = -math.inf
    for n in (1, 2, 3, 4, 8):
        v = estimate_phy_mbps("5", 80, n, 800, 20.0)
        assert v > prev
        prev = v


def test_estimate_phy_mbps_formula_and_gi():
    # Exact formula: NSS * width * log2(1 + 10^(snr/10)) * ETA * gi_factor.
    snr_db, width, nss, gi = 25.0, 160, 4, 1600
    snr_lin = 10.0 ** (snr_db / 10.0)
    expected = (nss * width * math.log2(1.0 + snr_lin)
                * ETA_PLANNING
                * (1.0 - 0.1 * math.log2(gi / GI_REFERENCE_US)))
    assert estimate_phy_mbps("6", width, nss, gi, snr_db) == pytest.approx(expected, rel=1e-12)
    # GI factor ordering: 400 > 800 > 1600 (longer GI = more overhead).
    assert estimate_phy_mbps("5", 80, 2, 400, 20.0) > estimate_phy_mbps("5", 80, 2, 800, 20.0) > estimate_phy_mbps("5", 80, 2, 1600, 20.0)


def test_estimate_phy_mbps_validation():
    with pytest.raises(ValueError):
        estimate_phy_mbps("9", 80, 2, 800, 20.0)       # bad band
    with pytest.raises(ValueError):
        estimate_phy_mbps("5", 30, 2, 800, 20.0)       # bad width
    with pytest.raises(ValueError):
        estimate_phy_mbps("5", 80, 2, 1200, 20.0)      # bad GI
    with pytest.raises(ValueError):
        estimate_phy_mbps("5", 80, 0, 800, 20.0)       # zero streams
    with pytest.raises(ValueError):
        estimate_phy_mbps("5", 80, 2, 800, float("nan"))  # non-finite SNR


def test_metrics_packet_is_frozen_dataclass():
    pkt = MetricsPacket(coverage_pct=1.0, cci_score=0.0, roaming_overlap_pct=0.0,
                        ap_count=0, per_ap=[])
    with pytest.raises(Exception):
        pkt.coverage_pct = 2.0  # frozen dataclass


def test_headless_imports_pull_no_qt():
    import sys as _sys

    import rfbengine.metrics  # noqa: F401
    assert "PyQt6" not in _sys.modules
