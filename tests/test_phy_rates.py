# SPDX-License-Identifier: MIT
"""rfbengine.phy_rates — 802.11ax PHY rate from RSSI / width / streams."""

from __future__ import annotations

import pytest

from rfbengine.phy_rates import (
    HE_MAX_MCS,
    he_min_sensitivity_dbm,
    he_phy_rate,
    he_rate_mbps,
)


@pytest.mark.parametrize("mcs,width,nss,published", [
    # Published 802.11ax rates at 0.8 us GI.
    (0, 20, 1, 8.6),
    (11, 20, 1, 143.4),
    (7, 40, 1, 172.1),
    (9, 80, 2, 960.8),
    (11, 80, 2, 1201.0),
    (11, 160, 1, 1201.0),
    (11, 160, 8, 9607.8),
])
def test_rates_match_published_he_values(mcs, width, nss, published):
    assert round(he_rate_mbps(mcs, width, nss, 800), 1) == pytest.approx(published, abs=0.1)


def test_guard_interval_scales_symbol_time():
    # 1.6 us GI: T_sym 14.4 vs 13.6 us.
    assert he_rate_mbps(7, 40, 1, 1600) == pytest.approx(
        he_rate_mbps(7, 40, 1, 800) * 13.6 / 14.4)
    # 0.4 us is not an HE guard interval: rated at 0.8 us.
    assert he_rate_mbps(7, 40, 1, 400) == he_rate_mbps(7, 40, 1, 800)
    assert he_phy_rate(-40, 40, 1, 400).gi_ns == 800


def test_sensitivity_rises_3db_per_width_doubling():
    assert he_min_sensitivity_dbm(0, 20) == -82
    assert he_min_sensitivity_dbm(0, 40) == -79
    assert he_min_sensitivity_dbm(0, 80) == -76
    assert he_min_sensitivity_dbm(11, 160) == -43


def test_mcs_selection_from_rssi():
    # 80 MHz: MCS 9 needs -51, MCS 10 needs -48.
    r = he_phy_rate(-50.0, 80, 2)
    assert (r.mcs, r.modulation) == (9, "256-QAM 5/6")
    assert r.rate_mbps == pytest.approx(he_rate_mbps(9, 80, 2))
    assert r.min_rssi_dbm == -51
    # Exactly at a threshold counts as meeting it.
    assert he_phy_rate(-48.0, 80, 2).mcs == 10
    # Strong signal caps at the top MCS.
    assert he_phy_rate(-20.0, 20, 1).mcs == HE_MAX_MCS
    # Below MCS 0 -> no link.
    assert he_phy_rate(-77.0, 80, 2) is None
    assert he_phy_rate(float("-inf"), 20, 1) is None


def test_more_streams_and_width_never_slower_at_same_mcs():
    assert he_rate_mbps(5, 80, 4) == pytest.approx(2 * he_rate_mbps(5, 80, 2))
    assert he_rate_mbps(5, 80, 1) > he_rate_mbps(5, 40, 1) > he_rate_mbps(5, 20, 1)


@pytest.mark.parametrize("kwargs", [
    dict(rssi_dbm=-50, width_mhz=30, spatial_streams=1),
    dict(rssi_dbm=-50, width_mhz=20, spatial_streams=0),
    dict(rssi_dbm=-50, width_mhz=20, spatial_streams=9),
    dict(rssi_dbm=-50, width_mhz=20, spatial_streams=True),
])
def test_invalid_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        he_phy_rate(**kwargs)
