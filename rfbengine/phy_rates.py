# SPDX-License-Identifier: MIT
"""802.11ax (Wi-Fi 6 / HE) PHY data rate from signal strength (headless).

Used by the canvas Coverage Snapshot to answer "what link rate would a client
get here?" for a given channel width, spatial-stream count and RSSI.

Model
-----
1. **MCS selection** — the highest HE MCS (0..11) whose IEEE 802.11ax minimum
   receiver sensitivity the RSSI meets. Sensitivities are the 20 MHz values
   below; each doubling of channel width spreads the same power over twice the
   bandwidth, so the requirement rises by 3 dB per doubling (40 MHz +3,
   80 MHz +6, 160 MHz +9). Below MCS 0's threshold there is no link (None).
2. **Rate** — computed from the HE PHY formula rather than a typed-in table::

       rate_mbps = N_SD(width) * N_BPSCS(mcs) * R(mcs) * N_SS / T_SYM_us

   with data subcarriers N_SD = 234 / 468 / 980 / 1960 (20/40/80/160 MHz) and
   symbol time T_SYM = 12.8 us + guard interval. At 0.8 us GI this reproduces
   the published HE rates (e.g. 20 MHz MCS 0 1SS = 8.6, 80 MHz MCS 11 2SS =
   1201.0 Mb/s).

Assumptions (state them where the number is shown):

* RSSI only — no noise floor or interference term (SNR/SINR is not modelled);
  the IEEE sensitivities are conservative minimums, and real clients are often
  several dB better.
* The client supports the AP's stream count and width.
* RFBench stores the guard interval as 400 / 800 / 1600 (ns, in the field
  ``APRecord.guard_interval_us``). 0.4 us is not an 802.11ax guard interval
  (it is a VHT/Wi-Fi 5 option), so an AP set to 400 is rated at 0.8 us and
  :attr:`PhyRate.gi_ns` reports 800.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "PhyRate",
    "he_phy_rate",
    "he_rate_mbps",
    "he_min_sensitivity_dbm",
    "HE_MODULATION",
    "HE_MAX_MCS",
]

#: Data subcarriers per HE channel width (full-band RU).
_N_SD: dict[int, int] = {20: 234, 40: 468, 80: 980, 160: 1960}
#: Coded bits per subcarrier and coding rate, per HE MCS 0..11.
_N_BPSCS = (1, 2, 2, 4, 4, 6, 6, 6, 8, 8, 10, 10)
_CODING = (1 / 2, 1 / 2, 3 / 4, 1 / 2, 3 / 4, 2 / 3, 3 / 4, 5 / 6, 3 / 4, 5 / 6, 3 / 4, 5 / 6)
#: Human-readable modulation + coding per MCS.
HE_MODULATION = (
    "BPSK 1/2", "QPSK 1/2", "QPSK 3/4", "16-QAM 1/2", "16-QAM 3/4",
    "64-QAM 2/3", "64-QAM 3/4", "64-QAM 5/6", "256-QAM 3/4", "256-QAM 5/6",
    "1024-QAM 3/4", "1024-QAM 5/6",
)
HE_MAX_MCS = len(_N_BPSCS) - 1
#: IEEE 802.11ax minimum receiver sensitivity (dBm) at 20 MHz, MCS 0..11.
_MIN_SENS_20MHZ = (-82, -79, -77, -74, -70, -66, -65, -64, -59, -57, -54, -52)
#: HE symbol duration without guard interval (us).
_T_SYM_BASE_US = 12.8
#: Guard intervals defined for HE data symbols (us).
_HE_GI_US = (0.8, 1.6, 3.2)


@dataclass(frozen=True)
class PhyRate:
    """One PHY-rate estimate."""

    mcs: int
    modulation: str
    rate_mbps: float
    width_mhz: int
    spatial_streams: int
    gi_ns: int  # guard interval actually used for the rate, in ns (800 = 0.8 us)
    min_rssi_dbm: float  # sensitivity the selected MCS needed


def _check(width_mhz: int, spatial_streams: int) -> None:
    if width_mhz not in _N_SD:
        raise ValueError(f"width_mhz {width_mhz!r} not in {tuple(_N_SD)}")
    if (not isinstance(spatial_streams, int) or isinstance(spatial_streams, bool)
            or not 1 <= spatial_streams <= 8):
        raise ValueError(f"spatial_streams must be an integer 1..8, got {spatial_streams!r}")


def _he_gi_us(guard_interval_us: int) -> float:
    """AP guard interval (400/800/1600 ns) -> HE guard interval in us."""
    gi = guard_interval_us / 1000.0
    return gi if gi in _HE_GI_US else 0.8  # 0.4 us is not an HE GI


def he_min_sensitivity_dbm(mcs: int, width_mhz: int) -> float:
    """Minimum RSSI (dBm) for ``mcs`` at ``width_mhz`` (+3 dB per doubling)."""
    if width_mhz not in _N_SD:
        raise ValueError(f"width_mhz {width_mhz!r} not in {tuple(_N_SD)}")
    doublings = int(round(math.log2(width_mhz / 20)))
    return float(_MIN_SENS_20MHZ[mcs] + 3 * doublings)


def he_rate_mbps(mcs: int, width_mhz: int, spatial_streams: int,
                 guard_interval_us: int = 800) -> float:
    """HE PHY data rate (Mb/s) for an explicit MCS (formula in module doc)."""
    _check(width_mhz, spatial_streams)
    if not 0 <= mcs <= HE_MAX_MCS:
        raise ValueError(f"mcs must be 0..{HE_MAX_MCS}, got {mcs!r}")
    t_sym = _T_SYM_BASE_US + _he_gi_us(guard_interval_us)
    return _N_SD[width_mhz] * _N_BPSCS[mcs] * _CODING[mcs] * spatial_streams / t_sym


def he_phy_rate(rssi_dbm: float, width_mhz: int, spatial_streams: int,
                guard_interval_us: int = 800) -> Optional[PhyRate]:
    """Best HE rate a client could get at ``rssi_dbm``; ``None`` = below MCS 0."""
    _check(width_mhz, spatial_streams)
    rssi = float(rssi_dbm)
    if not math.isfinite(rssi):
        return None
    for mcs in range(HE_MAX_MCS, -1, -1):
        need = he_min_sensitivity_dbm(mcs, width_mhz)
        if rssi >= need:
            return PhyRate(
                mcs=mcs,
                modulation=HE_MODULATION[mcs],
                rate_mbps=he_rate_mbps(mcs, width_mhz, spatial_streams, guard_interval_us),
                width_mhz=width_mhz,
                spatial_streams=spatial_streams,
                gi_ns=int(round(_he_gi_us(guard_interval_us) * 1000)),
                min_rssi_dbm=need,
            )
    return None
