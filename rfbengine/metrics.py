# SPDX-License-Identifier: MIT
"""RFBench M1 wave 2 — RF metrics & derived PHY estimate (headless, Qt-free).

All units follow the pinned conventions: feet for planar geometry, dBm for
power, MHz for frequency/width (spec §5). Nothing here triggers an RF
recompute — callers own the propagation tensor (spec §9); :func:`estimate_phy_mbps`
is a pure closed-form estimate (Shannon-based) so the optimizer loop can screen
proposals before paying for a tensor recompute.

MetricsPacket semantics (pinned in PROJECT_PLAN decision log):
* ``coverage_pct``      — % of grid cells whose max-over-enabled-radios signal
                          >= cutoff_dbm.
* ``cci_score``          — mean pairwise channel ``overlap_fraction`` over all
                          unordered enabled-AP pairs, 0..1 (1 = every pair fully
                          co-channel). 0.0 when fewer than 2 enabled APs.
* ``roaming_overlap_pct``— % of grid cells covered (>= cutoff_dbm) by >= 2
                          enabled radios. 0.0 when fewer than 2 enabled APs.
* ``ap_count``           — number of ENABLED APs (== tensor.shape[2]).
* ``per_ap``             — one :class:`PerApSummary` per enabled AP, in
                          ``floor.aps`` order (disabled APs excluded).

``PerApSummary.cell_edge_radius_ft`` (see :func:`_cell_edge_radius_ft`):
the radius along the 0-deg azimuth (+x ray from the AP) at which the predicted
signal — tx_power_dbm + azimuth pattern gain at 0 deg azimuth - FSPL(slant
range, see ``propagation``) - wall crossing losses, the same model as ``propagation.compute_signal`` — first drops
to <= cutoff_dbm, searched within the floor extent ``0 < r <= width_px *
feet_per_pixel - x_ft``. ``None`` means the signal never drops to the cutoff
within that extent (e.g. very high tx power or very low cutoff): the predicted
cell edge lies outside the floor plan in that direction.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from rfbengine.floor import (
    VALID_BANDS,
    VALID_GUARD_INTERVALS_US,
    VALID_WIDTHS_MHZ,
    APRecord,
    FloorDesign,
)
from rfbengine.channels import ChannelCatalog, default_channels_path
from rfbengine.geometry import FSPL_DISTANCE_EPS_FT, FT_PER_M
from rfbengine.propagation import (
    AntennaPattern,
    _CLIENT_HEIGHT_FT,
    floor_loss_segments,
    rf_mounting_height_ft,
    load_antenna_patterns,
    load_material_losses,
)

__all__ = [
    "PerApSummary",
    "MetricsPacket",
    "metrics_packet",
    "estimate_phy_mbps",
    "ETA_PLANNING",
    "GI_REFERENCE_US",
]

# --- estimate_phy_mbps planning constants (documented heuristics, not measurements)
#: Conservative planning efficiency factor applied to the Shannon bound: covers
#: protocol/MAC framing, retransmissions and implementation loss. A round
#: planning choice (Shannon is an upper bound; real 802.11 links realize a
#: fraction of it). Deliberately a module constant so tests and callers can see it.
ETA_PLANNING: float = 0.5
#: Guard-interval reference: GI factor = 1.0 - 0.1 * log2(gi / GI_REFERENCE_US),
#: i.e. every doubling of the guard interval costs 10 percentage points of
#: throughput (400 us -> 1.0, 800 us -> 0.9, 1600 us -> 0.8). Longer GI = more
#: overhead = less effective rate; a planning model, not a measured one.
GI_REFERENCE_US: float = 400.0


@dataclass(frozen=True)
class PerApSummary:
    """Per-AP rollup (coverage edge, channel, power) for metrics and export."""

    ap_id: str
    position_ft: tuple[float, float]
    channel: int
    tx_power_dbm: float
    cell_edge_radius_ft: Optional[float]


@dataclass(frozen=True)
class MetricsPacket:
    """Immutable metrics snapshot; the scoring gate consumes exactly this."""

    coverage_pct: float
    cci_score: float
    roaming_overlap_pct: float
    ap_count: int
    per_ap: list[PerApSummary]


# --------------------------------------------------------------------- helpers


def _pattern_gain_at_azimuth(
    pattern: Optional[AntennaPattern], azimuth_deg: float, boresight_deg: float
) -> float:
    """Scalar azimuth pattern gain (same convention as propagation._ap_block).

    Isotropic (``beamwidth_deg is None``) -> constant ``gain_dbi``. Otherwise
    the main lobe (gain ``gain_dbi``) spans ``beamwidth_deg`` centered on the
    bore-sight (inclusive at the lobe edge, matching the array convention in
    ``propagation._ap_pattern_gain``); everything outside gets
    ``gain_dbi + sidelobe_db``. ``pattern is None`` (AP with empty antenna_id)
    -> 0.0 dBi, consistent with ``propagation.compute_signal``.
    """
    if pattern is None or pattern.is_isotropic:
        return pattern.gain_dbi if pattern is not None else 0.0
    diff = (azimuth_deg - boresight_deg + 180.0) % 360.0 - 180.0
    if abs(diff) <= pattern.beamwidth_deg / 2.0:
        return pattern.gain_dbi
    return pattern.gain_dbi + pattern.sidelobe_db


def _cell_edge_radius_ft(
    ap: APRecord,
    band: str,
    pattern: Optional[AntennaPattern],
    freq_mhz: float,
    floor: FloorDesign,
    cutoff_dbm: float,
) -> Optional[float]:
    """Radius along the +x ray where predicted signal first <= cutoff_dbm.

    Model (identical physics to ``propagation.compute_signal``): signal(r) =
    tx_power_dbm + gain(0-deg azimuth) - FSPL(sqrt(r^2 + v^2)) - L(r), where
    v = RF mounting height - client height and L(r) is the sum
    of per-crossing ``loss_db[band]`` for wall/obstacle segments the ray
    segment AP -> (x_ft + r, y_ft) properly crosses. FSPL is strictly
    increasing in r and L is a non-decreasing step function, so signal(r) is
    non-increasing and the crossing radius is unique. Solved in closed form per
    constant-loss interval between crossing thresholds (no iteration -> fully
    deterministic).

    A wall segment properly crosses the ray's horizontal line iff its endpoints
    lie strictly on opposite sides of y = y_ft; when it does, the crossing
    distance is r_w = t1/dys (t1 = orient(P1,P2,AP)); the ray has crossed it
    for r > r_w. Thresholds with r_w <= 0 (crossing behind/at the AP) or
    degenerate segments (dys == 0, collinear with the ray) contribute nothing —
    the same strict convention as ``propagation._ap_block``.

    Searched within 0 < r <= R_max where R_max = extent_x_ft - x_ft (floor
    right edge along +x). Returns ``None`` when the signal never reaches the
    cutoff within the floor extent, or when R_max <= 0 (AP at/past the edge).
    """
    cal = floor.calibration
    extent_x_ft = cal.width_px * cal.feet_per_pixel
    r_max = extent_x_ft - float(ap.x_ft)
    if not (r_max > 0.0):
        return None

    # Gain at the 0-deg azimuth (ray direction): azimuth from AP to any point
    # on the +x ray is exactly 0 deg; main lobe centered on rotation_deg.
    gain0 = _pattern_gain_at_azimuth(pattern, 0.0, float(ap.rotation_deg))
    base = float(ap.tx_power_dbm) + gain0 - float(cutoff_dbm)
    # Budget the ray must burn through FSPL (+ wall loss) to reach the cutoff.

    # Crossing thresholds r_w > 0 for every lossy segment the ray can cross.
    # Duplicate thresholds (e.g. an X-shaped wall pair crossing the ray at the
    # same point) are merged by summing losses before the interval scan.
    ax, ay = float(ap.x_ft), float(ap.y_ft)
    material_losses = load_material_losses()
    losses_at: dict[float, float] = {}
    for x1s, y1s, x2s, y2s, mid in floor_loss_segments(floor):
        dys = y2s - y1s
        if dys == 0.0:
            continue  # collinear with the ray's line: strict test never fires
        # Strict side test: endpoints must straddle the horizontal line y = ay.
        if (y1s - ay) * (y2s - ay) >= 0.0:
            continue
        dxs = x2s - x1s
        t1 = dxs * (ay - y1s) - dys * (ax - x1s)
        if t1 == 0.0:
            continue  # AP lies on the wall's infinite line: degenerate, excluded
        if (t1 > 0.0) != (dys > 0.0):
            continue  # crossing lies behind/at the AP (r_w <= 0): ray never crosses
        r_w = t1 / dys  # > 0 guaranteed by the sign test
        loss = float(material_losses[mid][band])
        losses_at[r_w] = losses_at.get(r_w, 0.0) + loss

    thresholds = sorted(losses_at)

    # Scan constant-loss intervals (lo, hi] in increasing r; on each, solve
    # FSPL(slant) = base - L in closed form for the slant range, then convert
    # to horizontal r = sqrt(slant^2 - v^2).
    two_f = 20.0 * math.log10(freq_mhz)
    # Slant-range FSPL: vertical AP-to-client separation (zone-aware height).
    vertical_sep = rf_mounting_height_ft(ap, floor) - _CLIENT_HEIGHT_FT
    cum = 0.0
    lo = 0.0
    n = len(thresholds)
    for k in range(n + 1):
        hi = thresholds[k] if k < n else r_max
        hi_eff = min(hi, r_max)
        if lo >= hi_eff:
            break  # thresholds ascending: every later interval is empty too
        # Solve max(slant, eps)*FT_PER_M = 10**((base - cum - 20log10(f) + 27.55)/20)
        # FSPL is evaluated over slant range sqrt(r^2 + v^2), v = mounting height
        # minus client height. Convert the solved slant range back to horizontal r.
        slant_m = 10.0 ** ((base - cum - two_f + 27.55) / 20.0)
        slant_ft = slant_m / FT_PER_M
        if slant_ft <= abs(vertical_sep):
            # The cutoff slant range is within the vertical separation alone:
            # the signal is already <= cutoff at horizontal r = 0 on this
            # interval, so the crossing sits at the interval start.
            r_sol = 0.0
        else:
            r_sol = math.sqrt(slant_ft * slant_ft - vertical_sep * vertical_sep)
        # Degenerate guard: FSPL clamps distance at FSPL_DISTANCE_EPS_FT; if the
        # solution falls below the clamp the signal is flat there — report the clamp.
        r_eff = max(r_sol, FSPL_DISTANCE_EPS_FT)
        if r_eff <= lo:
            # The solved crossing radius lies at or before this interval's start:
            # the signal is already <= cutoff at lo+ (FSPL is increasing, so the
            # step at the wall threshold `lo` is where it first crosses). The
            # first interval has lo = 0 and r_eff >= eps > 0, so this never fires
            # there; the guard is defensive.
            return lo if lo > 0.0 else r_eff
        if lo < r_eff <= hi_eff:
            return r_eff
        if k < n:
            cum += losses_at[thresholds[k]]
            lo = thresholds[k]
    return None


# --------------------------------------------------------------------- public API


def metrics_packet(
    tensor: np.ndarray, floor: FloorDesign, cutoff_dbm: float = -67.0
) -> MetricsPacket:
    """Build the :class:`MetricsPacket` for a propagation tensor (spec §10 step 4).

    ``tensor`` is float32 ``(grid_y, grid_x, num_radios)`` as produced by
    ``propagation.compute_signal``; ``num_radios`` must equal the enabled-radio
    count of *floor* (one radio per enabled band of each enabled AP; stale
    tensors raise ``ValueError`` — an AP add/remove or per-band enable change
    invalidates it, spec §9). Coverage/roaming percentages are over ALL grid
    cells of *tensor*; CCI averages
    ``channels.ChannelCatalog.overlap_fraction`` over unordered enabled-radio
    pairs using band-qualified channel ids (no ambiguity, spec §8).
    """
    if tensor.ndim != 3:
        raise ValueError(f"tensor must be 3-D (grid_y, grid_x, num_radios), got {tensor.shape}")
    # One radio per enabled (AP, band) pair, in floor.aps then VALID_BANDS order.
    radios = [
        (ap, band)
        for ap in floor.aps
        if ap.enabled
        for band in VALID_BANDS
        if ap.bands[band].enabled
    ]
    if tensor.shape[2] != len(radios):
        raise ValueError(
            f"tensor radio dim {tensor.shape[2]} != enabled radio count "
            f"{len(radios)}; stale tensor (spec §9: full recompute required)"
        )

    total_cells = tensor.shape[0] * tensor.shape[1]
    if total_cells == 0 or not radios:
        coverage_pct = 0.0
        roaming_overlap_pct = 0.0
    else:
        max_over_radios = tensor.max(axis=2)  # (grid_y, grid_x)
        coverage_pct = 100.0 * float(np.count_nonzero(max_over_radios >= cutoff_dbm)) / total_cells
        if tensor.shape[2] >= 2:
            per_radio = tensor >= cutoff_dbm  # (grid_y, grid_x, num_radios)
            n_covered = per_radio.sum(axis=2)  # radios covering each cell
            roaming_overlap_pct = 100.0 * float(np.count_nonzero(n_covered >= 2)) / total_cells
        else:
            roaming_overlap_pct = 0.0

    # CCI: mean pairwise overlap_fraction over unordered enabled-radio pairs.
    catalog = ChannelCatalog.load(default_channels_path())
    if len(radios) >= 2:
        fracs = [
            catalog.overlap_fraction(
                (a_band, a.bands[a_band].channel), a.bands[a_band].width_mhz,
                (b_band, b.bands[b_band].channel), b.bands[b_band].width_mhz,
            )
            for (a, a_band), (b, b_band) in itertools.combinations(radios, 2)
        ]
        cci_score = float(sum(fracs) / len(fracs))
    else:
        cci_score = 0.0

    # Per-radio summaries, floor.aps then VALID_BANDS order, enabled radios only.
    patterns = load_antenna_patterns()
    per_ap: list[PerApSummary] = []
    for ap, band in radios:
        bc = ap.bands[band]
        pattern: Optional[AntennaPattern] = None
        if bc.antenna_id:
            pattern = patterns.get(bc.antenna_id)
            if pattern is None:
                raise ValueError(
                    f"unknown antenna_id {bc.antenna_id!r} for AP {ap.id!r} "
                    f"band {band!r}; available: {sorted(patterns)}"
                )
        _b, center = catalog.resolve((band, bc.channel))
        edge = _cell_edge_radius_ft(ap, band, pattern, float(center), floor, float(cutoff_dbm))
        per_ap.append(
            PerApSummary(
                ap_id=ap.id,
                position_ft=(float(ap.x_ft), float(ap.y_ft)),
                channel=int(bc.channel),
                tx_power_dbm=float(ap.tx_power_dbm),
                cell_edge_radius_ft=edge,
            )
        )

    return MetricsPacket(
        coverage_pct=coverage_pct,
        cci_score=cci_score,
        roaming_overlap_pct=roaming_overlap_pct,
        ap_count=len(radios),
        per_ap=per_ap,
    )


def estimate_phy_mbps(
    band: str,
    width_mhz: int,
    spatial_streams: int,
    guard_interval_us: int,
    snr_db: float,
) -> float:
    """Derived PHY rate estimate (Mb/s); NEVER triggers an RF recompute (spec §9).

    Formula (documented; monotonic in snr_db, width_mhz and spatial_streams):

        snr_lin   = 10 ** (snr_db / 10)
        shannon   = spatial_streams * width_mhz * log2(1 + snr_lin)   [Mb/s]
        gi_factor = 1.0 - 0.1 * log2(guard_interval_us / GI_REFERENCE_US)
        result    = shannon * ETA_PLANNING * gi_factor

    ``width_mhz`` in MHz makes ``shannon`` land directly in Mb/s. ``gi_factor``
    models guard-interval overhead (each doubling of GI costs 10 percentage
    points; 400->1.0, 800->0.9, 1600->0.8). ``ETA_PLANNING`` (0.5) is the
    conservative Shannon-to-realized planning factor. The estimate is band-
    agnostic beyond validating ``band`` against the pinned enum — no per-band
    physics is fabricated here; per-band width limits (e.g. 2.4 GHz restricted
    to [20, 40] MHz in the catalog) remain the catalog/caller's concern.

    Raises ``ValueError`` on inputs outside the pinned enums (band, width,
    guard interval), non-positive stream counts, or non-finite snr_db.
    """
    if band not in VALID_BANDS:
        raise ValueError(f"band {band!r} not in {VALID_BANDS}")
    if width_mhz not in VALID_WIDTHS_MHZ:
        raise ValueError(f"width_mhz {width_mhz!r} not in {VALID_WIDTHS_MHZ}")
    if guard_interval_us not in VALID_GUARD_INTERVALS_US:
        raise ValueError(f"guard_interval_us {guard_interval_us!r} not in {VALID_GUARD_INTERVALS_US}")
    if not isinstance(spatial_streams, int) or isinstance(spatial_streams, bool) or spatial_streams < 1:
        raise ValueError(f"spatial_streams must be an integer >= 1, got {spatial_streams!r}")
    snr_db = float(snr_db)
    if not math.isfinite(snr_db):
        raise ValueError(f"snr_db must be finite, got {snr_db!r}")

    snr_lin = 10.0 ** (snr_db / 10.0)
    shannon = spatial_streams * width_mhz * math.log2(1.0 + snr_lin)
    gi_factor = 1.0 - 0.1 * math.log2(guard_interval_us / GI_REFERENCE_US)
    return shannon * ETA_PLANNING * gi_factor
