# SPDX-License-Identifier: MIT
"""RFBench geometry primitives — headless, Qt-free.

Contract (docs/ARCHITECTURE.md §geometry.py; goal spec §5/§6):

- Canonical units are FEET for all planar geometry and heights. The only
  metre-facing conversion lives at the RF boundary (``fspl_db``), using
  1 ft = 0.3048 m. No ``_m``-suffixed geometry fields exist anywhere.
- Angles are degrees; ``snap_angle_deg`` implements the spec §6 wall-angle
  policy (snap to multiples of 45°: the 0/45/90 family).
- Polygons are simple lists of ``[x, y]`` vertices in feet, origin at the
  floor plan's top-left corner, +x right, +y down.
- All functions are pure: no Qt, no display, no global state.
"""

from __future__ import annotations

import math
from typing import Sequence

__all__ = [
    "FT_PER_M",
    "FSPL_DISTANCE_EPS_FT",
    "VALID_SNAP_MODES",
    "ft_to_m",
    "m_to_ft",
    "dbm_to_w",
    "fspl_db",
    "snap_angle_deg",
    "point_in_polygon",
    "polygon_area",
    "segments_intersect",
    "hit_test_distance",
]

#: Conversion constant pinned by spec §5: 1 ft = 0.3048 m exactly.
FT_PER_M: float = 0.3048

#: Close-in reference distance (audit F8 fix, 2026-12-28): distances shorter
#: than this clamp to 1 metre before FSPL math — the industry close-in (CI)
#: reference convention. Replaces the old 1e-6 ft epsilon, which produced an
#: unphysical FSPL of -83.6 dB (RSSI ~ +105 dBm) at the cell containing an AP.
#: Exactly 1 m in feet (1 / 0.3048 = 3.280839895013123 ft); also keeps log10
#: finite for zero/negative distances, per the documented clamp contract.
FSPL_DISTANCE_EPS_FT: float = 1.0 / FT_PER_M

#: Snap policies accepted by ``snap_angle_deg``.
VALID_SNAP_MODES: tuple[str, ...] = ("0/45/90", "none")


def ft_to_m(ft: float) -> float:
    """Convert feet to metres (1 ft = 0.3048 m, spec §5)."""
    return ft * FT_PER_M


def m_to_ft(m: float) -> float:
    """Convert metres to feet."""
    return m / FT_PER_M


def dbm_to_w(dbm: float) -> float:
    """Export-only conversion: 10 ** ((dbm - 30) / 10). Spec §4/§8."""
    return 10.0 ** ((dbm - 30.0) / 10.0)


def fspl_db(distance_ft: float, freq_mhz: float) -> float:
    """Free-space path loss in dB.

    FSPL_dB = 20*log10(d_m) + 20*log10(f_MHz) - 27.55, with d_m converted
    from feet at this RF boundary only (spec §5). Anchor check: 1 m @
    2400 MHz -> ~40.05 dB. ``distance_ft <= 0`` is clamped to
    ``FSPL_DISTANCE_EPS_FT`` so co-located AP/client pairs stay finite.
    """
    if freq_mhz <= 0:
        raise ValueError(f"freq_mhz must be positive, got {freq_mhz!r}")
    d_m = ft_to_m(max(distance_ft, FSPL_DISTANCE_EPS_FT))
    return 20.0 * math.log10(d_m) + 20.0 * math.log10(freq_mhz) - 27.55


def snap_angle_deg(angle_deg: float, mode: str = "0/45/90") -> float:
    """Snap a wall/obstacle angle per spec §6 policy.

    Mode ``"0/45/90"``: snap to the nearest multiple of 45 degrees (the
    0/45/90 family), normalized to [0, 360). Ties (e.g. 22.5°) round up.
    Mode ``"none"``: pass through, normalized to [0, 360). Unknown modes
    raise ``ValueError``.
    """
    if mode not in VALID_SNAP_MODES:
        raise ValueError(f"unknown snap mode {mode!r}; expected one of {VALID_SNAP_MODES}")
    normalized = angle_deg % 360.0
    if mode == "none":
        return normalized
    # Nearest multiple of 45°, ties away from zero -> round-half-up.
    return (math.floor(normalized / 45.0 + 0.5) * 45.0) % 360.0


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon test (even-odd rule), coordinates in feet.

    The polygon is implicitly closed (last vertex connects to first). Points
    exactly on an edge have implementation-defined inclusion; callers that
    need boundary semantics should test the boundary explicitly.
    """
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def polygon_area(polygon: Sequence[Sequence[float]]) -> float:
    """Shoelace area of a simple polygon (feet²), returned as absolute value.

    Used by the ceiling-zone lock rule (smallest area wins) and obstacle
    bookkeeping. Degenerate polygons (< 3 vertices) have area 0.
    """
    n = len(polygon)
    if n < 3:
        return 0.0
    total = 0.0
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i][0], polygon[i][1]
        xj, yj = polygon[j][0], polygon[j][1]
        total += xj * yi - xi * yj
        j = i
    return abs(total) / 2.0


def segments_intersect(
    p1: Sequence[float],
    p2: Sequence[float],
    p3: Sequence[float],
    p4: Sequence[float],
) -> bool:
    """True iff segment p1-p2 intersects segment p3-p4 (touching counts).

    Each point is an ``[x, y]`` pair in feet. Collinear overlap and endpoint
    contact are treated as intersections (walls touching at a corner must
    not leave a gap).
    """
    def orient(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a: Sequence[float], b: Sequence[float], c: Sequence[float]) -> bool:
        # c is collinear with a-b; check it lies within the a-b bounding box.
        return (
            min(a[0], b[0]) <= c[0] <= max(a[0], b[0])
            and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])
        )

    o1 = orient(p1, p2, p3)
    o2 = orient(p1, p2, p4)
    o3 = orient(p3, p4, p1)
    o4 = orient(p3, p4, p2)

    if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and (
        (o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)
    ):
        return True

    # Collinear / touching cases.
    if o1 == 0 and on_segment(p1, p2, p3):
        return True
    if o2 == 0 and on_segment(p1, p2, p4):
        return True
    if o3 == 0 and on_segment(p3, p4, p1):
        return True
    if o4 == 0 and on_segment(p3, p4, p2):
        return True
    return False


def hit_test_distance(
    ax: float, ay: float, bx: float, by: float, cx: float, cy: float
) -> float:
    """Distance in feet from query point C=(cx, cy) to segment A-B.

    A-B is the wall segment given by endpoints (ax, ay) and (bx, by);
    (cx, cy) is the click/query point. Returns 0.0 when C lies on the
    segment (including endpoints); otherwise the perpendicular or
    endpoint-clamped distance.
    """
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0.0:
        # Degenerate segment: distance to the single point A.
        return math.hypot(cx - ax, cy - ay)
    # Project C onto the infinite line through A-B, clamp parameter to [0, 1].
    t = ((cx - ax) * dx + (cy - ay) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return math.hypot(cx - proj_x, cy - proj_y)
