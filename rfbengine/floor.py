# SPDX-License-Identifier: MIT
"""RFBench floor data model + validation — headless, Qt-free.

Contract (docs/ARCHITECTURE.md §floor.py; goal spec §4, §5, §6):

- Canonical units: FEET for all planar geometry and heights, dBm for power,
  MHz for widths. Metres appear only at the RF boundary (geometry.fspl_db).
- Origin: floor plan top-left, +x right, +y down; matches tensor
  (grid_y, grid_x) order used by propagation.py.
- Zone-lock rule (spec §6): an AP inside a ceiling zone locks its effective
  mounting height to the zone height. Smallest-area zone wins; ties broken by
  highest ``z_order``. Outside all zones: ``default_ceiling_height_ft``.
  The lock state is COMPUTED, never stored on the AP record.
- ``validate_floor`` / ``validate_project`` return ``list[str]`` of problems
  (empty list = valid). Validation is explicit; dataclasses do not raise.
- ``est_phy_mbps`` is computed elsewhere (metrics.py) and written back by
  callers; this module only carries the field.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from rfbengine.geometry import point_in_polygon, polygon_area

__all__ = [
    "VALID_BANDS",
    "VALID_WIDTHS_MHZ",
    "VALID_GUARD_INTERVALS_US",
    "VALID_PATTERN_PLANES",
    "VALID_CHANNEL_SOURCES",
    "VALID_OBSTACLE_TYPES",
    "TX_POWER_DBM_MIN",
    "TX_POWER_DBM_MAX",
    "BandConfig",
    "Calibration",
    "Wall",
    "Obstacle",
    "CeilingZone",
    "APRecord",
    "ViewState",
    "FloorDesign",
    "ProjectDesign",
    "effective_mounting_height",
    "validate_floor",
    "validate_project",
]

#: Default channel per band when a band is enabled with no explicit channel.
#: Pinned per the channel catalog (data/channels.json).
DEFAULT_CHANNEL: dict[str, int] = {"2.4": 1, "5": 36, "6": 5}

#: Enumerations pinned by goal spec §4 / §8.
VALID_BANDS: tuple[str, ...] = ("2.4", "5", "6")
VALID_WIDTHS_MHZ: tuple[int, ...] = (20, 40, 80, 160)
VALID_GUARD_INTERVALS_US: tuple[int, ...] = (400, 800, 1600)
VALID_PATTERN_PLANES: tuple[str, ...] = ("azimuth", "elevation")
VALID_CHANNEL_SOURCES: tuple[str, ...] = ("manual", "optimizer", "locked")
#: Valid obstacle types. A list (not a tuple) so the wall/obstacle manager
#: panel can register user-defined types at runtime; validation consults this
#: list, so newly added types pass :func:`validate_floor` immediately.
VALID_OBSTACLE_TYPES: list[str] = ["stairs", "elevator", "rack", "other"]

#: Sane transmit-power bounds for an indoor AP (dBm). Wide enough for any
#: regulatory indoor setting; used only to flag typos (e.g. 3000 dBm).
TX_POWER_DBM_MIN: float = -100.0
TX_POWER_DBM_MAX: float = 60.0


def add_obstacle_type(type_id: str) -> None:
    """Register a user-defined obstacle type so it passes validation.

    No-op if ``type_id`` is already present. Intended for use by the
    wall/obstacle manager panel when a user creates a new obstacle type.
    """
    if type_id not in VALID_OBSTACLE_TYPES:
        VALID_OBSTACLE_TYPES.append(type_id)


@dataclass
class Calibration:
    """Per-floor calibration persisted with the bundle (spec §3, §4)."""

    width_px: int
    height_px: int
    feet_per_pixel: float
    image_sha256: str
    origin_anchor_ft: Optional[dict[str, Any]] = None  # {"x": float|None, "y": float|None} | None


@dataclass
class Wall:
    """A wall polyline in feet; ``snap`` follows the spec §6 angle policy."""

    id: str
    points_ft: list[list[float]]
    material_id: str
    snap: str = "0/45/90"


@dataclass
class Obstacle:
    """Rectangular obstacle (stairs/elevator/rack/other), feet units."""

    id: str
    type: str
    x_ft: float
    y_ft: float
    width_ft: float
    height_ft: float
    rotation_deg: float = 0.0
    material_id: Optional[str] = None
    blocks_ap_placement: bool = True


@dataclass
class CeilingZone:
    """Ceiling-height zone polygon; smaller area wins, z_order breaks ties."""

    id: str
    polygon_ft: list[list[float]]
    ceiling_height_ft: float
    #: v1.5: zone-area name (additive, default "" keeps old bundles valid).
    #: Field order deviates from the goal §3 snippet on purpose: a dataclass
    #: forbids a defaulted field before non-defaulted ones, so ``name`` cannot
    #: sit between ``id`` and ``polygon_ft``. All call sites use keywords.
    name: str = ""
    z_order: int = 0


@dataclass
class BandConfig:
    """Per-band radio configuration for one AP (spec §4 multi-band AP model).

    ``enabled`` selects whether this band's radio is active for propagation.
    ``antenna_id`` of "" means isotropic (0 dBi, no pattern). ``channel`` and
    ``width_mhz`` are validated against the channel catalog at UI/propagation
    time; this module only checks they are the right shape/type.
    """

    enabled: bool = True
    antenna_id: str = ""
    channel: Any = None  # str | int per spec §4
    width_mhz: int = 20


def _default_bands() -> dict[str, BandConfig]:
    """Build a full ``{band: BandConfig}`` map keyed by VALID_BANDS.

    Every band starts enabled with its catalog-default channel and 20 MHz width,
    antenna_id "" (isotropic). Callers override per-band as needed.
    """
    return {band: BandConfig(
        enabled=True,
        antenna_id="",
        channel=DEFAULT_CHANNEL[band],
        width_mhz=20,
    ) for band in VALID_BANDS}


@dataclass
class APRecord:
    """One access point (spec §4 AP record fields, exactly).

    ``mounting_height_ft`` is the stored/edited value; the zone-locked
    EFFECTIVE height is computed by :func:`effective_mounting_height` and
    never written back into this record by engine code.

    ``bands`` holds one :class:`BandConfig` per VALID_BANDS ("2.4", "5", "6").
    Propagation creates one radio slice per (AP, band) where both the AP and
    the band are enabled. tx_power_dbm / spatial_streams / guard_interval_us
    are shared across all bands of the AP (per-AP, not per-band).
    """

    id: str
    name: str
    enabled: bool
    x_ft: float
    y_ft: float
    mounting_height_ft: float
    rotation_deg: float
    pattern_plane: str
    tx_power_dbm: float
    spatial_streams: int
    guard_interval_us: int
    bands: dict[str, BandConfig] = field(default_factory=_default_bands)
    est_phy_mbps: float = 0.0  # computed by metrics.py, carried here only
    channel_source: str = "manual"


@dataclass
class ViewState:
    """Pure view state; never affects geometry, tensors, or exports."""

    zoom: float = 1.0
    pan_ft: list[float] = field(default_factory=lambda: [0.0, 0.0])
    layer_visibility: dict[str, bool] = field(default_factory=dict)
    floor_lock: bool = True


@dataclass
class FloorDesign:
    """A single floor: calibration + geometry + APs + view state."""

    floor_id: str
    name: str
    calibration: Calibration
    walls: list[Wall] = field(default_factory=list)
    obstacles: list[Obstacle] = field(default_factory=list)
    ceiling_zones: list[CeilingZone] = field(default_factory=list)
    aps: list[APRecord] = field(default_factory=list)
    view_state: ViewState = field(default_factory=ViewState)
    default_ceiling_height_ft: float = 10.0


@dataclass
class ProjectDesign:
    """Top-level bundle content (project.json + floors). schema_version is
    the STRING "1.3" per spec §1."""

    schema_version: str = "1.3"
    site_name: str = ""
    created_at: str = ""
    floors: list[FloorDesign] = field(default_factory=list)
    #: v1.7 applied RF calibration (additive optional bundle key; see
    #: ``rfbengine.survey.proposal_to_rf_calibration``). ``None`` = uncalibrated
    #: catalog losses. Project-wide: material deltas are physical properties.
    rf_calibration: Optional[dict] = None


def effective_mounting_height(
    ap: APRecord,
    zones: list[CeilingZone],
    default_ft: float,
) -> tuple[float, Optional[str]]:
    """Zone-lock rule (spec §6).

    If the AP's (x_ft, y_ft) lies inside a ceiling-zone polygon, its
    effective mounting height locks to that zone's ``ceiling_height_ft``.
    Overlap resolution: SMALLEST AREA wins; ties broken by HIGHEST
    ``z_order``. Outside all zones: ``default_ft``.

    Returns ``(effective_height_ft, zone_id_or_None)``. The result is
    computed on demand; the zone lock is never stored on the AP record.
    """
    best_zone: Optional[CeilingZone] = None
    best_area = math.inf
    for zone in zones:
        if point_in_polygon(ap.x_ft, ap.y_ft, zone.polygon_ft):
            area = polygon_area(zone.polygon_ft)
            # Smaller area wins; equal areas -> higher z_order wins.
            if area < best_area or (area == best_area and best_zone is not None and zone.z_order > best_zone.z_order):
                best_zone = zone
                best_area = area
    if best_zone is None:
        return (default_ft, None)
    return (best_zone.ceiling_height_ft, best_zone.id)


def _point_in_obstacle(x_ft: float, y_ft: float, ob: Obstacle) -> bool:
    """True iff (x_ft, y_ft) is inside obstacle ``ob``.

    Obstacles are rectangles defined by (x_ft, y_ft) as the CENTER of the
    rectangle in plan coordinates, with ``width_ft`` x ``height_ft`` and
    ``rotation_deg`` rotation about that center. Rotation is handled by
    inverse-rotating the query point into the obstacle's local frame.
    """
    if ob.width_ft <= 0 or ob.height_ft <= 0:
        return False
    dx = x_ft - ob.x_ft
    dy = y_ft - ob.y_ft
    if ob.rotation_deg:
        rad = math.radians(ob.rotation_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        # Inverse rotation into obstacle-local frame.
        lx = cos_a * dx + sin_a * dy
        ly = -sin_a * dx + cos_a * dy
    else:
        lx, ly = dx, dy
    return abs(lx) <= ob.width_ft / 2.0 and abs(ly) <= ob.height_ft / 2.0


_MATERIAL_IDS: Optional[frozenset[str]] = None


def _material_ids() -> Optional[frozenset[str]]:
    """Known material ids from ``data/materials.json``; ``None`` = catalog
    unreadable (the wall-material check then degrades to a no-op rather than
    failing every floor).

    Read directly with json + pathlib on purpose: importing the catalog loader
    from :mod:`rfbengine.propagation` would create a circular import (that
    module imports this one). Cached on first call; the data files are static
    at runtime.
    """
    global _MATERIAL_IDS
    if _MATERIAL_IDS is None:
        path = Path(__file__).resolve().parent.parent / "data" / "materials.json"
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            entries = data.get("materials") if isinstance(data, dict) else None
            ids = {
                e["id"]
                for e in (entries or [])
                if isinstance(e, dict) and isinstance(e.get("id"), str)
            }
            _MATERIAL_IDS = frozenset(ids) if ids else None
        except (OSError, ValueError):
            _MATERIAL_IDS = None
    return _MATERIAL_IDS


def validate_floor(floor: FloorDesign) -> list[str]:
    """Return a list of validation problems; empty list means valid.

    Checks (spec §4/§6 + acceptance criteria):
    - required identity fields present and non-empty
    - ``feet_per_pixel > 0`` and positive pixel dimensions
    - rotations within 0..359 (obstacles and APs)
    - AP band in {"2.4","5","6"}; width_mhz in {20,40,80,160}
    - tx_power_dbm within sane bounds; spatial_streams 1..8;
      guard_interval_us in {400,800,1600}
    - no enabled AP placed inside an obstacle with
      ``blocks_ap_placement=True`` (reported as a validation problem)
    - duplicate ids among walls/obstacles/zones/APs
    """
    problems: list[str] = []

    if not floor.floor_id:
        problems.append("floor_id is empty")
    if not floor.name:
        problems.append("floor name is empty")

    cal = floor.calibration
    if cal.width_px <= 0:
        problems.append(f"calibration.width_px must be > 0 (got {cal.width_px})")
    if cal.height_px <= 0:
        problems.append(f"calibration.height_px must be > 0 (got {cal.height_px})")
    if not (cal.feet_per_pixel > 0):
        problems.append(
            f"calibration.feet_per_pixel must be > 0 (got {cal.feet_per_pixel})"
        )
    if not cal.image_sha256:
        problems.append("calibration.image_sha256 is empty")
    if floor.default_ceiling_height_ft <= 0:
        problems.append(
            f"default_ceiling_height_ft must be > 0 (got {floor.default_ceiling_height_ft})"
        )

    seen_ids: set[str] = set()
    known_materials = _material_ids()
    for wall in floor.walls:
        if not wall.id:
            problems.append("wall with empty id found")
        elif wall.id in seen_ids:
            problems.append(f"duplicate wall id: {wall.id}")
        seen_ids.add(wall.id)
        if len(wall.points_ft) < 2:
            problems.append(f"wall {wall.id!r} needs at least 2 points")
        if (
            known_materials is not None
            and wall.material_id
            and wall.material_id not in known_materials
        ):
            problems.append(
                f"wall {wall.id!r} has unknown material_id {wall.material_id!r} "
                f"(available: {sorted(known_materials)})"
            )

    for ob in floor.obstacles:
        if not ob.id:
            problems.append("obstacle with empty id found")
        elif ob.id in seen_ids:
            problems.append(f"duplicate obstacle id: {ob.id}")
        seen_ids.add(ob.id)
        if ob.type not in VALID_OBSTACLE_TYPES:
            problems.append(
                f"obstacle {ob.id!r} has invalid type {ob.type!r} "
                f"(expected one of {VALID_OBSTACLE_TYPES})"
            )
        if not (0.0 <= ob.rotation_deg <= 359.0):
            problems.append(
                f"obstacle {ob.id!r} rotation_deg {ob.rotation_deg} outside 0..359"
            )
        if ob.width_ft <= 0 or ob.height_ft <= 0:
            problems.append(
                f"obstacle {ob.id!r} must have positive width_ft and height_ft"
            )

    for zone in floor.ceiling_zones:
        if not zone.id:
            problems.append("ceiling zone with empty id found")
        elif zone.id in seen_ids:
            problems.append(f"duplicate ceiling zone id: {zone.id}")
        seen_ids.add(zone.id)
        if not isinstance(zone.name, str):
            problems.append(
                f"ceiling zone {zone.id!r} name must be a string "
                f"(got {type(zone.name).__name__})"
            )
        if len(zone.polygon_ft) < 3:
            problems.append(f"ceiling zone {zone.id!r} needs at least 3 polygon points")
        if zone.ceiling_height_ft <= 0:
            problems.append(
                f"ceiling zone {zone.id!r} ceiling_height_ft must be > 0"
            )

    for ap in floor.aps:
        if not ap.id:
            problems.append("AP with empty id found")
        elif ap.id in seen_ids:
            problems.append(f"duplicate AP id: {ap.id}")
        seen_ids.add(ap.id)
        if not (0.0 <= ap.rotation_deg <= 359.0):
            problems.append(
                f"AP {ap.id!r} rotation_deg {ap.rotation_deg} outside 0..359"
            )
        # Per-band radio configuration (replaces the old single band/channel/width).
        band_keys = set(ap.bands.keys())
        unknown_bands = band_keys - set(VALID_BANDS)
        if unknown_bands:
            problems.append(
                f"AP {ap.id!r} has unknown band(s) {sorted(unknown_bands)!r} "
                f"(expected {VALID_BANDS})"
            )
        missing_bands = set(VALID_BANDS) - band_keys
        if missing_bands:
            problems.append(
                f"AP {ap.id!r} missing band config(s) {sorted(missing_bands)!r} "
                f"(expected all of {VALID_BANDS})"
            )
        for band, bc in ap.bands.items():
            if band not in VALID_BANDS:
                continue  # already reported above
            if not isinstance(bc.enabled, bool):
                problems.append(
                    f"AP {ap.id!r} band {band!r} enabled must be bool, "
                    f"got {type(bc.enabled).__name__}"
                )
            if not isinstance(bc.antenna_id, str):
                problems.append(
                    f"AP {ap.id!r} band {band!r} antenna_id must be a string, "
                    f"got {type(bc.antenna_id).__name__}"
                )
            if bc.width_mhz not in VALID_WIDTHS_MHZ:
                problems.append(
                    f"AP {ap.id!r} band {band!r} width_mhz {bc.width_mhz} not in "
                    f"{VALID_WIDTHS_MHZ}"
                )
        if not (TX_POWER_DBM_MIN <= ap.tx_power_dbm <= TX_POWER_DBM_MAX):
            problems.append(
                f"AP {ap.id!r} tx_power_dbm {ap.tx_power_dbm} outside sane bounds "
                f"[{TX_POWER_DBM_MIN}, {TX_POWER_DBM_MAX}]"
            )
        if not (1 <= ap.spatial_streams <= 8):
            problems.append(
                f"AP {ap.id!r} spatial_streams {ap.spatial_streams} outside 1..8"
            )
        if ap.guard_interval_us not in VALID_GUARD_INTERVALS_US:
            problems.append(
                f"AP {ap.id!r} guard_interval_us {ap.guard_interval_us} not in "
                f"{VALID_GUARD_INTERVALS_US}"
            )
        if ap.pattern_plane not in VALID_PATTERN_PLANES:
            problems.append(
                f"AP {ap.id!r} pattern_plane {ap.pattern_plane!r} not in "
                f"{VALID_PATTERN_PLANES}"
            )
        if ap.channel_source not in VALID_CHANNEL_SOURCES:
            problems.append(
                f"AP {ap.id!r} channel_source {ap.channel_source!r} not in "
                f"{VALID_CHANNEL_SOURCES}"
            )
        for ob in floor.obstacles:
            if ob.blocks_ap_placement and _point_in_obstacle(
                ap.x_ft, ap.y_ft, ob
            ):
                problems.append(
                    f"AP {ap.id!r} at ({ap.x_ft}, {ap.y_ft}) is inside obstacle "
                    f"{ob.id!r} which blocks AP placement"
                )

    return problems


def validate_project(project: ProjectDesign) -> list[str]:
    """Validate a whole project design; empty list means valid.

    Checks the schema_version string ("1.3"), non-empty site name, and runs
    :func:`validate_floor` on every floor, prefixing problems with the floor
    id. Duplicate floor ids are rejected.
    """
    problems: list[str] = []
    if project.schema_version != "1.3":
        problems.append(
            f"schema_version must be the string '1.3' (got {project.schema_version!r})"
        )
    if not project.site_name:
        problems.append("site_name is empty")
    seen_floor_ids: set[str] = set()
    for floor in project.floors:
        if floor.floor_id in seen_floor_ids:
            problems.append(f"duplicate floor_id: {floor.floor_id}")
        seen_floor_ids.add(floor.floor_id)
        for p in validate_floor(floor):
            problems.append(f"[{floor.floor_id or '<no-id>'}] {p}")
    return problems
