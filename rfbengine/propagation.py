# SPDX-License-Identifier: MIT
"""RFBench M1 wave 2 — predictive RF propagation engine (headless, Qt-free).

Signal model (pinned; frozen by the golden-snapshot test in
tests/test_propagation.py — same input -> bitwise-identical output)
--------------------------------------------------------------------
For every ENABLED AP ``k`` and every ENABLED band ``b`` of that AP
(in ``floor.aps`` order, then VALID_BANDS order; disabled APs and disabled
bands produce NO radio slice) and every grid cell ``(i, j)``::

    rssi_dbm = tx_power_dbm + pattern_gain_dbi(angle) - FSPL(d) - wall_loss_db

* ``num_radios`` = count of enabled (AP, band) pairs, i.e. one slice per active
  radio. An AP with all 3 bands enabled contributes 3 slices; an AP with only
  5 GHz enabled contributes 1.
* **FSPL** mirrors ``geometry.fspl_db`` exactly, evaluated vectorized with the
  same float64 association: ``20*log10(d_m) + 20*log10(f_MHz) - 27.55`` with
  ``d_m = max(d_ft, FSPL_DISTANCE_EPS_FT) * FT_PER_M`` (1 ft = 0.3048 m, the
  only metre-facing conversion, spec §5). ``d_ft`` is the SLANT range
  ``sqrt(r^2 + v^2)``: ``r`` = plan-view AP->cell distance, ``v`` = AP RF
  mounting height (:func:`rf_mounting_height_ft` — zone-locked inside a
  ceiling zone, else the stored ``mounting_height_ft``) minus the fixed
  ``_CLIENT_HEIGHT_FT`` (5 ft). Wall crossings and the azimuth pattern stay
  2-D (plan view); only the path length gains the vertical term. ``f_MHz`` is the band-qualified
  channel center frequency resolved through the channel-catalog authority
  (``ChannelCatalog.resolve((band, channel))``); unknown/ambiguous ids raise
  ``ValueError`` there (spec §8 — catalog is the channel authority).
* **Antenna pattern** (azimuth, 2-D scope): per-band ``antenna_id`` from the
  AP's :class:`~rfbengine.floor.BandConfig`. ``beamwidth_deg is None`` ->
  isotropic, constant ``gain_dbi``. Otherwise a sector pattern rotated by the
  AP ``rotation_deg``: cells whose azimuth from the AP lies within
  ``±beamwidth_deg/2`` of the bore-sight get the main-lobe gain ``gain_dbi``;
  all others get the sidelobe gain ``gain_dbi + sidelobe_db``. Azimuth angle
  convention: ``atan2(dy, dx)`` in degrees from the AP, +x axis = 0 deg, +y
  (screen-down) positive. ``pattern_plane == "elevation"`` is recorded
  metadata only — elevation patterns are NOT in v1.4 math (spec §2/§4, 2-D
  indoor scope); the azimuth pattern is applied regardless of ``pattern_plane``.
* **Wall/obstacle loss**: per-crossing dB from ``data/materials.json``
  ``loss_db`` keyed by band ("2.4"/"5"/"6") — see algorithm below. Each radio
  slice uses its own band's loss table entry.

Wall/obstacle loss algorithm (CHOSEN; deterministic)
----------------------------------------------------
Vectorized **ray-crossing count**: for each enabled AP and each grid cell, the
straight segment AP -> cell-center is tested against every wall polyline
segment and every obstacle rectangle edge. Each proper crossing adds the
crossed material's ``loss_db[band]`` for that AP's band. Obstacles are rotated
rectangles (center = ``x_ft, y_ft``, rotation about the center, same convention
as ``floor._point_in_obstacle``); they contribute 4 edge segments each when a
``material_id`` is set, and contribute NOTHING when ``material_id`` is None
(treated as open/transparent — no loss fabricated).

Proper-crossing convention: a crossing is counted iff the orientation products
of BOTH endpoint tests are strictly negative::

    orient(A, C, P1) * orient(A, C, P2) < 0   AND
    orient(P1, P2, A) * orient(P1, P2, C) < 0

where A = AP, C = cell center, P1/P2 = segment endpoints. Rays that exactly
graze a wall endpoint or run collinear along a wall contribute ZERO loss. This
is deliberately stricter than ``geometry.segments_intersect`` (which counts
touching as intersection); it is a clean open-interval convention and is
frozen by the golden snapshot test.

Grid derivation (pinned, spec §1/§12)
-------------------------------------
Floor extent in feet comes from the calibration pixel dims:
``extent_x_ft = width_px * feet_per_pixel``, ``extent_y_ft =
height_px * feet_per_pixel``. ``grid_x = ceil(extent_x_ft / cell)``,
``grid_y = ceil(extent_y_ft / cell)`` with ``cell = grid_ft_per_cell``.
Cell ``(i, j)`` center sits at ``((j + 0.5) * cell, (i + 0.5) * cell)`` feet
(origin top-left, +x right, +y down; tensor order ``(grid_y, grid_x,
num_radios)`` matches canvas row/column order).

Complexity / determinism
------------------------
O(num_radios * num_segments * cells), vectorized per (AP, segment) pair with
NumPy broadcasting; every intermediate is float64 with a fixed association
order, so identical inputs produce bitwise-identical outputs. The dirty-slice
path (:func:`compute_signal_dirty`) recomputes a rectangular grid-index region
for ALL radio slices and returns a NEW array (input untouched); values inside
the region are bitwise-identical to the corresponding cells of a full
recompute because the per-cell math is region-independent.

Co-channel interference view (v1.5)
-----------------------------------
:func:`compute_cci` is a separate, additive view (the frozen
:func:`compute_signal` path is untouched): per cell, every unordered pair of
enabled APs whose predicted RSSI is >= ``min_rssi_dbm`` contributes the
spectral overlap fraction of their (band, channel, width) from the channel
catalog. Same channel + width -> 1.0; partial overlap -> fractional; disjoint
-> 0. Accumulation order is fixed (pair order i<j over ``floor.aps``), so
output is deterministic and golden-frozen like the signal path.
"""

from __future__ import annotations

import json
import math
import operator
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from rfbengine.geometry import FSPL_DISTANCE_EPS_FT, FT_PER_M
from rfbengine.floor import (
    APRecord,
    FloorDesign,
    Obstacle,
    VALID_BANDS,
    Wall,
    effective_mounting_height,
)
from rfbengine.channels import ChannelCatalog, default_channels_path

__all__ = [
    "compute_signal",
    "compute_signal_dirty",
    "compute_cci",
    "ap_signal_block",
    "rf_mounting_height_ft",
    "CCI_DEFAULT_MIN_RSSI_DBM",
    "grid_dims",
    "floor_loss_segments",
    "default_materials_path",
    "default_antennas_path",
    "load_material_losses",
    "load_antenna_patterns",
    "AntennaPattern",
]

# A lossy segment as a plain tuple: (x1_ft, y1_ft, x2_ft, y2_ft, material_id).
Segment = tuple[float, float, float, float, str]

#: Default client/device height above the floor (ft). Used by the slant-range
#: FSPL model: vertical separation = AP RF mounting height - CLIENT_HEIGHT_FT.
_CLIENT_HEIGHT_FT: float = 5.0


def rf_mounting_height_ft(ap: APRecord, floor: Optional[FloorDesign]) -> float:
    """Mounting height (ft) the RF model uses for ``ap``.

    Inside a ceiling zone the height is zone-locked to that zone's
    ``ceiling_height_ft`` (same rule as :func:`floor.effective_mounting_height`);
    outside every zone it is the AP's stored ``mounting_height_ft`` (what the AP
    table shows and lets the user edit). ``floor=None`` -> stored value.
    """
    if floor is not None and floor.ceiling_zones:
        height, zone_id = effective_mounting_height(
            ap, floor.ceiling_zones, floor.default_ceiling_height_ft)
        if zone_id is not None:
            return float(height)
    return float(ap.mounting_height_ft)


# --------------------------------------------------------------------------- data


def default_materials_path() -> Path:
    """Absolute path of the built-in material loss table ``data/materials.json``."""
    return Path(__file__).resolve().parent.parent / "data" / "materials.json"


def default_antennas_path() -> Path:
    """Absolute path of the built-in antenna catalog ``data/antennas.json``."""
    return Path(__file__).resolve().parent.parent / "data" / "antennas.json"


def load_material_losses(
    path: Optional[Path] = None,
) -> dict[str, dict[str, float]]:
    """Load ``materials.json`` -> ``{material_id: {band: loss_db}}``.

    ``loss_db`` values are per single crossing, keyed by the spec §4 band enum.
    Raises ``ValueError`` on malformed JSON or a material entry missing a band.
    """
    p = Path(path) if path is not None else default_materials_path()
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError as exc:
        raise ValueError(f"cannot read materials table {p}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"materials table {p} is not valid JSON: {exc}") from exc
    entries = data.get("materials") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"materials table {p}: 'materials' list missing or empty")
    out: dict[str, dict[str, float]] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"materials table {p}: entry must be an object")
        mid = entry.get("id")
        if not isinstance(mid, str) or not mid:
            raise ValueError(f"materials table {p}: entry missing string 'id'")
        losses = entry.get("loss_db")
        if not isinstance(losses, dict):
            raise ValueError(f"material {mid!r}: 'loss_db' must be an object")
        out[mid] = {str(band): float(v) for band, v in losses.items()}
    return out


class AntennaPattern:
    """One azimuth pattern from ``data/antennas.json``.

    ``beamwidth_deg is None`` -> isotropic in azimuth (constant ``gain_dbi``).
    Otherwise the main lobe (gain ``gain_dbi``) spans ``beamwidth_deg`` around
    the bore-sight; everything outside gets ``gain_dbi + sidelobe_db``.
    Elevation patterns are recorded in the catalog but are NOT part of v1.4
    2-D math (spec §2/§4).
    """

    __slots__ = ("gain_dbi", "beamwidth_deg", "sidelobe_db")

    def __init__(
        self,
        gain_dbi: float,
        beamwidth_deg: Optional[float],
        sidelobe_db: Optional[float],
    ) -> None:
        self.gain_dbi = float(gain_dbi)
        self.beamwidth_deg = beamwidth_deg
        self.sidelobe_db = sidelobe_db

    @property
    def is_isotropic(self) -> bool:
        return self.beamwidth_deg is None


def load_antenna_patterns(path: Optional[Path] = None) -> dict[str, AntennaPattern]:
    """Load ``antennas.json`` -> ``{antenna_id: AntennaPattern}``.

    A catalog entry with ``beamwidth_deg`` set but ``sidelobe_db`` null is
    rejected (``ValueError``) — the sector model needs both to stay honest;
    no sidelobe level is fabricated.
    """
    p = Path(path) if path is not None else default_antennas_path()
    try:
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except OSError as exc:
        raise ValueError(f"cannot read antenna catalog {p}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"antenna catalog {p} is not valid JSON: {exc}") from exc
    entries = data.get("antennas") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"antenna catalog {p}: 'antennas' list missing or empty")
    out: dict[str, AntennaPattern] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"antenna catalog {p}: entry must be an object")
        aid = entry.get("id")
        if not isinstance(aid, str) or not aid:
            raise ValueError(f"antenna catalog {p}: entry missing string 'id'")
        gain = entry.get("gain_dbi")
        bw = entry.get("beamwidth_deg")
        sl = entry.get("sidelobe_db")
        if isinstance(gain, bool) or not isinstance(gain, (int, float)):
            raise ValueError(f"antenna {aid!r}: 'gain_dbi' must be a number")
        if bw is not None:
            if isinstance(bw, bool) or not isinstance(bw, (int, float)) or bw <= 0:
                raise ValueError(f"antenna {aid!r}: 'beamwidth_deg' must be null or > 0")
            if sl is None or isinstance(sl, bool) or not isinstance(sl, (int, float)):
                raise ValueError(
                    f"antenna {aid!r}: directional entry needs a numeric 'sidelobe_db'"
                )
            out[aid] = AntennaPattern(float(gain), float(bw), float(sl))
        else:
            out[aid] = AntennaPattern(float(gain), None, None)
    return out


# --------------------------------------------------------------------------- grid


def grid_dims(floor: FloorDesign, grid_ft_per_cell: float = 1.0) -> tuple[int, int]:
    """Return ``(grid_y, grid_x)`` derived from the floor-plan pixel extent.

    Extent in feet = pixel dims * ``feet_per_pixel``; grid dims = ceil(extent
    / cell). Cell ``(i, j)`` center is ``((j+0.5)*cell, (i+0.5)*cell)`` feet.
    Raises ``ValueError`` for a non-positive cell size.
    """
    if not (grid_ft_per_cell > 0):
        raise ValueError(f"grid_ft_per_cell must be > 0, got {grid_ft_per_cell!r}")
    cal = floor.calibration
    extent_x_ft = cal.width_px * cal.feet_per_pixel
    extent_y_ft = cal.height_px * cal.feet_per_pixel
    grid_x = math.ceil(extent_x_ft / grid_ft_per_cell)
    grid_y = math.ceil(extent_y_ft / grid_ft_per_cell)
    return (grid_y, grid_x)


# --------------------------------------------------------------------- segments


def _obstacle_edge_tuples(ob: Obstacle) -> list[tuple[float, float, float, float]]:
    """4 edges of a rotated rectangle; (x_ft, y_ft) is the CENTER.

    Rotation convention matches ``floor._point_in_obstacle``: world offset =
    R(theta) @ local, R(theta) = [[cos, -sin], [sin, cos]] about the center.
    """
    th = math.radians(ob.rotation_deg)
    c, s = math.cos(th), math.sin(th)
    hw, hh = ob.width_ft / 2.0, ob.height_ft / 2.0
    lx = (-hw, hw, hw, -hw)
    ly = (-hh, -hh, hh, hh)
    wx = [ob.x_ft + c * lx[i] - s * ly[i] for i in range(4)]
    wy = [ob.y_ft + s * lx[i] + c * ly[i] for i in range(4)]
    return [(wx[i], wy[i], wx[(i + 1) % 4], wy[(i + 1) % 4]) for i in range(4)]


def floor_loss_segments(floor: FloorDesign) -> list[Segment]:
    """All lossy segments on the floor as ``(x1, y1, x2, y2, material_id)``.

    Walls contribute every consecutive point pair of each polyline. Obstacles
    contribute 4 rotated rectangle edges when ``material_id`` is set (and the
    rectangle is non-degenerate); ``material_id=None`` obstacles contribute
    nothing (open/transparent — documented, nothing fabricated). Material ids
    are NOT validated here (callers resolve losses via :func:`load_material_losses`).
    """
    segs: list[Segment] = []
    for wall in floor.walls:
        pts = wall.points_ft
        if len(pts) < 2:
            continue  # validate_floor flags this; propagation tolerates it
        for a, b in zip(pts, pts[1:]):
            segs.append((float(a[0]), float(a[1]), float(b[0]), float(b[1]),
                         wall.material_id))
    for ob in floor.obstacles:
        if ob.material_id is None:
            continue
        if ob.width_ft <= 0 or ob.height_ft <= 0:
            continue  # degenerate rectangle: no edges (validate_floor flags it)
        for x1, y1, x2, y2 in _obstacle_edge_tuples(ob):
            segs.append((x1, y1, x2, y2, ob.material_id))
    return segs


def _band_loss(material_losses: dict[str, dict[str, float]], mid: str, band: str) -> float:
    losses = material_losses.get(mid)
    if losses is None:
        raise ValueError(f"unknown material_id {mid!r}")
    if band not in losses:
        raise ValueError(f"material {mid!r} has no loss_db entry for band {band!r}")
    return float(losses[band])


def _resolve_band_freq(ap: APRecord, band: str, catalog: ChannelCatalog) -> float:
    """Center frequency (MHz) of the AP's band-qualified channel (spec §8).

    Resolves ``(band, bc.channel)`` for the given band's BandConfig.
    """
    bc = ap.bands[band]
    _b, center = catalog.resolve((band, bc.channel))
    return float(center)


def _ap_pattern_gain(
    pattern: Optional[AntennaPattern], angle_deg: np.ndarray, boresight_deg: float
) -> object:
    """Azimuth pattern gain (scalar or array) for angles ``angle_deg``.

    ``angle_deg`` is the azimuth FROM the AP to the cell; the main lobe is
    centered on ``boresight_deg`` (= the AP ``rotation_deg``). Isotropic ->
    constant ``gain_dbi``.
    """
    if pattern is None or pattern.is_isotropic:
        return pattern.gain_dbi if pattern is not None else 0.0
    diff = np.mod(angle_deg - boresight_deg + 180.0, 360.0) - 180.0
    half_bw = pattern.beamwidth_deg / 2.0
    in_main = np.abs(diff) <= half_bw
    return np.where(in_main, pattern.gain_dbi, pattern.gain_dbi + pattern.sidelobe_db)


def _ap_block(
    ap: APRecord,
    freq_mhz: float,
    pattern: Optional[AntennaPattern],
    segs: Sequence[tuple[Segment, float]],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    cell: float,
    mount_ft: Optional[float] = None,
) -> np.ndarray:
    """float64 (y1-y0, x1-x0) predicted RSSI for one AP over a cell block.

    ``mount_ft`` is the AP's RF mounting height (see
    :func:`rf_mounting_height_ft`); ``None`` -> the stored ``mounting_height_ft``.

    Cell centers: x = (j+0.5)*cell for j in [x0, x1), y = (i+0.5)*cell for
    i in [y0, y1). Fixed float64 association order throughout -> deterministic.
    """
    ax, ay = float(ap.x_ft), float(ap.y_ft)
    # Cell-center coordinate offsets (row vector x, column vector y) for broadcast.
    dX = (np.arange(x0, x1, dtype=np.float64) + 0.5) * cell - ax  # (bx,)
    dY = ((np.arange(y0, y1, dtype=np.float64) + 0.5) * cell - ay)[:, None]  # (by, 1)

    # FSPL over slant range including vertical separation (AP mounting height vs
    # client height): d = sqrt(r_horizontal^2 + v^2), v = mounting_height -
    # client height. Mirrors geometry.fspl_db association.
    if mount_ft is None:
        mount_ft = float(ap.mounting_height_ft)
    vertical_sep = float(mount_ft) - _CLIENT_HEIGHT_FT
    slant_ft = np.sqrt(dX**2 + dY**2 + vertical_sep**2)
    d_m = np.maximum(slant_ft, FSPL_DISTANCE_EPS_FT) * FT_PER_M
    fspl = 20.0 * np.log10(d_m) + 20.0 * math.log10(freq_mhz) - 27.55

    # Antenna azimuth pattern gain (scalar for isotropic; array for sector).
    if pattern is None or pattern.is_isotropic:
        gain: object = pattern.gain_dbi if pattern is not None else 0.0
    else:
        angle_deg = np.degrees(np.arctan2(dY, dX))  # (by, bx)
        gain = _ap_pattern_gain(pattern, angle_deg, float(ap.rotation_deg))

    # Wall/obstacle per-crossing loss accumulation (strict proper-crossing test).
    loss = np.zeros((y1 - y0, x1 - x0), dtype=np.float64)
    for seg, loss_db in segs:
        if loss_db == 0.0:
            continue
        x1s, y1s, x2s, y2s = seg
        dxs = x2s - x1s
        dys = y2s - y1s
        # orient(P1, P2, A) — scalar; zero => no proper crossing possible.
        t1 = dxs * (ay - y1s) - dys * (ax - x1s)
        if t1 == 0.0:
            continue
        # orient(A, C, P) for both endpoints: affine in (dX, dY).
        a1 = y1s - ay
        b1 = x1s - ax
        a2 = y2s - ay
        b2 = x2s - ax
        s1 = dX * a1 - dY * b1  # (by, bx) via broadcast
        s2 = dX * a2 - dY * b2
        mask = (s1 * s2) < 0.0
        # orient(P1, P2, C) = -dys*dX + dxs*dY + t1  (affine in the cell axes)
        t2 = (dX * (-dys) + t1) + dxs * dY
        if t1 > 0.0:
            mask &= t2 < 0.0
        else:
            mask &= t2 > 0.0
        loss += mask * loss_db

    return (ap.tx_power_dbm + gain) - fspl - loss


# --------------------------------------------------------------------- public API


def compute_signal(
    floor: FloorDesign, grid_ft_per_cell: float = 1.0,
    material_losses: Optional[dict[str, dict[str, float]]] = None,
) -> np.ndarray:
    """Predicted RSSI tensor, float32 ``(grid_y, grid_x, num_radios)``.

    ``num_radios`` = count of enabled (AP, band) pairs in ``floor.aps`` order,
    then VALID_BANDS order (disabled APs and disabled bands produce no slice).
    Grid derivation, signal model and wall-loss algorithm: see the module
    docstring. Raises ``ValueError`` on unknown material ids, unknown antenna
    ids, or channels the catalog rejects.

    ``material_losses`` (v1.7) overrides the ``data/materials.json`` table
    (same ``{material_id: {band: loss_db}}`` shape) — used for RF-calibrated
    losses (``rfbengine.survey.calibrated_material_losses``). ``None`` = the
    catalog, so default output (and the golden digest) is unchanged.
    """
    if not (grid_ft_per_cell > 0):
        raise ValueError(f"grid_ft_per_cell must be > 0, got {grid_ft_per_cell!r}")
    grid_y, grid_x = grid_dims(floor, grid_ft_per_cell)
    enabled = [ap for ap in floor.aps if ap.enabled]
    # Build the radio list: one (ap, band) per enabled band of each enabled AP.
    radios: list[tuple[APRecord, str]] = []
    for ap in enabled:
        for band in VALID_BANDS:
            if ap.bands[band].enabled:
                radios.append((ap, band))
    out = np.empty((grid_y, grid_x, len(radios)), dtype=np.float32)
    if not radios:
        return out

    if material_losses is None:
        material_losses = load_material_losses()
    antennas = load_antenna_patterns()
    catalog = ChannelCatalog.load(default_channels_path())
    segs_with_ids = floor_loss_segments(floor)
    for mid in {seg[4] for seg in segs_with_ids}:
        if mid not in material_losses:
            raise ValueError(
                f"unknown material_id {mid!r}; available: {sorted(material_losses)}"
            )

    for k, (ap, band) in enumerate(radios):
        bc = ap.bands[band]
        pattern = None
        if bc.antenna_id:
            pattern = antennas.get(bc.antenna_id)
            if pattern is None:
                raise ValueError(
                    f"unknown antenna_id {bc.antenna_id!r} for AP {ap.id!r} "
                    f"band {band!r}; available: {sorted(antennas)}"
                )
        freq_mhz = _resolve_band_freq(ap, band, catalog)
        segs = [(seg5[:4], _band_loss(material_losses, seg5[4], band))
                for seg5 in segs_with_ids]
        block = _ap_block(ap, freq_mhz, pattern, segs, 0, 0, grid_x, grid_y,
                          float(grid_ft_per_cell), rf_mounting_height_ft(ap, floor))
        out[:, :, k] = block  # float64 -> float32 cast on assignment
    return out


def compute_signal_dirty(
    tensor: np.ndarray,
    floor: FloorDesign,
    dirty_region: tuple[int, int, int, int],
    grid_ft_per_cell: float = 1.0,
    material_losses: Optional[dict[str, dict[str, float]]] = None,
) -> np.ndarray:
    """Partial recompute of a rectangular grid-index region (spec §9).

    ``dirty_region`` is ``(y0, y1, x0, x1)`` — half-open grid-index bounds
    ``[y0, y1) x [x0, x1)`` of the ``(grid_y, grid_x)`` cell grid derived from
    *floor* at *grid_ft_per_cell*. All radio slices are recomputed inside the
    region; cells outside are copied through UNTOUCHED. Returns a NEW float32
    array; the input *tensor* is never mutated. Values inside the region are
    bitwise-identical to the corresponding cells of :func:`compute_signal`
    (the per-cell math is region-independent).

    Raises ``ValueError`` on a malformed/out-of-range region, or on a tensor
    whose shape does not match the floor grid (stale-tensor guard: an AP count
    or per-band enable change means ``num_radios`` changed = full recompute,
    spec §9).
    """
    if not (grid_ft_per_cell > 0):
        raise ValueError(f"grid_ft_per_cell must be > 0, got {grid_ft_per_cell!r}")
    if tensor.ndim != 3:
        raise ValueError(f"tensor must be 3-D (grid_y, grid_x, num_radios), "
                         f"got shape {tensor.shape}")
    grid_y, grid_x = grid_dims(floor, grid_ft_per_cell)
    enabled = [ap for ap in floor.aps if ap.enabled]
    # Count enabled (AP, band) radios: one slice per active band of each AP.
    n_enabled = sum(1 for ap in enabled for band in VALID_BANDS if ap.bands[band].enabled)
    if tensor.shape[2] != n_enabled:
        raise ValueError(
            f"tensor radio dim {tensor.shape[2]} != enabled radio count "
            f"{n_enabled}; radio count change requires a full recompute (spec §9)"
        )
    if tensor.shape[0] != grid_y or tensor.shape[1] != grid_x:
        raise ValueError(
            f"tensor spatial shape {(tensor.shape[0], tensor.shape[1])} != "
            f"floor grid {(grid_y, grid_x)} at cell {grid_ft_per_cell!r} ft"
        )
    try:
        y0 = operator.index(dirty_region[0])
        y1 = operator.index(dirty_region[1])
        x0 = operator.index(dirty_region[2])
        x1 = operator.index(dirty_region[3])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(
            f"dirty_region must be a 4-sequence of ints (y0, y1, x0, x1), "
            f"got {dirty_region!r}"
        ) from exc
    if not (0 <= y0 < y1 <= grid_y) or not (0 <= x0 < x1 <= grid_x):
        raise ValueError(
            f"dirty_region {(y0, y1, x0, x1)} out of range for grid "
            f"{(grid_y, grid_x)} (need 0 <= y0 < y1 <= grid_y, "
            f"0 <= x0 < x1 <= grid_x)"
        )

    if material_losses is None:
        material_losses = load_material_losses()
    antennas = load_antenna_patterns()
    catalog = ChannelCatalog.load(default_channels_path())
    segs_with_ids = floor_loss_segments(floor)
    for mid in {seg[4] for seg in segs_with_ids}:
        if mid not in material_losses:
            raise ValueError(
                f"unknown material_id {mid!r}; available: {sorted(material_losses)}"
            )

    out = np.array(tensor, copy=True)
    cell = float(grid_ft_per_cell)
    k = 0
    for ap in floor.aps:
        if not ap.enabled:
            continue
        for band in VALID_BANDS:
            if not ap.bands[band].enabled:
                continue
            bc = ap.bands[band]
            pattern = None
            if bc.antenna_id:
                pattern = antennas.get(bc.antenna_id)
                if pattern is None:
                    raise ValueError(
                        f"unknown antenna_id {bc.antenna_id!r} for AP {ap.id!r} "
                        f"band {band!r}; available: {sorted(antennas)}"
                    )
            freq_mhz = _resolve_band_freq(ap, band, catalog)
            segs = [(seg5[:4], _band_loss(material_losses, seg5[4], band))
                    for seg5 in segs_with_ids]
            block = _ap_block(ap, freq_mhz, pattern, segs, x0, y0, x1, y1, cell,
                              rf_mounting_height_ft(ap, floor))
            out[y0:y1, x0:x1, k] = block
            k += 1
    return out


def ap_signal_block(
    ap: APRecord,
    band: str,
    material_losses: dict[str, dict[str, float]],
    antennas: dict[str, AntennaPattern],
    catalog: ChannelCatalog,
    segs_with_ids: list[Segment],
    cell: float = 1.0,
    grid_y: int | None = None,
    grid_x: int | None = None,
    floor: Optional[FloorDesign] = None,
) -> np.ndarray:
    """Float64 RSSI block for one enabled (AP, band) radio using precomputed
    floor context.

    ``floor`` (optional) enables the ceiling-zone height lock for the
    slant-range FSPL; without it the AP's stored ``mounting_height_ft`` is used.

    Resolves the band-qualified center frequency via the channel catalog, looks
    up the band's antenna pattern, and assembles per-band wall-loss segments,
    then delegates to the pinned vectorized block computation (:func:`_ap_block`).

    The initial full tensor can be built by calling this once per enabled
    (AP, band) radio; the optimizer reuses it for incremental single-radio
    updates so a proposal that moves only one AP costs O(segments * cells)
    instead of O(k * segments * cells). All material/antenna/channel validation
    happens here (same errors as :func:`compute_signal`).
    """
    freq_mhz = _resolve_band_freq(ap, band, catalog)

    pattern: Optional[AntennaPattern] = None
    bc = ap.bands[band]
    if bc.antenna_id:
        pattern = antennas.get(bc.antenna_id)
        if pattern is None:
            raise ValueError(
                f"unknown antenna_id {bc.antenna_id!r} for AP {ap.id!r} "
                f"band {band!r}; available: {sorted(antennas)}"
            )

    segs = [
        (seg5[:4], _band_loss(material_losses, seg5[4], band))
        for seg5 in segs_with_ids
    ]

    if grid_x is None:
        grid_x = 0
    if grid_y is None:
        grid_y = 0

    return _ap_block(ap, freq_mhz, pattern, segs, 0, 0, grid_x, grid_y, cell,
                     rf_mounting_height_ft(ap, floor))


#: Default per-cell RSSI floor (dBm) for :func:`compute_cci` contention.
#: MainWindow passes ``canvas.min_rssi_dbm``; the constant keeps the engine
#: Qt-free and deterministic without config I/O.
CCI_DEFAULT_MIN_RSSI_DBM: float = -67.0


def compute_cci(floor: FloorDesign, grid_ft_per_cell: float = 1.0,
                min_rssi_dbm: float = CCI_DEFAULT_MIN_RSSI_DBM,
                bands: Optional[Sequence[str]] = None,
                rssi: Optional[np.ndarray] = None,
                material_losses: Optional[dict[str, dict[str, float]]] = None,
                ) -> np.ndarray:
    """Per-cell co-channel interference (CCI) score — float32 ``(grid_y, grid_x)``.

    Model (v1.5; deterministic and golden-frozen by test, like the signal path):

    - Per-cell predicted RSSI per ENABLED AP comes from :func:`compute_signal`
      (the same frozen ray-crossing model, same float32 values — CCI never
      invents its own physics).
    - An enabled AP "covers" a cell when its predicted RSSI >= *min_rssi_dbm*.
    - For every unordered pair of enabled APs (i < j, in ``floor.aps`` order),
      the spectral overlap fraction is
      ``ChannelCatalog.overlap_fraction((band_i, ch_i), width_i,
      (band_j, ch_j), width_j)`` — same channel + width -> 1.0, partial ->
      fractional, disjoint -> 0.0.
    - Cell score = sum of ``f_ij`` over pairs where BOTH APs cover that cell.
      Accumulated in float64 in fixed pair order, cast to float32 once.
    - Fewer than two enabled APs -> all zeros. Disabled APs never contribute.
    - ``bands`` (optional): restrict to pairs whose BOTH radios are on one of
      these bands. ``None`` = all bands (the frozen default). Because overlap is
      computed from center frequency +/- width/2, cross-band pairs are 0.0, so
      the all-band score equals the sum of the single-band scores.
    - ``rssi`` (optional): a precomputed :func:`compute_signal` tensor for the
      same floor/grid, so callers computing several band views reuse one
      propagation pass. Its radio dim must match the enabled-radio count.

    Raises the same ``ValueError`` as :func:`compute_signal` for unknown
    materials/antennas/channels (validation is shared, not duplicated).
    """
    grid_y, grid_x = grid_dims(floor, grid_ft_per_cell)
    out = np.zeros((grid_y, grid_x), dtype=np.float32)
    if bands is not None:
        unknown = set(bands) - set(VALID_BANDS)
        if unknown:
            raise ValueError(f"unknown band(s) {sorted(unknown)!r}; expected {VALID_BANDS}")
        wanted = set(bands)
    else:
        wanted = set(VALID_BANDS)
    # Build the radio list: one (ap, band) per enabled band of each enabled AP.
    # Indices into this FULL list address the rssi tensor's radio dimension.
    radios: list[tuple[APRecord, str]] = []
    for ap in floor.aps:
        if not ap.enabled:
            continue
        for band in VALID_BANDS:
            if ap.bands[band].enabled:
                radios.append((ap, band))
    selected = [k for k, (_ap, band) in enumerate(radios) if band in wanted]
    if len(selected) < 2:
        return out
    if rssi is None:
        rssi = compute_signal(floor, grid_ft_per_cell,
                              material_losses=material_losses)  # (gy, gx, n) float32
    elif rssi.shape != (grid_y, grid_x, len(radios)):
        raise ValueError(
            f"rssi tensor shape {rssi.shape} != expected "
            f"{(grid_y, grid_x, len(radios))}; stale tensor"
        )
    catalog = ChannelCatalog.load(default_channels_path())
    acc = np.zeros((grid_y, grid_x), dtype=np.float64)
    n = len(selected)
    for si in range(n):
        i = selected[si]
        a, a_band = radios[i]
        a_bc = a.bands[a_band]
        for sj in range(si + 1, n):
            j = selected[sj]
            b, b_band = radios[j]
            b_bc = b.bands[b_band]
            frac = catalog.overlap_fraction(
                (a_band, a_bc.channel), a_bc.width_mhz,
                (b_band, b_bc.channel), b_bc.width_mhz,
            )
            if frac <= 0.0:
                continue
            both = (rssi[:, :, i] >= min_rssi_dbm) & (rssi[:, :, j] >= min_rssi_dbm)
            acc += frac * both
    return acc.astype(np.float32)
