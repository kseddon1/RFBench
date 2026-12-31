# SPDX-License-Identifier: MIT
"""RFBench M2 — interactive floor-plan canvas (goal spec §6/§7). Qt lives here ONLY.

Scene coordinate system
-----------------------
Scene units are FEET, origin at the floor-plan top-left, +x right, +y down —
the same convention as :mod:`rfbengine.floor` and the propagation tensor order
(``grid_y, grid_x``). The floor-plan image (if any) is drawn as a
QGraphicsPixmapItem at (0, 0) scaled by ``calibration.feet_per_pixel`` so that
``width_px * feet_per_pixel`` scene units == the image width in feet.

Tools (spec §7)
---------------
PAN (drag-pan + cursor-anchored wheel zoom), CALIBRATE (two-click scale),
WALL (angle-snapped polyline), OBSTACLE (drag rectangle), ZONE (click
polygon), AP_PLACE (click place / drag move / 'r' rotate), MEASURE (ruler),
SELECT, ERASE. Undo/redo commands are pushed onto the MainWindow-owned
QUndoStack supplied via ``set_undo_stack``.

floor_lock (spec §7)
--------------------
After a successful two-click calibration the floor image + scale are locked:
``floor.view_state.floor_lock`` becomes True and the CALIBRATE tool refuses to
re-calibrate until :meth:`CanvasView.unlock_floor` is called explicitly.
Pan/zoom are view-transform-only operations and can never shift stored
coordinates (walls/obstacles/zones/APs live in feet in the FloorDesign model,
untouched by the view transform).

Hit-test tolerance
------------------
8 px per spec §7, converted to feet via ``calibration.feet_per_pixel``:
``hit_tolerance_ft = 8 * feet_per_pixel``. Used for wall endpoint snapping,
select and erase proximity.

Dirty routing (spec §9)
-----------------------
Geometry edits (wall/obstacle/zone add/remove, AP add/remove/move/rotate,
calibration) call ``dispatcher.mark_tensor_dirty(region)``. Region is ALWAYS
None from this canvas: the M1 propagation model is ray-crossing based, so a
new wall/obstacle changes signal in every cell whose AP→cell ray crosses it —
a bounding-box region would silently drop cells and corrupt the tensor. None
(full-floor recompute) is the only always-correct choice; the region parameter
is honoured by the dispatcher API for future use. Visibility/view-state changes
never touch the dispatcher.

Readability (spec §6)
---------------------
Zone/obstacle fills use desaturated translucent brushes at ~15% alpha; AP
labels get a pill/halo background; heatmap cells below ``min_rssi_dbm`` render
as low-contrast slate.

v1.5 additions (goal RFBench_Canvas_Tools_GOAL.md)
---------------------------------------------------
* Walls render with a teal pen (``#0F766E``, 2 px); obstacles/zones keep slate.
* AP markers are small filled circles (~6 px) with the name centered ABOVE.
* MEASURE supports press-drag-release (annotation commits on release) in
  addition to the two-click path; committed measurements keep a dotted line +
  distance label above it until the floor is replaced.
* CALIBRATE asks for the known distance in a modal dialog (module-level
  ``_ask_known_distance_ft`` seam; ``known_distance_provider`` still wins).
* SELECT-tool left-click-hold drags an AP (undo restores the true pre-drag
  position); right-click opens a Properties…/Delete context menu whose
  editors push undoable ``EntityPropertyCommand``s.
* ``entities_changed`` is emitted on every entity add/remove and property
  edit; ``selection_changed`` on every selection change.
* The heatmap colormap is green(strong)->orange->red(weak); a display-only
  signal-strength mask (``set_signal_mask``) hides out-of-range cells WITHOUT
  touching the RF dispatcher, and a separate CCI layer renders
  ``rfbengine.propagation.compute_cci`` output.
"""

from __future__ import annotations

import json
import math
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QTransform,
    QUndoCommand,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsItemGroup,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLineEdit,
    QMenu,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QMessageBox,
    QAbstractItemView,
    QWidget,
)

from rfbengine.floor import (
    APRecord,
    BandConfig,
    CeilingZone,
    DEFAULT_CHANNEL,
    FloorDesign,
    Obstacle,
    VALID_BANDS,
    VALID_OBSTACLE_TYPES,
    VALID_PATTERN_PLANES,
    VALID_WIDTHS_MHZ,
    Wall,
)
from rfbengine.channels import ChannelCatalog, default_channels_path
from rfbengine.geometry import hit_test_distance, point_in_polygon, snap_angle_deg
from rfbengine.phy_rates import he_min_sensitivity_dbm, he_phy_rate
from rfbengine.propagation import compute_signal, grid_dims
from rfbui.toolbar_icons import toolbar_icon
from rfbui.ui_style import PANEL_QSS
from rfbui.ui_style import Tile as UiTile
from rfbui.ui_style import button as ui_button
from rfbui.ui_style import card as ui_card
from rfbui.ui_style import hint as ui_hint
from rfbui.ui_style import style_table as ui_style_table
from rfbui.ui_style import title as ui_title

__all__ = [
    "Tool",
    "LAYERS",
    "LAYER_LABELS",
    "BAND_LABELS",
    "band_layer_key",
    "radio_bands_of",
    "residual_color",
    "HIT_TOLERANCE_PX",
    "ZOOM_FACTOR",
    "CanvasView",
]


class Tool(str, Enum):
    """Canvas tools (spec §7). ``str`` enum so tests can pass plain strings."""

    PAN = "pan"
    CALIBRATE = "calibrate"
    WALL = "wall"
    OBSTACLE = "obstacle"
    ZONE = "zone"
    AP_PLACE = "ap_place"
    MEASURE = "measure"
    SELECT = "select"
    ERASE = "erase"
    #: v1.7 walk-survey stamp: a click emits ``survey_stamp_requested`` with
    #: the scene position (feet); the RF Calibration panel supplies the RSSI.
    SURVEY_STAMP = "survey_stamp"


#: Layer keys for the spec §7 layer checkboxes (order = UI order).
#: v1.5: "cci" (co-channel interference view) sits alongside "heatmap"
#: (relabeled "Signal"); tests derive layer sets from LAYERS, so the new
#: key is self-consistent everywhere.
LAYERS: tuple[str, ...] = (
    "floor_image",
    "walls",
    "ceiling_zones",
    "ap_labels",
    "heatmap",
    "cci",
    "validation_pins",
    "measured",
)

#: Human-readable layer labels (spec §7 wording; v1.5 goal §5.2 renames the
#: heatmap checkbox to "Signal" and adds "CCI").
LAYER_LABELS: dict[str, str] = {
    "floor_image": "Base Floor Image",
    "walls": "Walls",
    "ceiling_zones": "Ceiling-Height Zones",
    "ap_labels": "AP Labels/Cones",
    "heatmap": "Signal",
    "cci": "CCI",
    "validation_pins": "Validation Pins",
    "measured": "Measured",
}

#: v1.7 measured-point residual ramp (PuOr diverging, colour-blind safe):
#: measured STRONGER than predicted -> purple, WEAKER -> orange, 0 -> grey.
#: Saturates at +/- _RESIDUAL_SAT_DB.
_RESIDUAL_POS = np.array([94.0, 60.0, 153.0])
_RESIDUAL_NEG = np.array([230.0, 97.0, 1.0])
_RESIDUAL_MID = np.array([236.0, 236.0, 236.0])
_RESIDUAL_SAT_DB = 10.0
#: Measured point marker diameter in screen px (zoom-independent).
_MEASURED_PX = 9.0


def residual_color(residual_db: float) -> tuple[int, int, int]:
    """RGB for a measured-minus-predicted residual (dB) on the PuOr ramp."""
    t = max(-1.0, min(1.0, float(residual_db) / _RESIDUAL_SAT_DB))
    end = _RESIDUAL_POS if t >= 0 else _RESIDUAL_NEG
    rgb = _RESIDUAL_MID + (end - _RESIDUAL_MID) * abs(t)
    return tuple(int(round(c)) for c in rgb)

#: Band filter labels for the Signal-tab band checkboxes (one per VALID_BANDS).
BAND_LABELS: dict[str, str] = {"2.4": "2.4 GHz", "5": "5 GHz", "6": "6 GHz"}


def band_layer_key(band: str) -> str:
    """``view_state.layer_visibility`` key persisting a band filter
    (e.g. ``"band_5"``). Kept out of LAYERS: band filters select which radio
    slices feed the Signal/CCI layers, they are not scene layers themselves."""
    return f"band_{band}"


def radio_bands_of(floor: Optional[FloorDesign]) -> list[str]:
    """Band of each tensor radio slice, in compute_signal order
    (``floor.aps`` then VALID_BANDS; enabled APs and enabled bands only)."""
    if floor is None:
        return []
    return [band for ap in floor.aps if ap.enabled
            for band in VALID_BANDS if ap.bands[band].enabled]


#: Spec §7 hit-test tolerance in canvas px (converted to feet via fpp).
HIT_TOLERANCE_PX: int = 8

#: Wheel zoom step per notch.
ZOOM_FACTOR: float = 1.25

# Readability palette (spec §6): desaturated translucent fills ~12-18% alpha.
_FILL_ALPHA = int(round(0.15 * 255))  # ~15% (zones/obstacles only)
# Heatmap cells use ~50% alpha so the floor plan stays visible underneath
# while each 10 dBm shade remains distinguishable. Cells outside the
# signal-strength mask range are hidden (alpha 0).
_HEATMAP_ALPHA = int(round(0.50 * 255))  # ~50%
_ZONE_FILL = QColor(100, 116, 139, _FILL_ALPHA)  # slate, desaturated
_OBSTACLE_FILL = QColor(148, 163, 184, _FILL_ALPHA)
#: v1.5 goal §1: walls are teal #0F766E, 2 px solid (replaces slate).
_WALL_PEN = QPen(QColor(15, 118, 110), 2)
_WALL_PEN.setCosmetic(True)  # stroke width stays constant on screen at any zoom
#: Obstacles/zones keep the v1.4 slate stroke (goal only re-colors walls).
_ENTITY_PEN = QPen(QColor(51, 65, 85), 2)
_ENTITY_PEN.setCosmetic(True)
#: AP badge rim (white, so the badge pops on any heatmap colour). Selection
#: swaps it for _HIGHLIGHT_PEN like every other entity.
_AP_MARKER_PEN = QPen(QColor(255, 255, 255), 2)
_AP_MARKER_PEN.setCosmetic(True)
_MEASURE_PEN = QPen(QColor(15, 118, 110), 1, Qt.PenStyle.DotLine)
_MEASURE_PEN.setCosmetic(True)
_HIGHLIGHT_PEN = QPen(QColor(234, 88, 12), 3)
_HIGHLIGHT_PEN.setCosmetic(True)
_HALO_FILL = QColor(255, 255, 255, 235)
_AP_MARKER = QColor(37, 99, 235, 220)
_SLATE_GREYOUT = QColor(71, 85, 105)

#: AP badge radius in screen px (screen-constant at every zoom / calibration).
_AP_MARKER_RADIUS_PX = 9.0
#: AP aim arrow: total length from the AP centre, in screen px.
_AP_BORE_LEN_PX = 26.0
#: AP badge colours: enabled (blue) / disabled (slate), light -> dark.
_AP_FILL = (QColor(96, 165, 250), QColor(29, 78, 216))
_AP_FILL_OFF = (QColor(203, 213, 225), QColor(100, 116, 139))
_AP_BORE_COLOR = QColor(30, 64, 175)
_AP_LABEL_COLOR = QColor(15, 23, 42)
#: Screen-constant gap (px) between the AP dot edge and its name label.
_AP_LABEL_GAP_PX = 6.0

_WALL_SNAP_MODE = "0/45/90"

#: Signal-strength colormap (user request 2026-12-28): a distinct shade per
#: 10 dBm step within each hue family — red (weak), orange (mid), green
#: (strong). 10 dBm = 10x less signal, so each step is an order of magnitude.
#: weak_floor = -90 dBm; step = floor((rssi + 90) / 10). Tailwind palette.
#:
#: Green starts at -60 dBm (step 3), just above the -67 dBm cutoff, so signals
#: at/above cutoff render green. Orange (-70 to -60) sits just below cutoff.
#: Red (-90 to -70) is weak signal. Tailwind palette.
_STEP_COLORS = [
    (139, 0, 0),      # step 0: -90 to -80, dark red (weakest)
    (220, 38, 38),    # step 1: -80 to -70, red
    (234, 88, 12),    # step 2: -70 to -60, dark orange (just below cutoff)
    (34, 197, 94),    # step 3: -60 to -50, green (emerald) — at/above cutoff
    (74, 222, 128),   # step 4: -50 to -40, light green
    (134, 239, 172),  # step 5: -40 to -30, brighter green
    (209, 250, 229),  # step 6: -30 to -20, very light green
    (173, 216, 230),  # step 7: -20 and above, light blue (strongest)
]
_STEP_COLORS_ARR = np.array(_STEP_COLORS, dtype=np.float32)

#: Display rendering of the signal heatmap (the per-cell colours/alpha in
#: ``_heatmap_bytes`` are the contract; this only changes how they are drawn):
#: the RSSI field is bilinearly upsampled so 10 dB band edges are smooth
#: curves, drawn with Multiply blending at this opacity (rich colour over white
#: paper while the plan's linework stays visible), with a darker contour line
#: on each band boundary.
_HEATMAP_DISPLAY_ALPHA = 215
_HEATMAP_MAX_DISPLAY_PX = 2_500_000
_HEATMAP_MAX_UPSAMPLE = 8
_HEATMAP_CONTOUR_DARKEN = 0.55


def _bilinear_upsample(field: np.ndarray, f: int) -> np.ndarray:
    """Upsample a (gy, gx) cell-centre field by integer ``f`` (bilinear,
    edge-clamped, float32). Output pixel centres map back to cell coords."""
    gy, gx = field.shape

    def axis(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = np.clip((np.arange(n * f, dtype=np.float32) + 0.5) / f - 0.5, 0.0, n - 1)
        i0 = pos.astype(np.int32)  # floor (pos >= 0)
        i1 = np.minimum(i0 + 1, n - 1)
        return i0, i1, (pos - i0).astype(np.float32)

    y0, y1, ty = axis(gy)
    x0, x1, tx = axis(gx)
    a = field[:, x0]
    rows = a + (field[:, x1] - a) * tx                               # (gy, W)
    top = rows[y0, :]
    return top + (rows[y1, :] - top) * ty[:, None]


def _packed_lut(scale: float, alpha: int) -> np.ndarray:
    """ARGB32 (little-endian BGRA bytes) colour per heatmap step."""
    rgb = np.clip(np.round(_STEP_COLORS_ARR * scale), 0, 255).astype(np.uint32)
    return ((np.uint32(alpha) << 24) | (rgb[:, 0] << 16) | (rgb[:, 1] << 8)
            | rgb[:, 2]).astype(np.uint32)


_HEATMAP_LUT = _packed_lut(1.0, _HEATMAP_DISPLAY_ALPHA)
_HEATMAP_LUT_EDGE = _packed_lut(_HEATMAP_CONTOUR_DARKEN, _HEATMAP_DISPLAY_ALPHA)


def _heatmap_display_image(per_cell: np.ndarray, mask_min: float,
                           mask_max: float) -> tuple[np.ndarray, int]:
    """BGRA (h, w, 4) uint8 display image for the signal heatmap, plus the
    upsample factor. Same 10 dB steps and mask as the per-cell colours."""
    gy, gx = per_cell.shape
    f = int(max(1, min(_HEATMAP_MAX_UPSAMPLE,
                       math.sqrt(_HEATMAP_MAX_DISPLAY_PX / max(1, gy * gx)))))
    field = per_cell.astype(np.float32, copy=False)
    if f > 1:
        field = _bilinear_upsample(field, f)
    step = np.floor((field + 90.0) * 0.1).astype(np.int8)
    np.clip(step, 0, len(_STEP_COLORS) - 1, out=step)
    # Contour line where the 10 dB step changes to the right or below.
    edge = np.zeros(step.shape, dtype=bool)
    np.not_equal(step[:, :-1], step[:, 1:], out=edge[:, :-1])
    edge[:-1, :] |= step[:-1, :] != step[1:, :]
    packed = np.where(edge, _HEATMAP_LUT_EDGE[step], _HEATMAP_LUT[step])
    packed[(field < mask_min) | (field > mask_max)] = 0  # masked: transparent
    return packed.view(np.uint8).reshape(step.shape[0], step.shape[1], 4), f


class _MultiplyPixmapItem(QGraphicsPixmapItem):
    """Pixmap drawn with Multiply blending: full-strength colour over white
    paper, while dark floor-plan linework and labels still show through."""

    def paint(self, painter, option, widget=None) -> None:  # noqa: D102
        painter.save()
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Multiply)
        super().paint(painter, option, widget)
        painter.restore()


#: v1.5 CCI colormap: low contention -> light blue, high -> deep violet.
_CCI_LOW = np.array([147.0, 197.0, 253.0])
_CCI_HIGH = np.array([76.0, 29.0, 149.0])
_CCI_ALPHA = 60


def _next_entity_id(prefix: str, existing: list[Any]) -> str:
    """Smallest unused ``prefix-N`` id against existing records."""
    taken = {getattr(rec, "id", None) for rec in existing}
    n = 1
    while f"{prefix}-{n}" in taken:
        n += 1
    return f"{prefix}-{n}"


# --------------------------------------------------------------- v1.5 seams


def _ask_known_distance_ft(parent=None) -> Optional[float]:
    """Modal "known distance (ft)" entry for the CALIBRATE tool (goal §4.1).

    Module-level seam in the same style as ``rfbui.main``'s ``_pick_*``
    helpers: tests monkeypatch this function instead of fighting QInputDialog.
    Returns ``None`` when the user cancels.
    """
    value, ok = QInputDialog.getDouble(
        parent, "Calibrate",
        "Enter the known distance between these two points (ft):",
        0.0, 0.0, 1e6, 3,
    )
    return float(value) if ok else None


_MATERIAL_CHOICES: Optional[list[tuple[str, str, dict[str, float]]]] = None
_ANTENNA_CHOICES: Optional[list[tuple[str, str, float, str]]] = None
_ANTENNA_CATALOG: Optional[list[dict[str, Any]]] = None


def _data_file(name: str) -> Path:
    return Path(__file__).resolve().parent.parent / "data" / name


def _material_choices() -> list[tuple[str, str, dict[str, float]]]:
    """ ``(id, name, {band: loss_db})`` from data/materials.json, cached."""
    global _MATERIAL_CHOICES
    if _MATERIAL_CHOICES is None:
        try:
            data = json.loads(_data_file("materials.json").read_text("utf-8"))
            _MATERIAL_CHOICES = [
                (e["id"], str(e.get("name", e["id"])),
                 {str(k): float(v) for k, v in (e.get("loss_db") or {}).items()})
                for e in data.get("materials", [])
                if isinstance(e, dict) and isinstance(e.get("id"), str)
            ]
        except (OSError, ValueError, TypeError, AttributeError):
            _MATERIAL_CHOICES = []
    return _MATERIAL_CHOICES


def _antenna_choices() -> list[tuple[str, str, float, str]]:
    """ ``(id, name, gain_dbi, band)`` from data/antennas.json, cached.

    ``band`` is the antenna's frequency band ("2.4", "5", or "6") per spec §4;
    antennas without a band field are treated as band-agnostic (empty string).
    """
    global _ANTENNA_CHOICES
    if _ANTENNA_CHOICES is None:
        try:
            data = json.loads(_data_file("antennas.json").read_text("utf-8"))
            _ANTENNA_CHOICES = [
                (e["id"], str(e.get("name", e["id"])),
                 float(e.get("gain_dbi") or 0.0),
                 str(e.get("band", "")))
                for e in data.get("antennas", [])
                if isinstance(e, dict) and isinstance(e.get("id"), str)
            ]
        except (OSError, ValueError, TypeError, AttributeError):
            _ANTENNA_CHOICES = []
    return _ANTENNA_CHOICES


def _antenna_catalog() -> list[dict[str, Any]]:
    """Full antenna entries from data/antennas.json, cached.

    Each entry is the raw catalog dict (id, name, band, gain_dbi,
    beamwidth_deg, sidelobe_db, notes). Used to render the antenna pattern
    info in the AP properties dialog.
    """
    global _ANTENNA_CATALOG
    if _ANTENNA_CATALOG is None:
        try:
            data = json.loads(_data_file("antennas.json").read_text("utf-8"))
            _ANTENNA_CATALOG = [
                e for e in data.get("antennas", [])
                if isinstance(e, dict) and isinstance(e.get("id"), str)
            ]
        except (OSError, ValueError, TypeError, AttributeError):
            _ANTENNA_CATALOG = []
    return _ANTENNA_CATALOG


def _ap_name_from_template(defaults: dict, n: int) -> str:
    """Name for the n-th placed AP from ``defaults.ap.name_template``."""
    tpl = str(defaults.get("name_template", "AP {n}"))
    try:
        return tpl.format(n=n)
    except (KeyError, IndexError, ValueError):
        return f"AP {n}"


#: RF-dirtying fields per entity kind (goal §4: property edits that change
#: prediction must mark the dispatcher tensor-dirty). Slant-range FSPL reads
#: the AP mounting height, which is zone-locked to ``ceiling_height_ft`` for
#: APs inside a zone — so AP ``mounting_height_ft`` and zone height/shape
#: edits ARE RF-dirty. Zone ``name`` stays non-RF; AP ``name``/
#: ``pattern_plane`` are non-RF (elevation patterns are metadata only).
_RF_DIRTY_FIELDS: dict[str, frozenset[str]] = {
    "wall": frozenset({"material_id", "points_ft"}),
    "obstacle": frozenset({"material_id", "x_ft", "y_ft", "width_ft",
                          "height_ft", "rotation_deg"}),
    "zone": frozenset({"ceiling_height_ft", "polygon_ft"}),
    # Per-band radio config (antenna_id / channel / width_mhz / band-enabled)
    # lives in APRecord.bands[band] and is edited per-band in the props dialog;
    # those edits mark tensor-dirty directly in _APPropsDialog._apply.
    # AP-level fields that still go through EntityPropertyCommand:
    "ap": frozenset({"enabled", "tx_power_dbm", "rotation_deg", "x_ft", "y_ft",
                     "mounting_height_ft"}),
}


class EntityPropertyCommand(QUndoCommand):
    """Undoable property edit on one floor record (v1.5 goal §4).

    ``changes`` maps field name -> new value; redo applies, undo restores.
    Dirty routing follows :data:`_RF_DIRTY_FIELDS`; every apply also emits
    ``entities_changed`` so the AP table and other listeners refresh.
    """

    def __init__(self, canvas: "CanvasView", kind: str, record: Any,
                 changes: dict, text: Optional[str] = None) -> None:
        super().__init__(text or f"Edit {kind} {getattr(record, 'id', '?')}")
        self._canvas = canvas
        self._kind = kind
        self._record = record
        self._changes = dict(changes)
        self._old = {k: getattr(record, k) for k in changes}
        self._dirty = bool(set(changes) & _RF_DIRTY_FIELDS.get(kind, frozenset()))

    def redo(self) -> None:
        self._apply(self._changes)

    def undo(self) -> None:
        self._apply(self._old)

    def _apply(self, values: dict) -> None:
        for k, v in values.items():
            setattr(self._record, k, v)
        if self._dirty:
            self._canvas._mark_tensor()
        self._canvas._after_property_edit(self._kind, self._record)


class BandConfigCommand(QUndoCommand):
    """Undoable per-band radio edit on one AP (multi-band AP model).

    ``changes`` maps band -> {field: new value} over BandConfig fields
    (``enabled`` / ``antenna_id`` / ``channel`` / ``width_mhz``). Every
    BandConfig field feeds propagation (enabling/disabling a band changes the
    num_radios dimension), so every apply is tensor-dirty.
    """

    def __init__(self, canvas: Optional["CanvasView"], ap: APRecord,
                 changes: dict[str, dict], text: Optional[str] = None,
                 on_apply: Optional[Callable[[], None]] = None) -> None:
        super().__init__(text or f"Edit radios of AP {ap.id}")
        self._canvas = canvas
        self._ap = ap
        self._on_apply = on_apply
        self._changes = {b: dict(v) for b, v in changes.items()}
        self._old = {b: {k: getattr(ap.bands[b], k) for k in v}
                     for b, v in changes.items()}

    def redo(self) -> None:
        self._apply(self._changes)

    def undo(self) -> None:
        self._apply(self._old)

    def _apply(self, values: dict[str, dict]) -> None:
        for band, fields_ in values.items():
            bc = self._ap.bands[band]
            for k, v in fields_.items():
                setattr(bc, k, v)
        if self._canvas is not None:
            self._canvas._mark_tensor()
            self._canvas._after_property_edit("ap", self._ap)
        if self._on_apply is not None:
            self._on_apply()


# --------------------------------------------------------------------------- undo


class EntityCommand(QUndoCommand):
    """One undoable add/remove of a floor entity with scene sync.

    ``kind`` is one of ``"wall" | "obstacle" | "zone" | "ap"``; ``action`` is
    ``"add"`` or ``"remove"``. Undo performs the inverse action. Geometry
    mutations route through the canvas dispatcher (tensor-dirty, region None —
    see module docstring).
    """

    def __init__(self, canvas: "CanvasView", kind: str, record: Any,
                 action: str = "add") -> None:
        super().__init__(f"{action.title()} {kind}")
        self._canvas = canvas
        self._kind = kind
        self._record = record
        self._action = action

    def redo(self) -> None:
        self._canvas._apply_entity_mutation(self._kind, self._record, self._action)

    def undo(self) -> None:
        inverse = "remove" if self._action == "add" else "add"
        self._canvas._apply_entity_mutation(self._kind, self._record, inverse)


class APPositionCommand(QUndoCommand):
    """Undoable AP move (drag). Mutates the stored APRecord in feet."""

    def __init__(self, ap: APRecord, old: tuple[float, float],
                 new: tuple[float, float]) -> None:
        super().__init__(f"Move AP {ap.id}")
        self._ap = ap
        self._old = old
        self._new = new

    def redo(self) -> None:
        self._ap.x_ft, self._ap.y_ft = self._new

    def undo(self) -> None:
        self._ap.x_ft, self._ap.y_ft = self._old


class APRotationCommand(QUndoCommand):
    """Undoable AP rotation (degrees, normalised 0..359)."""

    def __init__(self, ap: APRecord, old_deg: float, new_deg: float) -> None:
        super().__init__(f"Rotate AP {ap.id}")
        self._ap = ap
        self._old = old_deg
        self._new = new_deg

    def redo(self) -> None:
        self._ap.rotation_deg = self._new

    def undo(self) -> None:
        self._ap.rotation_deg = self._old


# ----------------------------------------------------------------------- canvas


class CanvasView(QGraphicsView):
    """Interactive floor-plan canvas: tools, layers, floor_lock, dirty routing."""

    status_message = pyqtSignal(str)
    measurement_changed = pyqtSignal(float)  # feet
    floor_changed = pyqtSignal()
    calibration_changed = pyqtSignal()
    #: Emitted after any entity add/remove mutation (walls/obstacles/zones/APs).
    entities_changed = pyqtSignal()
    #: v1.5: emitted with the new selection (kind, id) or None on every
    #: selection change (canvas click, erase, floor switch) so the MainWindow
    #: AP table can highlight the matching row.
    selection_changed = pyqtSignal(object)
    #: v1.7: SURVEY_STAMP click at scene (x_ft, y_ft).
    survey_stamp_requested = pyqtSignal(float, float)

    def __init__(
        self,
        parent=None,
        dispatcher: Any = None,
        undo_stack=None,
    ) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(self.renderHints() | QPainter.RenderHint.Antialiasing)
        # Origin at the floor-plan top-left (spec §5): pin the scene rect's
        # top-left to the viewport's top-left so viewport px map deterministically
        # to scene feet (identity at scale 1) instead of centering.
        self.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )

        self._floor: Optional[FloorDesign] = None
        self.dispatcher = dispatcher  # duck-typed: mark_tensor_dirty / mark_phy_dirty
        self.undo_stack = undo_stack  # QUndoStack owned by MainWindow

        self.tool: Tool = Tool.PAN
        self.grid_snap_enabled: bool = True
        self.grid_snap_ft: float = 1.0
        #: Ctrl+arrow nudge step for moving a selected entity (ft).
        self.nudge_step_ft: float = 0.25
        #: Injectable: pixels-span -> known real distance in feet (calibration).
        self.known_distance_provider: Optional[Callable[[float], float]] = None
        self.min_rssi_dbm: float = -67.0
        #: v1.5 display-only signal-strength mask window (goal §5.4): cells
        #: whose predicted RSSI falls outside [mask_min_dbm, mask_max_dbm]
        #: are hidden. NEVER touches the RF dispatcher.
        self.mask_min_dbm: float = -100.0
        #: Default max is 0 dBm (above any realistic WiFi RSSI) so ALL cells
        #: are shown by default. The old default of min_rssi_dbm (-67) hid
        #: every cell stronger than the cutoff — strong signal (green/blue)
        #: rendered transparent/white, which is why the heatmap looked blank.
        self.mask_max_dbm: float = 0.0
        #: v1.5: default radio attributes for newly placed APs (config.yaml
        #: ``defaults.ap``); merged over the v1.4 built-in defaults.
        self.ap_defaults: dict = {}

        # in-progress drawing state (scene feet)
        self._pending_points: list[QPointF] = []
        self._pending_kind: Optional[Tool] = None
        self._calib_first_vp = None
        self._obstacle_anchor: Optional[QPointF] = None
        self._ap_drag: Optional[tuple[APRecord, QGraphicsItemGroup, tuple[float, float]]] = None
        #: v1.7: in-progress AP rotation drag (ap, group, start_rot_deg, start_pt).
        self._ap_rotate_drag: Optional[
            tuple[APRecord, QGraphicsItemGroup, float, QPointF]
        ] = None
        self._measure_first: Optional[QPointF] = None
        self._selection: Optional[tuple[str, str]] = None  # (kind, id)
        self._preview_item: Optional[QGraphicsItem] = None
        #: v1.5: persistent committed-measurement annotations (line/halo/label).
        self._measure_annotations: list[QGraphicsItem] = []

        # id -> list of QGraphicsItems backing one floor record
        self._items: dict[str, list[QGraphicsItem]] = {}
        self._layer_items: dict[str, list[QGraphicsItem]] = {name: [] for name in LAYERS}
        self._heatmap_bytes: Optional[bytes] = None  # keep QImage backing alive
        #: v1.5: last tensors rendered, kept so the display-only mask can
        #: re-render WITHOUT an RF recompute.
        self._heatmap_tensor: Optional[np.ndarray] = None
        self._cci_tensor: Optional[np.ndarray] = None
        #: Band of each radio slice in ``_heatmap_tensor`` (compute_signal
        #: order), captured at render time so band filtering selects slices.
        self._heatmap_radio_bands: Optional[list[str]] = None
        #: Per-band CCI scores (band -> (gy, gx)); the CCI layer shows the sum
        #: over visible bands. ``None`` band key = unsplit legacy tensor.
        self._cci_by_band: Optional[dict[Optional[str], np.ndarray]] = None
        #: Band filter (Signal tab checkboxes): which bands feed Signal/CCI.
        #: Display-only — toggling re-renders cached tensors, never recomputes.
        self._band_visible: dict[str, bool] = {b: True for b in VALID_BANDS}
        #: v1.7 survey points shown on the "measured" layer (see
        #: set_measured_points) and their colour mode.
        self._measured_points: list[dict] = []
        self._measured_mode: str = "rssi"
        #: v1.5: per-entity stroke item + its base pen (selection highlight
        #: touches ONLY the stroke item — the AP label halo keeps NoPen).
        self._stroke_item: dict[str, QGraphicsItem] = {}
        self._stroke_kind: dict[str, str] = {}
        self._base_pen: dict[str, QPen] = {}
        #: v1.5: open non-modal property editors (kept alive until closed).
        self._property_dialogs: list[QDialog] = []
        self._last_context_menu: Optional[QMenu] = None

        self._cum_scale: float = 1.0
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._update_drag_mode()

    # ------------------------------------------------------------- model wiring

    @property
    def floor(self) -> Optional[FloorDesign]:
        return self._floor

    def set_floor(self, floor: Optional[FloorDesign]) -> None:
        """Adopt a FloorDesign as the editing target; rebuild all scene items."""
        self._floor = floor
        self._pending_points = []
        self._pending_kind = None
        self._calib_first_vp = None
        self._measure_first = None
        self._measure_annotations = []
        self._scene.clear()
        self._items.clear()
        self._stroke_item.clear()
        self._stroke_kind.clear()
        self._base_pen.clear()
        for lst in self._layer_items.values():
            lst.clear()
        self._heatmap_bytes = None
        self._heatmap_tensor = None
        self._heatmap_radio_bands = None
        self._cci_tensor = None
        self._cci_by_band = None
        self._measured_points = []  # survey points belong to the old floor
        self._band_visible = {
            b: (True if floor is None else bool(
                floor.view_state.layer_visibility.get(band_layer_key(b), True)))
            for b in VALID_BANDS
        }
        self._set_selection(None)
        if floor is None:
            self._scene.setSceneRect(0, 0, 1000, 1000)
            self.floor_changed.emit()
            return
        cal = floor.calibration
        self._scene.setSceneRect(0, 0, cal.width_px * cal.feet_per_pixel,
                                 cal.height_px * cal.feet_per_pixel)
        for zone in floor.ceiling_zones:
            self._attach_entity("zone", zone, add=True)
        for wall in floor.walls:
            self._attach_entity("wall", wall, add=True)
        for ob in floor.obstacles:
            self._attach_entity("obstacle", ob, add=True)
        for ap in floor.aps:
            self._attach_entity("ap", ap, add=True)
        self._apply_stored_layer_visibility()
        self.floor_changed.emit()

    def set_undo_stack(self, stack) -> None:
        self.undo_stack = stack

    def _mark_tensor(self) -> None:
        if self.dispatcher is not None:
            self.dispatcher.mark_tensor_dirty(None)

    # ------------------------------------------------------------------- tools

    def set_tool(self, tool) -> None:
        tool = Tool(tool)
        if tool == self.tool:
            return
        self._cancel_pending()
        self.tool = tool
        self._update_drag_mode()
        self.status_message.emit(f"tool: {tool.value}")

    def _update_drag_mode(self) -> None:
        # PAN tool uses the built-in scroll-hand drag; every other tool handles
        # the mouse manually (AP dragging is implemented manually too, so items
        # never carry ItemIsMovable).
        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
            if self.tool == Tool.PAN
            else QGraphicsView.DragMode.NoDrag
        )

    @property
    def hit_tolerance_ft(self) -> float:
        """8 canvas px in feet, via calibration.feet_per_pixel (spec §7)."""
        fpp = self._floor.calibration.feet_per_pixel if self._floor else 0.1
        return HIT_TOLERANCE_PX * fpp

    @property
    def floor_locked(self) -> bool:
        return bool(self._floor and self._floor.view_state.floor_lock)

    def unlock_floor(self) -> None:
        """Explicitly release the post-calibration lock (recalibration path)."""
        if self._floor is not None:
            self._floor.view_state.floor_lock = False
            self.status_message.emit("floor unlocked for recalibration")

    def lock_floor(self) -> None:
        """Lock the floor plan so calibration cannot be changed."""
        if self._floor is not None:
            self._floor.view_state.floor_lock = True
            self.status_message.emit("floor locked")

    # ------------------------------------------------------------- view / zoom

    def reset_view(self) -> None:
        """Identity view transform, scrollbars to 0 (deterministic tests)."""
        self.resetTransform()
        self._cum_scale = 1.0
        self.horizontalScrollBar().setValue(0)
        self.verticalScrollBar().setValue(0)
        self._rescale_ap_markers()

    def fit_to_floor(self) -> None:
        """Fit the whole calibrated floor extent into the viewport."""
        self.reset_view()
        rect = self._scene.sceneRect()
        if rect.isEmpty():
            return
        self.fitInView(rect.adjusted(-2, -2, 2, 2),
                       Qt.AspectRatioMode.KeepAspectRatio)
        self._cum_scale = self.transform().m11()
        self._rescale_ap_markers()

    def wheelEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """Cursor-anchored wheel zoom (spec §7).

        Anchoring is done explicitly (not via AnchorUnderMouse) so synthetic
        wheel events in headless tests anchor exactly: the scene point under
        the cursor is preserved by correcting the scroll offsets after scale.
        """
        if self._floor is None:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            event.ignore()
            return
        factor = ZOOM_FACTOR if delta > 0 else 1.0 / ZOOM_FACTOR
        new_scale = self._cum_scale * factor
        if not (0.02 <= new_scale <= 200.0):
            event.accept()
            return
        self._zoom_anchored(factor, event.position())
        self._rescale_ap_markers()  # AP dots stay ~6 px on screen at any zoom
        event.accept()

    def _zoom_anchored(self, factor: float, viewport_pos: QPointF) -> None:
        anchor = viewport_pos.toPoint()
        before = self.mapToScene(anchor)
        self.scale(factor, factor)
        after = self.mapToScene(anchor)
        self._cum_scale *= factor
        ds = after - before  # scene-space drift of the anchored point
        sc = self.transform().m11()
        h = self.horizontalScrollBar()
        v = self.verticalScrollBar()
        h.setValue(h.value() - int(round(ds.x() * sc)))
        v.setValue(v.value() - int(round(ds.y() * sc)))

    # ------------------------------------------------------------------ mouse

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            # Give the canvas focus so Ctrl+arrow keys (layout pan or entity
            # nudge) reach this widget even after clicking a toolbar/dock.
            self.setFocus()
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._floor is not None
            and self.tool != Tool.PAN
        ):
            vp = event.position().toPoint()
            pt = self.mapToScene(vp)
            if self._handle_left_press(pt, vp):
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._ap_drag is not None:
            pt = self.mapToScene(event.position().toPoint())
            self._ap_drag[1].setPos(pt)
            self._ap_drag[0].x_ft, self._ap_drag[0].y_ft = pt.x(), pt.y()
            self.status_message.emit(
                f"AP {self._ap_drag[0].id}: ({pt.x():.1f}, {pt.y():.1f}) ft")
            event.accept()
            return
        if self._ap_rotate_drag is not None:
            self._update_ap_rotation_drag(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        if self._obstacle_anchor is not None:
            self._update_preview(self._make_obstacle_preview(
                self._rect_preview(self._obstacle_anchor,
                                   self.mapToScene(event.position().toPoint()))))
            event.accept()
            return
        if self._pending_kind in (Tool.WALL, Tool.ZONE, Tool.MEASURE):
            pt = self.mapToScene(event.position().toPoint())
            self._update_pending_preview(pt)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._ap_drag is not None:
                self._commit_ap_drag()
                event.accept()
                return
            if self._ap_rotate_drag is not None:
                self._commit_ap_rotation_drag()
                event.accept()
                return
            if self._obstacle_anchor is not None:
                self._commit_obstacle_drag(self.mapToScene(event.position().toPoint()))
                event.accept()
                return
            if self.tool == Tool.MEASURE and self._measure_first is not None:
                # v1.5: press-drag-release measure commits on release.
                self._commit_measure_drag(self.mapToScene(event.position().toPoint()))
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        """v1.5: right-click an entity -> Properties… / Delete context menu.

        The menu is popped (non-blocking) and kept on ``_last_context_menu``
        so headless tests can inspect/trigger its actions.
        """
        if self._floor is None:
            event.ignore()
            return
        pt = self.mapToScene(event.pos())
        hit = self._hit_entity(pt)
        if hit is None:
            # Right-click on empty floor: offer a coverage snapshot at the
            # click location (goal: right-click snapshot of nearest 5 APs).
            menu = QMenu(self)
            menu.setObjectName("floor_context_menu")
            act = menu.addAction("Coverage Snapshot…")
            act.triggered.connect(lambda _=False, p=pt: self._show_coverage_snapshot(p))
            self._last_context_menu = menu
            menu.popup(event.globalPos())
            event.accept()
            return
        self._set_selection(hit)
        menu = QMenu(self)
        menu.setObjectName("entity_context_menu")
        act_props = menu.addAction("Properties…")
        menu.addAction("Delete")
        act_props.triggered.connect(lambda _=False: self.show_entity_properties(*hit))
        menu.actions()[1].triggered.connect(lambda _=False: self._remove_entity(*hit))
        self._last_context_menu = menu
        menu.popup(event.globalPos())
        event.accept()

    @staticmethod
    def _rssi_color(rssi_dbm: float) -> QColor:
        """Screen-constant RSSI colour matching the stepped heatmap ramp:
        each 10 dBm step gets a distinct shade within red (weak), orange
        (mid), or green (strong)."""
        weak_floor = -90.0
        step = int((rssi_dbm - weak_floor) / 10.0)
        step = max(0, min(step, len(_STEP_COLORS) - 1))
        r, g, b = _STEP_COLORS[step]
        return QColor(r, g, b)

    def _snapshot_rows(self, point) -> list:
        """Right-click snapshot computation: predicted RSSI from the enabled
        APs at the given scene point. Returns ``[(dist_ft, ap, rssi_dbm),
        ...]`` for the top 5 APs sorted by signal strength (strongest first).
        Pure of Qt so it can be tested headlessly.

        With per-band radios, each AP contributes one tensor slice per enabled
        band; the reported RSSI per AP is the max across its enabled bands.
        """
        if self._floor is None:
            return []
        floor = self._floor
        enabled = [ap for ap in floor.aps if ap.enabled]
        if not enabled:
            return []
        px, py = float(point.x()), float(point.y())
        gy, gx = grid_dims(floor)  # 1 ft cells
        j = min(max(int(round(px - 0.5)), 0), gx - 1)
        i = min(max(int(round(py - 0.5)), 0), gy - 1)
        # One radio slice per enabled (AP, band) pair, floor.aps x VALID_BANDS.
        radios = [
            (ap, band)
            for ap in enabled
            for band in VALID_BANDS
            if ap.bands[band].enabled
        ]
        if not radios:
            return []
        # Reuse the already-computed heatmap tensor when it matches the current
        # floor grid, avoiding a full RF recompute on every right-click.
        tensor = self._heatmap_tensor
        if tensor is None or tensor.shape != (gy, gx, len(radios)):
            try:
                tensor = compute_signal(floor)  # (grid_y, grid_x, num_radios)
            except ValueError:
                return []
        cell_vals = tensor[i, j, :]  # (num_radios,)
        # Map each AP to its radio slice indices in the tensor.
        ap_to_radio_idx: dict[str, list[int]] = {ap.id: [] for ap in enabled}
        # Only bands shown on the heatmap (Signal-tab band filter) count.
        for k, (ap, band) in enumerate(radios):
            if self.band_visible(band):
                ap_to_radio_idx[ap.id].append(k)
        rows = []
        for ap in enabled:
            idxs = ap_to_radio_idx[ap.id]
            if not idxs:
                continue  # AP has no enabled (or no visible) bands
            max_rssi = float(max(cell_vals[k] for k in idxs))
            rows.append((math.hypot(ap.x_ft - px, ap.y_ft - py), ap, max_rssi))
        rows.sort(key=lambda r: r[2], reverse=True)
        return rows[:5]

    def _snapshot_radio_rows(self, point) -> list[dict]:
        """Per-radio detail for the Coverage Snapshot: one dict per enabled,
        visible (AP, band) radio of the top-5 APs from :meth:`_snapshot_rows`,
        in that AP order, radios strongest first. Each dict has ``ap``,
        ``band``, ``channel``, ``width_mhz``, ``rssi_dbm``, ``streams`` and
        ``phy`` (:class:`rfbengine.phy_rates.PhyRate` or None = no link)."""
        top = self._snapshot_rows(point)
        if not top or self._floor is None:
            return []
        floor = self._floor
        enabled = [ap for ap in floor.aps if ap.enabled]
        radios = [(ap, band) for ap in enabled for band in VALID_BANDS
                  if ap.bands[band].enabled]
        gy, gx = grid_dims(floor)
        tensor = self._heatmap_tensor
        if tensor is None or tensor.shape != (gy, gx, len(radios)):
            try:
                tensor = compute_signal(floor)
            except ValueError:
                return []
        j = min(max(int(round(float(point.x()) - 0.5)), 0), gx - 1)
        i = min(max(int(round(float(point.y()) - 0.5)), 0), gy - 1)
        by_ap: dict[str, list[dict]] = {}
        for k, (ap, band) in enumerate(radios):
            if not self.band_visible(band):
                continue
            bc = ap.bands[band]
            rssi = float(tensor[i, j, k])
            by_ap.setdefault(ap.id, []).append({
                "ap": ap, "band": band, "channel": bc.channel,
                "width_mhz": int(bc.width_mhz), "rssi_dbm": rssi,
                "streams": int(ap.spatial_streams),
                "phy": he_phy_rate(rssi, int(bc.width_mhz), int(ap.spatial_streams),
                                   int(ap.guard_interval_us)),
            })
        out: list[dict] = []
        for _dist, ap, _rssi in top:
            out.extend(sorted(by_ap.get(ap.id, []), key=lambda r: r["rssi_dbm"],
                              reverse=True))
        return out

    def _show_coverage_snapshot(self, point) -> None:
        """Right-click snapshot: predicted RSSI from the enabled APs at the
        clicked floor location. Shows the top dBm signal strength and the top
        5 APs sorted strongest to weakest, with AP name, signal strength, and
        channel."""
        if self._floor is None:
            return
        top = self._snapshot_rows(point)
        if not top:
            enabled = [ap for ap in self._floor.aps if ap.enabled]
            if not enabled:
                QMessageBox.information(self, "Coverage Snapshot",
                                        "No enabled APs on this floor.")
            else:
                QMessageBox.information(self, "Coverage Snapshot",
                                        "Unable to compute coverage at this "
                                        "location.")
            return
        px, py = float(point.x()), float(point.y())
        top_rssi = top[0][2]
        rows = self._snapshot_radio_rows(point)
        dlg = QDialog(self)
        dlg.setWindowTitle("Coverage Snapshot")
        dlg.setObjectName("snapshot_dialog")
        dlg.setModal(True)
        dlg.setStyleSheet(PANEL_QSS + _DIALOG_QSS)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        layout.addLayout(_dialog_header(
            dlg, "Coverage snapshot", f"At ({px:.1f}, {py:.1f}) ft · top 5 APs by "
            "signal strength, one row per radio", "survey_stamp"))

        linked = [r for r in rows if r["phy"] is not None]
        best = max(linked, key=lambda r: r["phy"].rate_mbps, default=None)
        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        sig_tile = UiTile("Top signal strength", dlg)
        sig_tile.value.setObjectName("snapshot_top_signal")
        sig_tile.set(f"{top_rssi:.1f} dBm")
        sig_tile.value.setStyleSheet(f"color: {self._rssi_color(top_rssi).darker(150).name()};")
        rate_tile = UiTile("Best PHY rate", dlg)
        if best is not None:
            rate_tile.set(f"{best['phy'].rate_mbps:,.1f} Mb/s", "good")
        else:
            rate_tile.set("No link", "bad")
        tiles.addWidget(sig_tile, 1)
        tiles.addWidget(rate_tile, 1)
        layout.addLayout(tiles)

        if best is not None:
            ph = best["phy"]
            head = QLabel(
                f"Best PHY rate {ph.rate_mbps:,.1f} Mb/s via "
                f"<b>{best['ap'].name or best['ap'].id}</b>, {BAND_LABELS[best['band']]} "
                f"ch {best['channel']}, {ph.width_mhz} MHz, "
                f"{ph.spatial_streams} stream{'s' if ph.spatial_streams != 1 else ''}, "
                f"MCS {ph.mcs} ({ph.modulation})", dlg)
        else:
            head = QLabel("No usable link here: every radio is below MCS 0.", dlg)
            head.setStyleSheet("color: #b91c1c;")
        head.setObjectName("snapshot_best_phy")
        head.setWordWrap(True)
        layout.addWidget(head)

        headers = ["AP", "Band · Ch", "Signal Strength", "Width", "Streams",
                   "MCS", "PHY Rate"]
        table = QTableWidget(len(rows), len(headers), dlg)
        table.setHorizontalHeaderLabels(headers)
        ui_style_table(table)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # read-only: no focus box
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        right = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        prev_ap = None
        for r, row in enumerate(rows):
            ap, ph = row["ap"], row["phy"]
            name = QTableWidgetItem(ap.name or ap.id if ap.id != prev_ap else "")
            prev_ap = ap.id
            table.setItem(r, 0, name)
            table.setItem(r, 1, QTableWidgetItem(
                f"{BAND_LABELS[row['band']]} · {row['channel']}"))
            sig_item = QTableWidgetItem(f"{row['rssi_dbm']:.1f} dBm")
            # Heatmap hue, darkened so the palest greens stay readable as text.
            sig_item.setForeground(self._rssi_color(row["rssi_dbm"]).darker(150))
            sig_item.setTextAlignment(right)
            table.setItem(r, 2, sig_item)
            for c, text in ((3, f"{row['width_mhz']} MHz"), (4, str(row["streams"]))):
                it = QTableWidgetItem(text)
                it.setTextAlignment(right)
                table.setItem(r, c, it)
            if ph is None:
                mcs = QTableWidgetItem("—")
                rate = QTableWidgetItem("no link")
                rate.setForeground(QColor(185, 28, 28))
                need = he_min_sensitivity_dbm(0, row["width_mhz"])
                tip = f"Below MCS 0 ({need:.0f} dBm needed at {row['width_mhz']} MHz)"
                mcs.setToolTip(tip)
                rate.setToolTip(tip)
            else:
                mcs = QTableWidgetItem(f"{ph.mcs}  {ph.modulation}")
                rate = QTableWidgetItem(f"{ph.rate_mbps:,.1f} Mb/s")
                rate.setToolTip(f"MCS {ph.mcs} needs ≥ {ph.min_rssi_dbm:.0f} dBm at "
                                f"{ph.width_mhz} MHz; GI {ph.gi_ns / 1000:g} µs")
                f = rate.font()
                f.setBold(True)
                rate.setFont(f)
            rate.setTextAlignment(right)
            table.setItem(r, 5, mcs)
            table.setItem(r, 6, rate)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        width = (sum(table.columnWidth(c) for c in range(table.columnCount()))
                 + 2 * table.frameWidth() + 24)
        table.setMinimumWidth(min(width, 900))
        rows_h = sum(table.rowHeight(r) for r in range(min(len(rows), 12)))
        table.setMinimumHeight(table.horizontalHeader().sizeHint().height()
                               + rows_h + 2 * table.frameWidth() + 4)
        layout.addWidget(table)
        layout.addWidget(ui_hint(
            "PHY rate = 802.11ax (Wi-Fi 6) data rate for the highest MCS this "
            "signal meets, using IEEE minimum receiver sensitivity (+3 dB per "
            "width doubling). Signal only — noise and interference are not "
            "modelled — and it assumes the client supports the AP's streams "
            "and width. Real clients often do a little better.", dlg))
        footer = QHBoxLayout()
        footer.addStretch(1)
        close = ui_button("Close", "primary", dlg)
        close.setDefault(True)
        close.clicked.connect(dlg.accept)
        footer.addWidget(close)
        layout.addLayout(footer)
        dlg.exec()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.tool in (Tool.WALL, Tool.ZONE):
            self._commit_pending()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        ctrl = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        if ctrl and key in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            # Undo/redo work canvas-direct even without a MainWindow action
            # (MainWindow routes the same keys through its QUndoStack actions).
            if self.undo_stack is not None:
                if key == Qt.Key.Key_Z:
                    self.undo_stack.undo()
                else:
                    self.undo_stack.redo()
                event.accept()
                return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right,
                   Qt.Key.Key_Up, Qt.Key.Key_Down):
            # Arrow keys: move the selected entity precisely, or pan the
            # layout when nothing is selected.
            if self._selection is not None and self._floor is not None:
                kind, ent_id = self._selection
                rec = self._find_entity(kind, ent_id)
                if rec is not None:
                    self._nudge_selected(kind, rec, key)
                    event.accept()
                    return
            else:
                # Nothing selected: nudge the view (layout pan).
                self._pan_layout(key)
                event.accept()
                return
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Minus, Qt.Key.Key_Equal):
            # + / - : lengthen or shorten a selected wall along its own
            # direction (keeps start point and heading, moves the endpoint).
            if self._selection is not None and self._floor is not None:
                kind, ent_id = self._selection
                if kind == "wall":
                    rec = self._find_entity(kind, ent_id)
                    if rec is not None:
                        self._adjust_wall_length(rec, key)
                        event.accept()
                        return
        if key == Qt.Key.Key_Escape:
            self._cancel_pending()
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if self._pending_kind is not None:
                self._commit_pending()
                event.accept()
                return
        if key == Qt.Key.Key_Delete or key == Qt.Key.Key_Backspace:
            if self._selection is not None and self._floor is not None:
                kind, ent_id = self._selection
                self._remove_entity(kind, ent_id)
                event.accept()
                return
        if key == Qt.Key.Key_R and self._floor is not None:
            ap = self._selected_ap()
            if ap is not None:
                old = ap.rotation_deg
                new = (old + 15.0) % 360.0
                self._push(APRotationCommand(ap, old, new))
                self._refresh_ap_items(ap)
                self._mark_tensor()
                event.accept()
                return
        super().keyPressEvent(event)

    # ------------------------------------------------------- tool interactions

    def _handle_left_press(self, pt: QPointF, viewport_pt) -> bool:
        tool = self.tool
        if tool == Tool.CALIBRATE:
            self._calibrate_click(pt, viewport_pt)
            return True
        if tool == Tool.WALL:
            self._wall_click(pt)
            return True
        if tool == Tool.OBSTACLE:
            self._obstacle_anchor = pt
            self._update_preview(
                self._make_obstacle_preview(self._rect_preview(pt, pt))
            )
            return True
        if tool == Tool.ZONE:
            self._zone_click(pt)
            return True
        if tool == Tool.AP_PLACE:
            ap = self._ap_at(pt)
            if ap is not None:
                if self._clicked_bore(pt, ap):
                    # Drag the bore line to rotate the AP.
                    self._ap_rotate_drag = (ap, self._items[ap.id][0],
                                            ap.rotation_deg, pt)
                else:
                    # Capture the TRUE pre-drag position for undo (v1.5:
                    # dragging with SELECT uses the same command; old must be
                    # the stored position, not the grab point).
                    self._ap_drag = (ap, self._items[ap.id][0],
                                     (ap.x_ft, ap.y_ft))
            else:
                self._place_ap(pt)
            return True
        if tool == Tool.MEASURE:
            self._measure_click(pt)
            return True
        if tool == Tool.SURVEY_STAMP:
            if self._floor is not None:
                self.survey_stamp_requested.emit(float(pt.x()), float(pt.y()))
            return True
        if tool in (Tool.SELECT, Tool.ERASE):
            hit = self._hit_entity(pt)
            self._set_selection((hit[0], hit[1]) if hit else None)
            if tool == Tool.ERASE and hit:
                self._remove_entity(hit[0], hit[1])
            elif tool == Tool.SELECT and hit is not None and hit[0] == "ap":
                ap = self._selected_ap()
                if ap is not None:
                    if self._clicked_bore(pt, ap):
                        # Drag the bore line to rotate the AP around its centre.
                        self._ap_rotate_drag = (ap, self._items[ap.id][0],
                                                ap.rotation_deg, pt)
                    else:
                        # v1.5: SELECT-tool left-click-hold drags the AP.
                        self._ap_drag = (ap, self._items[ap.id][0],
                                         (ap.x_ft, ap.y_ft))
            return True
        return False

    # -- calibration (two-click scale, spec §7)

    def _calibrate_click(self, pt: QPointF, viewport_pt) -> None:
        if self.floor_locked:
            self.status_message.emit(
                "floor locked after calibration — call unlock_floor() to recalibrate")
            return
        if self._calib_first_vp is None:
            self._calib_first_vp = viewport_pt
            self.status_message.emit("calibration: first point set; click second point")
            return
        first_vp = self._calib_first_vp
        self._calib_first_vp = None
        # Span is measured in SCENE FEET: map both clicks back through the
        # current view transform so the result is zoom-invariant. The view
        # transform encodes the current calibration, so the scene distance
        # between the two clicks is the distance under the current fpp, and
        # fpp_new = fpp_old * known_ft / scene_dist keeps ft-per-image-pixel
        # consistent regardless of zoom / fit-to-floor.
        first_pt = self.mapToScene(first_vp)
        second_pt = self.mapToScene(viewport_pt)
        scene_dist = math.hypot(second_pt.x() - first_pt.x(),
                                second_pt.y() - first_pt.y())
        if self._floor is None or scene_dist <= 0:
            self.status_message.emit("calibration cancelled (zero pixel span)")
            return
        fpp_old = self._floor.calibration.feet_per_pixel
        if self.known_distance_provider is not None:
            known_ft = self.known_distance_provider(scene_dist)
        else:
            # v1.5: modal "known distance (ft)" entry (module-level seam so
            # headless tests can monkeypatch rfbui.canvas._ask_known_distance_ft).
            known_ft = _ask_known_distance_ft(self)
        if known_ft is None or not (known_ft > 0):
            self.status_message.emit(
                "calibration: known distance cancelled or invalid")
            return
        self.apply_calibration(fpp_old * known_ft / scene_dist)

    def apply_calibration(self, feet_per_pixel: float) -> None:
        """Set the floor scale + lock it (spec §7 floor_lock).

        Recalibration semantics (user-reported bug, 2026-12-28): the stored
        planar geometry (wall points, obstacle footprints, zone polygons, AP
        positions) is rescaled by ``fpp_new / fpp_old`` so every entity stays
        anchored to the same floor-plan image feature, and the view transform
        is compensated so the floor plan's ON-SCREEN size never changes.
        Calibration is a scale-metadata operation: it must not visually shrink
        or grow the imported floor plan.
        """
        if self._floor is None or not (feet_per_pixel > 0):
            return
        cal = self._floor.calibration
        fpp_old = cal.feet_per_pixel
        ratio = feet_per_pixel / fpp_old if fpp_old > 0 else 1.0
        if ratio != 1.0:
            self._rescale_floor_geometry(ratio)
        cal.feet_per_pixel = feet_per_pixel
        self._floor.view_state.floor_lock = True
        # Scene extent follows the new scale; the view transform is
        # compensated below so the floor plan's on-screen size never changes.
        self._scene.setSceneRect(0, 0, cal.width_px * cal.feet_per_pixel,
                                 cal.height_px * cal.feet_per_pixel)
        self._rescale_image_item()
        if ratio != 1.0:
            # Keep the floor plan's on-screen size: compensate the view scale
            # by fpp_old / fpp_new, anchored at the viewport centre.
            self._zoom_anchored(fpp_old / feet_per_pixel,
                                QPointF(self.viewport().width() / 2.0,
                                        self.viewport().height() / 2.0))
        self._rescale_ap_markers()
        self._rescale_measure_annotations(ratio)
        self.calibration_changed.emit()
        self._mark_tensor()
        self.status_message.emit(
            f"calibrated: {feet_per_pixel:.6g} ft/px (floor locked)")

    def _rescale_floor_geometry(self, ratio: float) -> None:
        if self._floor is None or ratio == 1.0:
            return
        for wall in self._floor.walls:
            wall.points_ft = [[x * ratio, y * ratio]
                              for x, y in wall.points_ft]
            self._refresh_wall_item(wall)
        for ob in self._floor.obstacles:
            ob.x_ft *= ratio
            ob.y_ft *= ratio
            ob.width_ft *= ratio
            ob.height_ft *= ratio
            self._refresh_obstacle_item(ob)
        for zone in self._floor.ceiling_zones:
            zone.polygon_ft = [[x * ratio, y * ratio]
                               for x, y in zone.polygon_ft]
            self._refresh_zone_item(zone)
        for ap in self._floor.aps:
            ap.x_ft *= ratio
            ap.y_ft *= ratio
            self._refresh_ap_items(ap)

    def _rescale_measure_annotations(self, ratio: float) -> None:
        """Scale committed MEASURE annotation geometry with the calibration.

        Annotations are view artifacts (scene feet); after a recalibration they
        must keep spanning the same two image features, so their endpoints and
        labels scale by the same ratio — including the distance TEXT, which
        must stay truthful under the new scale (stored-geometry rescale
        semantics, see :meth:`apply_calibration`).
        """
        if ratio == 1.0:
            return
        ann = self._measure_annotations
        for i in range(0, len(ann), 3):
            line, halo, label = ann[i:i + 3]
            ln = line.line()
            line.setLine(ln.x1() * ratio, ln.y1() * ratio,
                         ln.x2() * ratio, ln.y2() * ratio)
            text = label.text()  # f"{dist:.1f} ft"
            try:
                value = float(text.split(" ", 1)[0])
            except ValueError:
                value = None
            if value is not None:
                label.setText(f"{value * ratio:.1f} ft")
            label.setPos(label.pos().x() * ratio, label.pos().y() * ratio)
            self._size_halo(halo, label)

    def _refresh_wall_item(self, wall: Wall) -> None:
        items = self._items.get(wall.id)
        if items:
            items[0].setPath(self._wall_path(wall))

    def _refresh_obstacle_item(self, ob: Obstacle) -> None:
        items = self._items.get(ob.id)
        if items:
            items[0].setRect(-ob.width_ft / 2.0, -ob.height_ft / 2.0,
                             ob.width_ft, ob.height_ft)
            items[0].setPos(ob.x_ft, ob.y_ft)

    def _refresh_zone_item(self, zone: CeilingZone) -> None:
        items = self._items.get(zone.id)
        if items:
            items[0].setPolygon(QPolygonF([QPointF(x, y)
                                           for x, y in zone.polygon_ft]))

    def _wall_path(self, wall: Wall) -> "QPainterPath":
        path = QPainterPath()
        pts = wall.points_ft
        if pts:
            path.moveTo(pts[0][0], pts[0][1])
            for p in pts[1:]:
                path.lineTo(p[0], p[1])
        return path

    def _rescale_image_item(self) -> None:
        for item in self._layer_items["floor_image"]:
            if isinstance(item, QGraphicsPixmapItem) and self._floor is not None:
                fpp = self._floor.calibration.feet_per_pixel
                item.setScale(fpp)  # PyQt6 6.12.2: QGraphicsItem.setScale is uniform-only (single arg)

    def set_floor_image(self, image: Optional[QImage]) -> None:
        """Attach/detach the base floor-plan image (layer: floor_image)."""
        for item in list(self._layer_items["floor_image"]):
            self._scene.removeItem(item)
        self._layer_items["floor_image"].clear()
        if image is None or image.isNull():
            return
        pixmap = QPixmap.fromImage(image)
        item = self._scene.addPixmap(pixmap)
        item.setPos(0, 0)
        self._register_layer_item("floor_image", item)
        self._rescale_image_item()
        # Expand the scene rect to cover the imported image. After "New
        # Project" the calibration is a 1x1 px blank floor, so the scene rect
        # is 1x1 feet — far too small for a real floor plan. Without this the
        # Pan tool (ScrollHandDrag) has nowhere to drag within.
        if self._floor is not None:
            fpp = self._floor.calibration.feet_per_pixel
            self._scene.setSceneRect(0, 0, image.width() * fpp,
                                     image.height() * fpp)

    # -- walls (angle snap + endpoint/grid snap, spec §6)

    def _wall_click(self, pt: QPointF) -> None:
        if not self._pending_points:
            snapped = self._snap_wall_start(pt)
            self._pending_points.append(snapped)
            self._pending_kind = Tool.WALL
        else:
            snapped = self._snap_wall_vertex(self._pending_points[-1], pt)
            self._pending_points.append(snapped)
        self._update_pending_preview(pt)

    def _snap_wall_start(self, pt: QPointF) -> QPointF:
        ep = self._endpoint_snap(pt)
        if ep is not None:
            return ep
        if self.grid_snap_enabled:
            g = self.grid_snap_ft
            return QPointF(round(pt.x() / g) * g, round(pt.y() / g) * g)
        return pt

    def _snap_wall_vertex(self, prev: QPointF, pt: QPointF) -> QPointF:
        ep = self._endpoint_snap(pt)
        if ep is not None:
            return ep
        dx = pt.x() - prev.x()
        dy = pt.y() - prev.y()
        dist = math.hypot(dx, dy)
        if dist == 0:
            return QPointF(prev)
        angle = math.degrees(math.atan2(dy, dx))
        snapped = snap_angle_deg(angle, _WALL_SNAP_MODE)
        if self.grid_snap_enabled:
            g = self.grid_snap_ft
            dist = max(g, round(dist / g) * g)
        rad = math.radians(snapped)
        return QPointF(prev.x() + dist * math.cos(rad), prev.y() + dist * math.sin(rad))

    def _endpoint_snap(self, pt: QPointF) -> Optional[QPointF]:
        """Snap to an existing wall endpoint within the 8 px tolerance."""
        if self._floor is None:
            return None
        tol = self.hit_tolerance_ft
        best: Optional[QPointF] = None
        best_d = tol
        for wall in self._floor.walls:
            if not wall.points_ft:
                continue
            for end in (wall.points_ft[0], wall.points_ft[-1]):
                d = math.hypot(pt.x() - end[0], pt.y() - end[1])
                if d <= best_d:
                    best_d = d
                    best = QPointF(end[0], end[1])
        return best

    # -- obstacles (drag rectangle)

    def _rect_preview(self, a: QPointF, b: QPointF) -> QRectF:
        return QRectF(min(a.x(), b.x()), min(a.y(), b.y()),
                     abs(b.x() - a.x()), abs(b.y() - a.y()))

    def _make_obstacle_preview(self, rect: QRectF) -> QGraphicsRectItem:
        """Scene item backing the in-progress obstacle rectangle preview."""
        item = self._scene.addRect(
            rect,
            QPen(QColor(100, 116, 139, 160), 1, Qt.PenStyle.DashLine),
            QBrush(_OBSTACLE_FILL),
        )
        return item

    def _commit_obstacle_drag(self, end_pt: QPointF) -> None:
        anchor = self._obstacle_anchor
        self._obstacle_anchor = None
        self._clear_preview()
        if self._floor is None or anchor is None:
            return
        rect = self._rect_preview(anchor, end_pt)
        if rect.width() <= 0 or rect.height() <= 0:
            self.status_message.emit("obstacle cancelled (empty rect)")
            return
        if self.grid_snap_enabled:
            g = self.grid_snap_ft
            rect = QRectF(round(rect.x() / g) * g, round(rect.y() / g) * g,
                         max(g, round(rect.width() / g) * g),
                         max(g, round(rect.height() / g) * g))
        ob = Obstacle(
            id=_next_entity_id("ob", self._floor.obstacles),
            type="other",
            x_ft=rect.center().x(),
            y_ft=rect.center().y(),
            width_ft=rect.width(),
            height_ft=rect.height(),
            rotation_deg=0.0,
            material_id=None,
            blocks_ap_placement=True,
        )
        self._push(EntityCommand(self, "obstacle", ob, "add"))

    # -- ceiling zones (click polygon)

    def _zone_click(self, pt: QPointF) -> None:
        if not self._pending_points:
            self._pending_kind = Tool.ZONE
        self._pending_points.append(pt)
        self._update_pending_preview(pt)

    # -- AP placement / drag / rotate

    def _place_ap(self, pt: QPointF) -> None:
        if self._floor is None:
            return
        d = self.ap_defaults or {}
        bands_cfg = d.get("bands") or {}
        bands: dict[str, Any] = {}
        for band in VALID_BANDS:
            bc = bands_cfg.get(band) or {}
            bands[band] = BandConfig(
                enabled=bool(bc.get("enabled", True)),
                antenna_id=str(bc.get("antenna_id", "")),
                channel=bc.get("channel", DEFAULT_CHANNEL[band]),
                width_mhz=int(bc.get("width_mhz", 20)),
            )
        ap = APRecord(
            id=_next_entity_id("ap", self._floor.aps),
            name=_ap_name_from_template(d, len(self._floor.aps) + 1),
            enabled=True,
            x_ft=pt.x(),
            y_ft=pt.y(),
            mounting_height_ft=float(
                d.get("mounting_height_ft", self._floor.default_ceiling_height_ft)),
            rotation_deg=0.0,
            pattern_plane="azimuth",
            bands=bands,
            tx_power_dbm=float(d.get("tx_power_dbm", 13.0)),
            spatial_streams=int(d.get("spatial_streams", 2)),
            guard_interval_us=800,
            est_phy_mbps=0.0,
            channel_source="manual",
        )
        self._push(EntityCommand(self, "ap", ap, "add"))

    def _commit_ap_drag(self) -> None:
        drag = self._ap_drag
        self._ap_drag = None
        if drag is None or self._floor is None:
            return
        ap, group, old = drag
        new = (float(group.pos().x()), float(group.pos().y()))
        old = (float(old[0]), float(old[1]))
        if old != new:
            self._push(APPositionCommand(ap, old, new))
            self._mark_tensor()

    def _update_ap_rotation_drag(self, pt: QPointF) -> None:
        """Live-update AP rotation while dragging the bore (aim) line.

        The angle is measured from the AP centre to the cursor in scene
        feet; scene +y is DOWN so the result matches the canvas bearing the
        bore line points toward. Updated live on ap.rotation_deg and the bore
        item is refreshed; the undoable command is pushed on release.
        """
        drag = self._ap_rotate_drag
        if drag is None or self._floor is None:
            return
        ap, _group, _start_rot, _start_pt = drag
        cx, cy = ap.x_ft, ap.y_ft
        angle = math.degrees(math.atan2(pt.y() - cy, pt.x() - cx)) % 360.0
        ap.rotation_deg = angle
        self._refresh_ap_items(ap)
        self.status_message.emit(f"AP {ap.id}: rotation {angle:.1f}°")

    def _commit_ap_rotation_drag(self) -> None:
        drag = self._ap_rotate_drag
        self._ap_rotate_drag = None
        if drag is None or self._floor is None:
            return
        ap, _group, start_rot, _start_pt = drag
        old_rot = start_rot % 360.0
        new_rot = ap.rotation_deg % 360.0
        # Normalise the shortest delta so a full 360 sweep isn't one command.
        delta = (new_rot - old_rot + 180.0) % 360.0 - 180.0
        if abs(delta) > 1e-6:
            self._push(APRotationCommand(ap, old_rot, new_rot))
            self._mark_tensor()
            self._refresh_ap_items(ap)
        self.status_message.emit(f"AP {ap.id}: rotation {new_rot:.1f}°")

    def _ap_at(self, pt: QPointF) -> Optional[APRecord]:
        """AP nearest the scene point, either by centre proximity or by a hit
        on its bore (rotation-handle) line. The bore extends 8 ft from the
        centre — beyond the ~2 ft centre tolerance — so a click on the bore
        line still resolves to its AP."""
        if self._floor is None:
            return None
        tol = max(self.hit_tolerance_ft, 2.0)
        for ap in self._floor.aps:
            if math.hypot(pt.x() - ap.x_ft, pt.y() - ap.y_ft) <= tol:
                return ap
        # Bore-line hits: the rotation handle reaches past the centre tolerance.
        for ap in self._floor.aps:
            if self._clicked_bore(pt, ap):
                return ap
        return None

    def _clicked_bore(self, scene_pt: QPointF, ap: APRecord) -> bool:
        """True if the scene click lands on the AP's bore (aim) line.

        The bore line is the AP's rotation handle: dragging it rotates the AP
        around its centre. Everything else on the AP (dot / label) drags to
        move instead. Clicks *on the marker dot* (within its radius) are
        treated as move-drags, not rotation-drags, so grabbing the AP by its
        dot still drags it. Hit-tested geometrically (scene-feet distance to
        the bore segment) because scene hit-testing collapses
        QGraphicsItemGroup children to the group itself.
        """
        if self._floor is None:
            return False
        cx, cy = ap.x_ft, ap.y_ft
        # Exclude the marker dot itself: grabbing the dot moves the AP;
        # only the bore line beyond the dot rotates it.
        r = self._ap_marker_radius_ft()
        if math.hypot(scene_pt.x() - cx, scene_pt.y() - cy) <= r:
            return False
        rad = math.radians(ap.rotation_deg)
        # Aim arrow: drawn _AP_BORE_LEN_PX on screen, so hit-test that length
        # converted to scene feet (it used to test a fixed 8 ft, which did not
        # match the drawn arrow at most zoom levels).
        scale = self._view_scale()
        bore_ft = _AP_BORE_LEN_PX / scale if scale > 0 else 8.0
        ex, ey = cx + bore_ft * math.cos(rad), cy + bore_ft * math.sin(rad)
        dx, dy = ex - cx, ey - cy
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq == 0:
            return False
        t = ((scene_pt.x() - cx) * dx + (scene_pt.y() - cy) * dy) / seg_len_sq
        t = max(0.0, min(1.0, t))
        closest_x = cx + t * dx
        closest_y = cy + t * dy
        dist = math.hypot(scene_pt.x() - closest_x, scene_pt.y() - closest_y)
        return dist <= self.hit_tolerance_ft

    def _selected_ap(self) -> Optional[APRecord]:
        if self._floor is None or self._selection is None:
            return None
        kind, ent_id = self._selection
        if kind != "ap":
            return None
        for ap in self._floor.aps:
            if ap.id == ent_id:
                return ap
        return None

    def _nudge_selected(self, kind: str, rec, key) -> None:
        """Move the selected entity by one nudge step (undoable).

        Ctrl+Left/Right/Up/Down shifts the entity by ``nudge_step_ft`` in the
        corresponding direction. Works for AP, obstacle, wall, and zone entities.
        """
        step = self.nudge_step_ft
        dx = dy = 0.0
        if key == Qt.Key.Key_Left:
            dx = -step
        elif key == Qt.Key.Key_Right:
            dx = step
        elif key == Qt.Key.Key_Up:
            dy = -step
        elif key == Qt.Key.Key_Down:
            dy = step
        else:
            return

        if kind == "ap":
            old = (rec.x_ft, rec.y_ft)
            new = (rec.x_ft + dx, rec.y_ft + dy)
            self._push(APPositionCommand(rec, old, new))
            self._refresh_ap_items(rec)
        elif kind == "obstacle":
            self._push(EntityPropertyCommand(
                self, kind, rec,
                {"x_ft": rec.x_ft + dx, "y_ft": rec.y_ft + dy}))
        elif kind == "wall":
            new_points = [[p[0] + dx, p[1] + dy] for p in rec.points_ft]
            self._push(EntityPropertyCommand(
                self, kind, rec, {"points_ft": new_points}))
        elif kind == "zone":
            new_poly = [[p[0] + dx, p[1] + dy] for p in rec.polygon_ft]
            self._push(EntityPropertyCommand(
                self, kind, rec, {"polygon_ft": new_poly}))
        else:
            return

        self._mark_tensor()
        self._after_property_edit(kind, rec)
        self.status_message.emit(
            f"moved {kind} {rec.id} ({dx:+.2f}, {dy:+.2f}) ft")

    def _adjust_wall_length(self, wall, key) -> None:
        """Lengthen or shorten a selected wall by one nudge step (undoable).

        ``+`` extends the last segment; ``-`` retracts it. The wall keeps its
        start point and heading — only the endpoint moves. The wall cannot
        shrink below 0.1 ft so it never collapses to a point.
        """
        pts = wall.points_ft
        if len(pts) < 2:
            return
        step = self.nudge_step_ft
        start = pts[-2]
        end = pts[-1]
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length <= 0:
            return
        ux, uy = dx / length, dy / length
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            new_end = (end[0] + ux * step, end[1] + uy * step)
        else:
            new_len = max(length - step, 0.1)
            new_end = (start[0] + ux * new_len, start[1] + uy * new_len)
        new_points = [list(p) for p in pts[:-1]] + [list(new_end)]
        self._push(EntityPropertyCommand(self, "wall", wall, {"points_ft": new_points}))
        self._mark_tensor()
        self._after_property_edit("wall", wall)
        self.status_message.emit(
            f"wall {wall.id} {length:.2f} -> {math.hypot(new_end[0]-start[0], new_end[1]-start[1]):.2f} ft")

    def _pan_layout(self, key) -> None:
        """Nudge the view (layout pan) when nothing is selected.

        Shifts the scroll bars by a fixed pixel step so the layout always
        moves visibly regardless of the feet-per-pixel calibration.
        """
        step_px = 20  # fixed pixel step for layout pan
        dx = dy = 0
        if key == Qt.Key.Key_Left:
            dx = -step_px
        elif key == Qt.Key.Key_Right:
            dx = step_px
        elif key == Qt.Key.Key_Up:
            dy = -step_px
        elif key == Qt.Key.Key_Down:
            dy = step_px
        else:
            return
        h = self.horizontalScrollBar()
        v = self.verticalScrollBar()
        h.setValue(h.value() + int(round(dx)))
        v.setValue(v.value() + int(round(dy)))

    # -- measure / ruler

    def _measure_click(self, pt: QPointF) -> None:
        if self._measure_first is None:
            self._measure_first = pt
            self._pending_kind = Tool.MEASURE
            self._pending_points = [pt]
            self.status_message.emit("measure: click second point")
        else:
            first = self._measure_first
            self._measure_first = None
            self._pending_kind = None
            self._pending_points = []
            self._clear_preview()
            dist = math.hypot(pt.x() - first.x(), pt.y() - first.y())
            self._commit_measurement(first, pt, dist)

    def _commit_measure_drag(self, release_pt: QPointF) -> None:
        """v1.5: MEASURE press-drag-release — the annotation commits on release.

        A pure click (release at the press point) keeps the anchor so the
        two-click path still works.
        """
        first = self._measure_first
        self._measure_first = None
        self._pending_kind = None
        self._pending_points = []
        self._clear_preview()
        if first is None or self._floor is None:
            return
        dist = math.hypot(release_pt.x() - first.x(), release_pt.y() - first.y())
        if dist <= 0:
            self._measure_first = first
            self._pending_kind = Tool.MEASURE
            self._pending_points = [first]
            self.status_message.emit("measure: click second point")
            return
        self._commit_measurement(first, release_pt, dist)

    def _commit_measurement(self, a: QPointF, b: QPointF, dist: float) -> None:
        """Shared commit for both MEASURE paths: annotation + signals."""
        self._add_measure_annotation(a, b, dist)
        self.measurement_changed.emit(dist)
        self.status_message.emit(f"measure: {dist:.2f} ft")

    def _add_measure_annotation(self, a: QPointF, b: QPointF, dist_ft: float) -> None:
        """Persistent dotted line + distance label ABOVE it (v1.5 goal §4.3).

        Annotations live until the floor is replaced (``set_floor`` clears
        them); they are view artifacts, not floor geometry — no dispatcher
        dirty, no undo entry.
        """
        line = self._scene.addLine(a.x(), a.y(), b.x(), b.y(), QPen(_MEASURE_PEN))
        line.setZValue(50)
        halo = QGraphicsPathItem()  # rounded pill (see _size_halo)
        halo.setBrush(QBrush(_HALO_FILL))
        halo.setPen(QPen(Qt.PenStyle.NoPen))
        halo.setZValue(50)
        label = QGraphicsSimpleTextItem(f"{dist_ft:.1f} ft")
        label.setFont(QFont("Sans", 9))
        label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        label.setZValue(51)
        self._scene.addItem(halo)
        halo.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self._scene.addItem(label)
        mid_x = (a.x() + b.x()) / 2.0
        mid_y = (a.y() + b.y()) / 2.0
        br = label.boundingRect()
        label.setPos(mid_x - br.width() / 2.0, mid_y - br.height() - 4.0)
        self._size_halo(halo, label)
        self._measure_annotations.extend((line, halo, label))

    # -- select / erase

    def _hit_entity(self, pt: QPointF) -> Optional[tuple[str, str]]:
        """Nearest entity within the 8 px hit tolerance: (kind, id) or None."""
        if self._floor is None:
            return None
        tol = self.hit_tolerance_ft
        best: Optional[tuple[str, str]] = None
        best_d = tol
        for wall in self._floor.walls:
            pts = wall.points_ft
            for i in range(len(pts) - 1):
                d = hit_test_distance(pts[i][0], pts[i][1],
                                      pts[i + 1][0], pts[i + 1][1], pt.x(), pt.y())
                if d < best_d:
                    best_d = d
                    best = ("wall", wall.id)
        for ob in self._floor.obstacles:
            if self._point_in_obstacle(pt, ob):
                best = ("obstacle", ob.id)
                best_d = 0.0
                break
        for zone in self._floor.ceiling_zones:
            if point_in_polygon(pt.x(), pt.y(), zone.polygon_ft):
                best = ("zone", zone.id)
                break
        for ap in self._floor.aps:
            d = math.hypot(pt.x() - ap.x_ft, pt.y() - ap.y_ft)
            if d <= max(tol, 1.0) and d < best_d + 1e-9:
                best_d = min(best_d, d)
                best = ("ap", ap.id)
        # Bore-line hits: the rotation handle reaches past the centre tolerance.
        for ap in self._floor.aps:
            if self._clicked_bore(pt, ap):
                best = ("ap", ap.id)
                break
        return best

    @staticmethod
    def _point_in_obstacle(pt: QPointF, ob: Obstacle) -> bool:
        if ob.width_ft <= 0 or ob.height_ft <= 0:
            return False
        dx, dy = pt.x() - ob.x_ft, pt.y() - ob.y_ft
        if ob.rotation_deg:
            rad = math.radians(ob.rotation_deg)
            c, s = math.cos(rad), math.sin(rad)
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
        else:
            lx, ly = dx, dy
        return abs(lx) <= ob.width_ft / 2.0 and abs(ly) <= ob.height_ft / 2.0

    def _remove_entity(self, kind: str, ent_id: str) -> None:
        if self._floor is None:
            return
        record = self._find_entity(kind, ent_id)
        if record is None:
            return
        self._push(EntityCommand(self, kind, record, "remove"))
        if self._selection and self._selection[1] == ent_id:
            self._set_selection(None)

    def _find_entity(self, kind: str, ent_id: str):
        floor = self._floor
        if floor is None:
            return None
        lists = {"wall": floor.walls, "obstacle": floor.obstacles,
                 "zone": floor.ceiling_zones, "ap": floor.aps}
        for rec in lists.get(kind, []):
            if rec.id == ent_id:
                return rec
        return None

    def _apply_entity_mutation(self, kind: str, record, action: str) -> None:
        """Add/remove one entity in the floor model + scene (undo-safe)."""
        if self._floor is None:
            return
        floor = self._floor
        lists = {"wall": floor.walls, "obstacle": floor.obstacles,
                 "zone": floor.ceiling_zones, "ap": floor.aps}
        lst = lists[kind]
        if action == "add":
            if any(r.id == record.id for r in lst):
                return
            lst.append(record)
            self._attach_entity(kind, record, add=True)
        else:
            lst[:] = [r for r in lst if r.id != record.id]
            self._detach_entity(kind, record)
        self._mark_tensor()
        # v1.5: keep the AP dock table (and any other listener) in sync on
        # every add/remove — including undo/redo of those mutations.
        self.entities_changed.emit()

    def _after_property_edit(self, kind: str, record) -> None:
        """Scene refresh + ``entities_changed`` after a property edit (v1.5).

        Refreshes the scene item for the edited entity so that moved walls,
        obstacles, and zones actually move on canvas — not just in the data
        model.
        """
        if kind == "ap":
            self._refresh_ap_items(record)
        elif kind == "wall":
            self._refresh_wall_item(record)
        elif kind == "obstacle":
            self._refresh_obstacle_item(record)
        elif kind == "zone":
            self._refresh_zone_item(record)
        self.entities_changed.emit()

    def _refresh_wall_item(self, wall) -> None:
        """Rebuild the wall scene path from updated ``points_ft``."""
        items = self._items.get(wall.id)
        if not items:
            return
        from PyQt6.QtGui import QPainterPath
        path = QPainterPath()
        pts = wall.points_ft
        if pts:
            path.moveTo(pts[0][0], pts[0][1])
            for p in pts[1:]:
                path.lineTo(p[0], p[1])
        items[0].setPath(path)

    def _refresh_obstacle_item(self, ob) -> None:
        """Reposition the obstacle scene item from updated ``x_ft``/``y_ft``."""
        items = self._items.get(ob.id)
        if not items:
            return
        items[0].setPos(ob.x_ft, ob.y_ft)
        items[0].setRotation(ob.rotation_deg)

    def _refresh_zone_item(self, zone) -> None:
        """Rebuild the zone scene polygon from updated ``polygon_ft``."""
        items = self._items.get(zone.id)
        if not items:
            return
        from PyQt6.QtGui import QPolygonF
        polygon = QPolygonF([QPointF(x, y) for x, y in zone.polygon_ft])
        items[0].setPolygon(polygon)

    def show_entity_properties(self, kind: str, ent_id: str) -> None:
        """Open the non-modal property editor for one entity (v1.5 goal §4).

        Edits apply through :class:`EntityPropertyCommand` (undoable, dirty
        routing per :data:`_RF_DIRTY_FIELDS`). The dialog is kept alive until
        closed.
        """
        record = self._find_entity(kind, ent_id)
        if record is None:
            return
        builders = {
            "wall": _WallPropsDialog,
            "obstacle": _ObstaclePropsDialog,
            "zone": _ZonePropsDialog,
            "ap": _APPropsDialog,
        }
        builder = builders.get(kind)
        if builder is None:
            return
        dlg = builder(self, record, self.window())
        dlg.show()
        self._property_dialogs.append(dlg)
        dlg.finished.connect(lambda _r=0: self._forget_props_dialog(dlg))

    def _forget_props_dialog(self, dlg: QDialog) -> None:
        if dlg in self._property_dialogs:
            self._property_dialogs.remove(dlg)

    def _rescale_ap_markers(self) -> None:
        """Keep the ~6 px AP dot ~6 px when the calibration changes (v1.5)."""
        r = self._ap_marker_radius_ft()
        for ent_id, stroke in self._stroke_item.items():
            if self._stroke_kind.get(ent_id) != "ap":
                continue
            items = self._items.get(ent_id)
            if not items:
                continue
            marker = items[1]
            marker.prepareGeometryChange()
            marker.setRect(-r, -r, 2.0 * r, 2.0 * r)
            self._position_ap_label(items[4], r)
            self._size_halo(items[3], items[4])

    # ------------------------------------------------------------- scene items

    def _attach_entity(self, kind: str, record, add: bool) -> None:
        if add:
            items = self._make_items_for(kind, record)
            self._items[record.id] = items
            # v1.5: track the primary stroke item + its base pen so selection
            # highlighting never touches the AP label halo (NoPen) or bore.
            self._stroke_item[record.id] = items[1] if kind == "ap" else items[0]
            self._stroke_kind[record.id] = kind
            self._base_pen[record.id] = (
                _AP_MARKER_PEN if kind == "ap"
                else _WALL_PEN if kind == "wall"
                else _ENTITY_PEN
            )
            layer = {"wall": "walls", "obstacle": "walls", "zone": "ceiling_zones",
                     "ap": "ap_labels"}[kind]
            for item in items:
                self._register_layer_item(layer, item)
            self._apply_selection_highlight()
        else:
            self._detach_entity(kind, record)

    def _detach_entity(self, kind: str, record) -> None:
        items = self._items.pop(record.id, None)
        self._stroke_item.pop(record.id, None)
        self._stroke_kind.pop(record.id, None)
        self._base_pen.pop(record.id, None)
        if not items:
            return
        layer = {"wall": "walls", "obstacle": "walls", "zone": "ceiling_zones",
                 "ap": "ap_labels"}[kind]
        for item in items:
            if item in self._layer_items[layer]:
                self._layer_items[layer].remove(item)
            self._scene.removeItem(item)

    def _make_items_for(self, kind: str, record):
        if kind == "wall":
            return [self._make_wall_item(record)]
        if kind == "obstacle":
            return [self._make_obstacle_item(record)]
        if kind == "zone":
            return [self._make_zone_item(record)]
        if kind == "ap":
            return self._make_ap_items(record)
        raise ValueError(f"unknown entity kind {kind!r}")

    def _make_wall_item(self, wall: Wall) -> QGraphicsPathItem:
        from PyQt6.QtGui import QPainterPath

        path = QPainterPath()
        pts = wall.points_ft
        if pts:
            path.moveTo(pts[0][0], pts[0][1])
            for p in pts[1:]:
                path.lineTo(p[0], p[1])
        item = self._scene.addPath(path, QPen(_WALL_PEN))
        item.setZValue(10)
        return item

    def _make_obstacle_item(self, ob: Obstacle) -> QGraphicsRectItem:
        item = self._scene.addRect(
            QRectF(-ob.width_ft / 2.0, -ob.height_ft / 2.0,
                  ob.width_ft, ob.height_ft),
            QPen(_ENTITY_PEN), QBrush(_OBSTACLE_FILL),
        )
        item.setPos(ob.x_ft, ob.y_ft)
        item.setRotation(ob.rotation_deg)
        item.setZValue(5)
        return item

    def _make_zone_item(self, zone: CeilingZone) -> QGraphicsPolygonItem:
        from PyQt6.QtGui import QPolygonF

        polygon = QPolygonF([QPointF(x, y) for x, y in zone.polygon_ft])
        item = self._scene.addPolygon(polygon, QPen(_ENTITY_PEN),
                                      QBrush(_ZONE_FILL))
        item.setZValue(1)
        return item

    def _ap_marker_radius_ft(self) -> float:
        """AP dot radius in scene feet: screen-constant at every zoom / calibration.

        The old ``3 * fpp`` form made the dot scale with the px->ft calibration
        (a dense calibration ballooned it; the user reported "the AP was very
        large"). Radius is ``_AP_MARKER_RADIUS_PX / view_scale`` scene feet so
        the on-screen diameter stays fixed (~8 px) at every zoom level and
        every calibration. Re-applied on calibration changes AND view-scale
        changes (wheel zoom, fit, reset).
        """
        scale = self._view_scale()
        return _AP_MARKER_RADIUS_PX / scale if scale > 0 else _AP_MARKER_RADIUS_PX

    def _view_scale(self) -> float:
        """Current view magnification (px per scene foot), >= epsilon."""
        scale = self.transform().m11()
        return scale if scale > 0 else 1.0

    def _position_ap_label(self, label: QGraphicsSimpleTextItem, r_ft: float,
                            gap_px: float = _AP_LABEL_GAP_PX) -> None:
        """Center the AP name just above the marker dot, screen-constant.

        Every offset is converted from screen pixels to scene feet via the
        current view scale, so the label keeps a fixed pixel gap above the
        dot at any zoom level and after any recalibration. Previously the
        label's pixel height was added directly to scene-feet values, which
        made the label drift away from the dot once the calibration or zoom
        moved away from a 1:1 transform.
        """
        scale = self._view_scale()
        if scale <= 0:
            scale = 1.0
        br = label.boundingRect()
        gap_ft = gap_px / scale
        text_h_ft = br.height() / scale
        label.setPos(-br.width() / (2.0 * scale), -(r_ft + gap_ft + text_h_ft))

    def _make_ap_items(self, ap: APRecord) -> list[QGraphicsItem]:
        """AP marker: ``[group, badge, bore, halo, label]``.

        * badge — QGraphicsEllipseItem sized in scene feet so it stays
          ``_AP_MARKER_RADIUS_PX`` on screen (the selection/rescale code and
          tests address it); gradient fill, white rim, and two screen-space
          children: a drop shadow behind it and a white Wi-Fi glyph on top.
        * bore — aim arrow (line + arrowhead child), screen-space, rotated to
          ``rotation_deg``; it doubles as the rotate handle.
        * halo / label — the AP name on a rounded white pill above the badge.
        """
        group = QGraphicsItemGroup()
        r = self._ap_marker_radius_ft()
        ignore = QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations
        marker = QGraphicsEllipseItem(-r, -r, 2.0 * r, 2.0 * r)
        marker.setPen(_AP_MARKER_PEN)
        rpx = _AP_MARKER_RADIUS_PX
        shadow = QGraphicsEllipseItem(-rpx - 0.5, -rpx + 1.0, 2 * rpx + 1, 2 * rpx + 1, marker)
        shadow.setFlag(ignore, True)
        shadow.setFlag(QGraphicsItem.GraphicsItemFlag.ItemStacksBehindParent, True)
        shadow.setBrush(QBrush(QColor(15, 23, 42, 80)))
        shadow.setPen(QPen(Qt.PenStyle.NoPen))
        glyph = QGraphicsPathItem(self._ap_glyph_path(), marker)
        glyph.setFlag(ignore, True)
        glyph_pen = QPen(QColor(255, 255, 255), 1.7)
        glyph_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        glyph_pen.setCosmetic(True)
        glyph.setPen(glyph_pen)
        glyph.setBrush(QBrush(QColor(255, 255, 255)))
        self._style_ap_badge(marker, ap)

        # Aim arrow: starts just outside the badge so it never covers it.
        bore = QGraphicsLineItem(rpx + 2.0, 0, _AP_BORE_LEN_PX - 5.0, 0)
        bore_pen = QPen(_AP_BORE_COLOR, 2.2)
        bore_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        bore_pen.setCosmetic(True)  # pen() returns a copy, so set on the pen before assigning
        bore.setPen(bore_pen)
        head = QGraphicsPolygonItem(QPolygonF([
            QPointF(_AP_BORE_LEN_PX, 0), QPointF(_AP_BORE_LEN_PX - 7.0, -4.0),
            QPointF(_AP_BORE_LEN_PX - 7.0, 4.0)]), bore)
        head.setBrush(QBrush(_AP_BORE_COLOR))
        head.setPen(QPen(Qt.PenStyle.NoPen))
        bore.setRotation(ap.rotation_deg)
        bore.setFlag(ignore, True)
        self._style_ap_bore(bore, ap)

        halo = QGraphicsPathItem()
        halo.setBrush(QBrush(_HALO_FILL))
        halo_pen = QPen(QColor(203, 213, 225), 1)
        halo_pen.setCosmetic(True)
        halo.setPen(halo_pen)
        halo.setFlag(ignore, True)
        label = QGraphicsSimpleTextItem(ap.name or ap.id)
        font = QFont("Sans", 9)
        font.setBold(True)
        label.setFont(font)
        label.setBrush(QBrush(_AP_LABEL_COLOR))
        label.setFlag(ignore, True)
        self._position_ap_label(label, r)
        group.addToGroup(marker)
        group.addToGroup(bore)
        group.addToGroup(halo)
        group.addToGroup(label)
        group.setPos(ap.x_ft, ap.y_ft)
        group.setZValue(20)
        self._scene.addItem(group)
        self._size_halo(halo, label)
        return [group, marker, bore, halo, label]

    @staticmethod
    def _ap_glyph_path() -> QPainterPath:
        """White Wi-Fi glyph in screen px, centred in the badge."""
        path = QPainterPath()
        cx, cy = 0.0, 3.2
        for radius in (3.4, 6.2):
            rect = QRectF(cx - radius, cy - radius, 2 * radius, 2 * radius)
            path.arcMoveTo(rect, 45)
            path.arcTo(rect, 45, 90)
        path.addEllipse(QPointF(cx, cy), 1.25, 1.25)
        return path

    @staticmethod
    def _style_ap_bore(bore: QGraphicsLineItem, ap: APRecord) -> None:
        """Aim arrow colour follows the badge: blue, or slate when disabled."""
        color = _AP_BORE_COLOR if ap.enabled else _AP_FILL_OFF[1]
        pen = bore.pen()
        pen.setColor(color)
        bore.setPen(pen)
        for child in bore.childItems():
            if isinstance(child, QGraphicsPolygonItem):
                child.setBrush(QBrush(color))

    @staticmethod
    def _style_ap_badge(marker: QGraphicsEllipseItem, ap: APRecord) -> None:
        """Blue gradient badge; slate when the AP is disabled."""
        light, dark = _AP_FILL if ap.enabled else _AP_FILL_OFF
        grad = QRadialGradient(QPointF(0.35, 0.3), 0.85)
        grad.setCoordinateMode(QRadialGradient.CoordinateMode.ObjectBoundingMode)
        grad.setColorAt(0.0, light)
        grad.setColorAt(1.0, dark)
        marker.setBrush(QBrush(grad))

    @staticmethod
    def _size_halo(halo, label: QGraphicsSimpleTextItem) -> None:
        """Rounded pill behind the AP name (screen px)."""
        rect = label.boundingRect().adjusted(-6, -2, 6, 2)
        path = QPainterPath()
        path.addRoundedRect(rect, rect.height() / 2.0, rect.height() / 2.0)
        halo.setPath(path)
        halo.setPos(label.pos())

    def _refresh_ap_items(self, ap: APRecord) -> None:
        items = self._items.get(ap.id)
        if not items:
            return
        group = items[0]
        group.setPos(ap.x_ft, ap.y_ft)
        items[1].setRotation(0)  # marker ellipse: rotation-invariant
        self._style_ap_badge(items[1], ap)  # enabled -> blue, disabled -> slate
        self._style_ap_bore(items[2], ap)
        items[2].setRotation(ap.rotation_deg)  # bore line
        # v1.5: keep the name label in sync after property edits (goal §4).
        label = items[4]
        text = ap.name or ap.id
        if label.text() != text:
            label.setText(text)
            self._position_ap_label(label, items[1].rect().height() / 2.0)
            self._size_halo(items[3], label)
        # keep the label upright: rotate halo/label compensation not needed since
        # only the bore line carries rotation

    def _register_layer_item(self, layer: str, item: QGraphicsItem) -> None:
        self._layer_items[layer].append(item)
        visible = True
        if self._floor is not None:
            visible = bool(self._floor.view_state.layer_visibility.get(layer, True))
        item.setVisible(visible)

    def _apply_stored_layer_visibility(self) -> None:
        if self._floor is None:
            return
        for layer, visible in self._floor.view_state.layer_visibility.items():
            if layer in self._layer_items:
                self.set_layer_visible(layer, bool(visible))

    # ---------------------------------------------------------- layer toggles

    def set_layer_visible(self, layer: str, visible: bool) -> None:
        """Toggle QGraphicsItem visibility ONLY (spec §7): never mutates stored
        geometry and never touches the RF dispatcher."""
        if layer not in self._layer_items:
            raise KeyError(f"unknown layer {layer!r}; expected one of {LAYERS}")
        for item in self._layer_items[layer]:
            item.setVisible(visible)
        if self._floor is not None:
            self._floor.view_state.layer_visibility[layer] = bool(visible)

    def layer_visible(self, layer: str) -> bool:
        if self._floor is None:
            return True
        return bool(self._floor.view_state.layer_visibility.get(layer, True))

    # ------------------------------------------------------------ band filter

    def set_band_visible(self, band: str, visible: bool) -> None:
        """Include/exclude one band's radios from the Signal and CCI layers.

        Display-only like the layer checkboxes: re-renders the cached tensors
        and NEVER touches the RF dispatcher. Persisted per floor in
        ``view_state.layer_visibility[band_layer_key(band)]``.
        """
        if band not in VALID_BANDS:
            raise KeyError(f"unknown band {band!r}; expected one of {VALID_BANDS}")
        self._band_visible[band] = bool(visible)
        if self._floor is not None:
            self._floor.view_state.layer_visibility[band_layer_key(band)] = bool(visible)
        if self._heatmap_tensor is not None:
            self.render_heatmap(self._heatmap_tensor,
                                radio_bands=self._heatmap_radio_bands)
        if self._cci_by_band is not None:
            self.render_cci(dict(self._cci_by_band))

    def band_visible(self, band: str) -> bool:
        return bool(self._band_visible.get(band, True))

    def visible_bands(self) -> tuple[str, ...]:
        return tuple(b for b in VALID_BANDS if self._band_visible.get(b, True))

    # -------------------------------------------------------------- selection

    def _apply_selection_highlight(self) -> None:
        """v1.5: highlight ONLY the primary stroke item per entity (walls use
        the teal pen as their base; obstacles/zones slate; AP markers blue).
        The AP label halo keeps NoPen — no more boxy halo outlines."""
        sel = self._selection
        for ent_id, stroke in self._stroke_item.items():
            selected = sel is not None and sel[1] == ent_id
            stroke.setPen(_HIGHLIGHT_PEN if selected
                          else self._base_pen.get(ent_id, _ENTITY_PEN))

    def _set_selection(self, sel: Optional[tuple[str, str]]) -> None:
        """Set the selection, re-highlight, and notify listeners (v1.5).

        Grabs canvas focus when an entity is selected so that Ctrl+arrow
        nudges reach this widget's keyPressEvent.
        """
        self._selection = sel
        self._apply_selection_highlight()
        self.selection_changed.emit(sel)
        if sel is not None:
            # Selected entity: grab focus so Ctrl+arrow nudges reach
            # this widget's keyPressEvent.
            self.setFocus()

    @property
    def selection(self) -> Optional[tuple[str, str]]:
        return self._selection

    # --------------------------------------------------------------- previews

    def _update_preview(self, item: Optional[QGraphicsItem]) -> None:
        self._clear_preview()
        if item is not None:
            self._preview_item = item
            item.setZValue(50)

    def _clear_preview(self) -> None:
        if self._preview_item is not None:
            self._scene.removeItem(self._preview_item)
            self._preview_item = None

    def _update_pending_preview(self, cursor: QPointF) -> None:
        self._clear_preview()
        if not self._pending_points:
            return
        pts = list(self._pending_points)
        if self._pending_kind == Tool.WALL and len(pts) >= 1:
            pts.append(cursor)
            item = self._scene.addPath(
                self._path_from(pts), QPen(QColor(100, 116, 139, 160), 1,
                                           Qt.PenStyle.DashLine))
        elif self._pending_kind == Tool.ZONE and len(pts) >= 2:
            from PyQt6.QtGui import QPolygonF

            pts.append(cursor)
            item = self._scene.addPolygon(
                QPolygonF(pts), QPen(QColor(100, 116, 139, 160), 1,
                                     Qt.PenStyle.DashLine))
        elif self._pending_kind == Tool.MEASURE and len(pts) >= 1:
            pts.append(cursor)
            item = self._scene.addLine(pts[0].x(), pts[0].y(), pts[1].x(), pts[1].y(),
                                       QPen(QColor(15, 118, 110), 1, Qt.PenStyle.DashLine))
        else:
            return
        item.setZValue(50)
        self._preview_item = item

    @staticmethod
    def _path_from(pts: list[QPointF]):
        from PyQt6.QtGui import QPainterPath

        path = QPainterPath()
        if pts:
            path.moveTo(pts[0].x(), pts[0].y())
            for p in pts[1:]:
                path.lineTo(p.x(), p.y())
        return path

    def _cancel_pending(self) -> None:
        self._pending_points = []
        self._pending_kind = None
        self._calib_first_vp = None
        self._obstacle_anchor = None
        self._ap_drag = None
        self._ap_rotate_drag = None
        self._measure_first = None
        self._clear_preview()

    def _commit_pending(self) -> None:
        """Finish the in-progress wall/zone polyline (double-click / Enter)."""
        if self._pending_kind == Tool.WALL and len(self._pending_points) >= 2:
            pts = [[p.x(), p.y()] for p in self._pending_points]
            self._pending_points = []
            self._pending_kind = None
            self._clear_preview()
            if self._floor is None:
                return
            wall = Wall(
                id=_next_entity_id("w", self._floor.walls),
                points_ft=pts,
                material_id="drywall",
                snap=_WALL_SNAP_MODE,
            )
            self._push(EntityCommand(self, "wall", wall, "add"))
        elif self._pending_kind == Tool.ZONE and len(self._pending_points) >= 3:
            pts = [[p.x(), p.y()] for p in self._pending_points]
            self._pending_points = []
            self._pending_kind = None
            self._clear_preview()
            if self._floor is None:
                return
            zone = CeilingZone(
                id=_next_entity_id("cz", self._floor.ceiling_zones),
                polygon_ft=pts,
                ceiling_height_ft=self._floor.default_ceiling_height_ft,
                z_order=len(self._floor.ceiling_zones),
            )
            self._push(EntityCommand(self, "zone", zone, "add"))
        else:
            self._cancel_pending()

    def _push(self, command: QUndoCommand) -> None:
        if self.undo_stack is not None:
            self.undo_stack.push(command)
        else:
            command.redo()

    # ---------------------------------------------------------------- heatmap

    def render_heatmap(self, tensor: np.ndarray,
                       min_rssi_dbm: Optional[float] = None,
                       radio_bands: Optional[list[str]] = None) -> None:
        """Render a (grid_y, grid_x, num_radios) RSSI tensor as the heatmap layer.

        Readability (spec §6 + v1.5 goal §5.4, user request 2026-12-28):
        strong signal (>= ``min_rssi_dbm`` cutoff) -> green, mid (weak floor
        -90 .. cutoff) -> orange, weak (<= -90) -> red, with ~15% alpha.
        The display-only signal-strength mask hides cells outside
        ``[mask_min_dbm, mask_max_dbm]`` WITHOUT touching the RF dispatcher.
        The tensor is stored so :meth:`set_signal_mask` can re-render it.

        Multi-band: ``radio_bands`` names the band of each radio slice
        (defaults to :func:`radio_bands` of the current floor when its length
        matches). Each cell shows the strongest RSSI over slices on VISIBLE
        bands only; with every band filtered out the layer renders empty.
        """
        for item in list(self._layer_items["heatmap"]):
            self._scene.removeItem(item)
        self._layer_items["heatmap"].clear()
        self._heatmap_bytes = None
        self._heatmap_tensor = None
        self._heatmap_radio_bands = None
        if tensor is None or tensor.ndim != 3 or tensor.size == 0:
            return
        self._heatmap_tensor = tensor  # kept for display-mask re-render
        if radio_bands is None:
            radio_bands = radio_bands_of(self._floor)
        if len(radio_bands) != tensor.shape[2]:
            # Band of each slice unknown (stale/foreign tensor): render
            # unfiltered rather than raise inside a Qt slot.
            radio_bands = None
        self._heatmap_radio_bands = list(radio_bands) if radio_bands is not None else None
        if radio_bands is not None:
            keep = [k for k, b in enumerate(radio_bands) if self.band_visible(b)]
            if not keep:
                return  # every band filtered out: nothing to draw
            if len(keep) != tensor.shape[2]:
                tensor = tensor[:, :, keep]
        weak_floor = -90.0  # RSSI at/under this is "diminishing" -> red
        per_cell = tensor.max(axis=2)  # (grid_y, grid_x)
        gy, gx = per_cell.shape
        arr = np.empty((gy, gx, 4), dtype=np.uint8)  # BGRA rows
        # Colormap (user request 2026-12-28): distinct shade per 10 dBm step
        # within red (weak), orange (mid), green (strong). 10 dBm = 10x less
        # signal, so each step is an order of magnitude.
        step = np.floor((per_cell - weak_floor) / 10.0).astype(int)
        step = np.clip(step, 0, len(_STEP_COLORS) - 1)
        ramp = _STEP_COLORS_ARR[step]  # (gy, gx, 3) RGB
        # v1.5 display-only mask: hide cells outside [mask_min, mask_max].
        hidden = (per_cell < self.mask_min_dbm) | (per_cell > self.mask_max_dbm)
        arr[..., 0] = ramp[..., 2]  # B
        arr[..., 1] = ramp[..., 1]  # G
        arr[..., 2] = ramp[..., 0]  # R
        arr[..., 3] = np.where(hidden, 0, _HEATMAP_ALPHA)
        self._heatmap_bytes = arr.tobytes()  # per-cell colours: the contract
        # Display image: smooth bands + contour lines, multiply-blended.
        disp, f = _heatmap_display_image(per_cell, self.mask_min_dbm, self.mask_max_dbm)
        dh, dw = disp.shape[:2]
        self._heatmap_display = disp  # keep the buffer alive for the QImage
        image = QImage(disp.data, dw, dh, 4 * dw, QImage.Format.Format_ARGB32)
        pixmap = QPixmap.fromImage(image.copy())
        item = _MultiplyPixmapItem(pixmap)
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(item)
        extent = self._scene.sceneRect()
        item.setPos(extent.topLeft())
        # QGraphicsItem.setScale is uniform-only; use a QTransform for the
        # (possibly anisotropic) image->extent mapping.
        item.setTransform(
            QTransform.fromScale(extent.width() / dw, extent.height() / dh)
        )
        item.setZValue(0.5)  # above floor_image (Z=0), below zones (Z=1)
        self._register_layer_item("heatmap", item)

    def set_signal_mask(self, min_dbm: float, max_dbm: float) -> None:
        """Display-only signal-strength window (v1.5 goal §5.4).

        Hides cells whose predicted RSSI falls outside ``[min_dbm, max_dbm]``
        by re-rendering the LAST computed tensor. NEVER marks the dispatcher
        dirty — masking is view state, like the layer checkboxes (goal §8):
        moving the sliders triggers no RF recompute.
        """
        self.mask_min_dbm = float(min_dbm)
        self.mask_max_dbm = float(max_dbm)
        if self._heatmap_tensor is not None:
            self.render_heatmap(self._heatmap_tensor,
                                radio_bands=self._heatmap_radio_bands)

    def render_cci(self, cci: Any) -> None:
        """Render CCI scores as their own layer (v1.5).

        ``cci`` is either a (grid_y, grid_x) score tensor (all bands, not
        band-filterable) or a ``{band: (grid_y, grid_x)}`` mapping as built by
        ``compute_cci(..., bands=(band,))``; the layer then shows the sum over
        VISIBLE bands (exact, since cross-band overlap is 0).

        Blues -> violets with intensity; score-0 cells are transparent. The
        signal-strength mask does NOT apply here (CCI scores are not dBm —
        documented choice). Visibility toggles never dirty the dispatcher.
        """
        for item in list(self._layer_items["cci"]):
            self._scene.removeItem(item)
        self._layer_items["cci"].clear()
        self._cci_tensor = None
        self._cci_by_band = None
        if isinstance(cci, dict):
            self._cci_by_band = dict(cci)
            parts = [t for b, t in cci.items()
                     if t is not None and (b is None or self.band_visible(b))]
            shapes = [t for t in cci.values() if t is not None and t.ndim == 2]
            if not shapes:
                return
            tensor2d = (np.sum(parts, axis=0, dtype=np.float32) if parts
                        else np.zeros_like(shapes[0]))
        else:
            tensor2d = cci
            if tensor2d is not None:
                self._cci_by_band = {None: tensor2d}
        if tensor2d is None or tensor2d.ndim != 2 or tensor2d.size == 0:
            return
        self._cci_tensor = tensor2d
        score = tensor2d
        gy, gx = score.shape
        mx = float(score.max())
        t = np.clip(score / mx, 0.0, 1.0) if mx > 0 else np.zeros_like(score)
        rgb = _CCI_LOW + (_CCI_HIGH - _CCI_LOW) * t[..., None]
        nonzero = score > 0
        arr = np.empty((gy, gx, 4), dtype=np.uint8)  # BGRA rows
        arr[..., 0] = np.where(nonzero, rgb[..., 2], 0)  # B
        arr[..., 1] = np.where(nonzero, rgb[..., 1], 0)  # G
        arr[..., 2] = np.where(nonzero, rgb[..., 0], 0)  # R
        arr[..., 3] = np.where(nonzero, _CCI_ALPHA, 0)
        image = QImage(arr.tobytes(), gx, gy, QImage.Format.Format_ARGB32)
        pixmap = QPixmap.fromImage(image)
        item = self._scene.addPixmap(pixmap)
        extent = self._scene.sceneRect()
        item.setPos(extent.topLeft())
        item.setTransform(
            QTransform.fromScale(extent.width() / gx, extent.height() / gy)
        )
        item.setZValue(0.5)  # above floor_image (Z=0), below zones (Z=1)
        self._register_layer_item("cci", item)

    # ------------------------------------------------------ v1.7 measured

    def set_measured_points(self, points: list[dict], mode: str = "rssi") -> None:
        """Render survey points as the "Measured" layer (view-state only).

        ``points``: dicts with ``x_ft``, ``y_ft``, ``rssi_dbm`` and optional
        ``residual_db`` / ``label``. ``mode`` "rssi" colours by the stepped
        heatmap RSSI ramp; "residual" by the PuOr residual ramp (points with
        no residual — excluded/unmapped — render hollow grey). Never touches
        the RF dispatcher.
        """
        if mode not in ("rssi", "residual"):
            raise ValueError(f"mode must be 'rssi' or 'residual', got {mode!r}")
        for item in list(self._layer_items["measured"]):
            self._scene.removeItem(item)
        self._layer_items["measured"].clear()
        self._measured_points = [dict(p) for p in points]
        self._measured_mode = mode
        r = _MEASURED_PX / 2.0
        for p in self._measured_points:
            item = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            pen = QPen(QColor(30, 41, 59), 1)
            pen.setCosmetic(True)
            item.setPen(pen)
            res = p.get("residual_db")
            if mode == "residual" and res is None:
                item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                pen.setColor(QColor(100, 116, 139))
                item.setPen(pen)
            elif mode == "residual":
                item.setBrush(QBrush(QColor(*residual_color(res))))
            else:
                item.setBrush(QBrush(self._rssi_color(float(p["rssi_dbm"]))))
            tip = [p.get("label") or "", f"measured {float(p['rssi_dbm']):.1f} dBm"]
            if p.get("predicted_dbm") is not None:
                tip.append(f"predicted {float(p['predicted_dbm']):.1f} dBm")
            if res is not None:
                tip.append(f"residual {res:+.1f} dB")
            item.setToolTip("\n".join(t for t in tip if t))
            item.setPos(float(p["x_ft"]), float(p["y_ft"]))
            item.setZValue(15)  # above heatmap/CCI (0.5) and entities; below APs (20)
            self._scene.addItem(item)
            self._register_layer_item("measured", item)

    def measured_points(self) -> list[dict]:
        return [dict(p) for p in getattr(self, "_measured_points", [])]

    def clear_heatmap(self) -> None:
        for item in list(self._layer_items["heatmap"]):
            self._scene.removeItem(item)
        self._layer_items["heatmap"].clear()
        self._heatmap_bytes = None
        self._heatmap_tensor = None


# ------------------------------------------------------- v1.5 property dialogs
# Non-modal editors for right-click "Properties…" (goal §4). Every edit
# applies through EntityPropertyCommand (undoable); the canvas owns their
# lifetime via _property_dialogs. Field order matches the goal §4 table.


#: Extra stylesheet for property dialogs (on top of ui_style.PANEL_QSS).
_DIALOG_QSS = """
QDialog#props_dialog, QDialog#snapshot_dialog { background: #f8fafc; }
QWidget#props_body { background: transparent; }
QDialog#props_dialog QScrollArea { background: transparent; border: none; }
QLabel { color: #334155; }
QLabel[role="dialogTitle"] { color: #0f172a; font-size: 13pt; font-weight: 700; }
QLabel#dialog_icon_tile { background: #ccfbf1; border-radius: 10px; }
QListWidget#prop_material_list {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px;
}
QListWidget#prop_material_list::item {
    padding: 5px 8px; border-bottom: 1px solid #f1f5f9; color: #0f172a;
}
QListWidget#prop_material_list::item:selected {
    background: #ccfbf1; color: #0f172a; border-left: 3px solid #0f766e;
}
QListWidget#prop_material_list::item:hover { background: #f0fdfa; }
"""


def _dialog_header(parent: QWidget, title: str, subtitle: str, icon: str) -> QHBoxLayout:
    """Icon tile + title + one-line summary, shared by the canvas dialogs."""
    row = QHBoxLayout()
    row.setSpacing(10)
    tile = QLabel(parent)
    tile.setObjectName("dialog_icon_tile")
    tile.setFixedSize(40, 40)
    tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
    if icon:
        tile.setPixmap(toolbar_icon(icon).pixmap(
            QSize(24, 24), QIcon.Mode.Normal, QIcon.State.On))
    row.addWidget(tile, 0, Qt.AlignmentFlag.AlignTop)
    text = QVBoxLayout()
    text.setSpacing(1)
    head = QLabel(title, parent)
    head.setProperty("role", "dialogTitle")
    text.addWidget(head)
    if subtitle:
        text.addWidget(ui_hint(subtitle, parent))
    row.addLayout(text, 1)
    return row


class _PropsDialogBase(QDialog):
    """Common chrome: non-modal; header, scrollable card sections, footer
    with Cancel / Save. Subclasses add fields with :meth:`_section` and call
    :meth:`_finish` at the end of ``__init__``."""

    def __init__(self, canvas: "CanvasView", title: str, parent=None, *,
                 subtitle: str = "", icon: str = "") -> None:
        super().__init__(parent or canvas.window())
        self._canvas = canvas
        self.setModal(False)
        self.setWindowTitle(title)
        self.setObjectName("props_dialog")
        self.setStyleSheet(PANEL_QSS + _DIALOG_QSS)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        outer.addLayout(_dialog_header(self, title, subtitle, icon))

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._body_widget = QWidget()
        self._body_widget.setObjectName("props_body")
        self._body = QVBoxLayout(self._body_widget)
        self._body.setContentsMargins(0, 0, 0, 0)
        self._body.setSpacing(8)
        self._scroll.setWidget(self._body_widget)
        self._scroll.viewport().setAutoFillBackground(False)  # no grey band
        outer.addWidget(self._scroll, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.cancel_button = ui_button("Cancel", "secondary", self)
        self.ok_button = ui_button("Save", "primary", self)
        self.ok_button.setDefault(True)
        self.cancel_button.clicked.connect(self.reject)
        self.ok_button.clicked.connect(self._apply_and_accept)
        footer.addWidget(self.cancel_button)
        footer.addWidget(self.ok_button)
        outer.addLayout(footer)
        self._default_form: Optional[QFormLayout] = None

    @property
    def _form(self) -> QFormLayout:
        """A default "Details" section (kept for subclasses that just add rows)."""
        if self._default_form is None:
            self._default_form = self._section("Details")
        return self._default_form

    def _section(self, title: str, hint_text: str = "") -> QFormLayout:
        """Add a titled card to the body and return its form layout."""
        c = ui_card(self._body_widget)
        v = QVBoxLayout(c)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(6)
        v.addWidget(ui_title(title, c))
        if hint_text:
            v.addWidget(ui_hint(hint_text, c))
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        v.addLayout(form)
        self._body.addWidget(c)
        return form

    def _finish(self, min_width: int = 440, max_height: int = 760) -> None:
        """Size the dialog to its content (scrolls beyond ``max_height``)."""
        self._body.addStretch(1)
        hint = self._body_widget.sizeHint()
        self.resize(max(min_width, hint.width() + 48),
                    min(max_height, hint.height() + 150))

    def _apply_and_accept(self) -> None:
        self._apply()
        self.accept()

    def _apply(self) -> None:  # pragma: no cover - overridden
        pass


def _unit_spin(suffix: str, lo: float, hi: float, decimals: int, value: float,
               step: float = 1.0) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(lo, hi)
    spin.setDecimals(decimals)
    spin.setSingleStep(step)
    spin.setSuffix(suffix)
    spin.setValue(float(value))
    return spin


def _inline(*widgets, stretch_last: bool = False) -> QWidget:
    """Lay several widgets out on one form row."""
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    for w in widgets:
        if isinstance(w, str):
            lab = QLabel(w)
            lab.setProperty("role", "hint")
            row.addWidget(lab)
        else:
            row.addWidget(w)
    if not stretch_last:
        row.addStretch(1)
    return box


class _MaterialPicker(QWidget):
    """Scrollable, searchable material selector for property dialogs.

    A combo-box popup grows with the catalog (32 entries) and can run off the
    screen; this keeps every choice in a bounded, scrollable list. Each entry
    shows the material name with its per-band loss underneath, the filter
    matches name, id or loss text, and a plain-English line below the list
    explains the selected material's effect.
    """

    def __init__(self, parent=None, include_none: bool = False,
                 current_id: str | None = None, min_height: int = 240) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Search materials (e.g. glass, concrete)…")
        self.filter_edit.setClearButtonEnabled(True)
        layout.addWidget(self.filter_edit)

        self.list = QListWidget()
        self.list.setObjectName("prop_material_list")
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setUniformItemSizes(False)
        self.list.setMinimumHeight(min_height)
        layout.addWidget(self.list, stretch=1)

        self.detail = ui_hint("", self)
        self.detail.setObjectName("prop_material_detail")
        layout.addWidget(self.detail)

        self._include_none = include_none
        self._losses: dict[str | None, dict] = {}
        self._populate()
        self.filter_edit.textChanged.connect(self._filter)
        self.list.currentItemChanged.connect(lambda *_: self._describe())
        if current_id is not None or include_none:
            self._select_id(current_id)
        self._describe()

    # ---------------------------------------------------------------- data

    def _entries_full(self) -> list[tuple[str | None, str]]:
        entries: list[tuple[str | None, str]] = []
        if self._include_none:
            entries.append((None, "No material (lossless)\nSignal passes through unchanged"))
        for mid, name, losses in _material_choices():
            self._losses[mid] = losses
            bands = " · ".join(f"{b} GHz {losses.get(b, '?'):g} dB"
                               if isinstance(losses.get(b), (int, float))
                               else f"{b} GHz ?" for b in ("2.4", "5", "6"))
            entries.append((mid, f"{name}\n{bands}"))
        return entries

    def _populate(self) -> None:
        self.list.clear()
        for eid, text in self._entries_full():
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, eid)
            item.setToolTip(f"id: {eid}" if eid else "No material")
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsSelectable)
            self.list.addItem(item)

    def _filter(self, text: str) -> None:
        needle = text.lower()
        for i in range(self.list.count()):
            item = self.list.item(i)
            mid = item.data(Qt.ItemDataRole.UserRole) or ""
            item.setHidden(needle not in item.text().lower()
                           and needle not in str(mid).lower())

    def _select_id(self, material_id: str | None) -> None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == material_id:
                self.list.setCurrentItem(item)
                self.list.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
                return
        self.list.setCurrentItem(None)

    def _describe(self) -> None:
        item = self.list.currentItem()
        if item is None:
            self.detail.setText("No material selected.")
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        if mid is None:
            self.detail.setText("No loss: signal passes through unchanged.")
            return
        losses = self._losses.get(mid, {})
        vals = " / ".join(f"{losses.get(b, '?'):g}" if isinstance(losses.get(b), (int, float))
                          else "?" for b in ("2.4", "5", "6"))
        self.detail.setText(f"Signal loses {vals} dB at 2.4 / 5 / 6 GHz each "
                            "time it passes through this.")

    def material_id(self) -> str | None:
        """Selected material id, or None for '(no material)' / nothing."""
        item = self.list.currentItem()
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)


class _WallPropsDialog(_PropsDialogBase):
    """Wall properties: material selection (goal §4.1)."""

    def __init__(self, canvas: "CanvasView", wall, parent=None) -> None:
        pts = list(wall.points_ft or [])
        length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
        n = max(0, len(pts) - 1)
        super().__init__(
            canvas, "Wall properties", parent, icon="wall",
            subtitle=f"{wall.id} · {n} segment{'s' if n != 1 else ''} · "
                     f"{length:.1f} ft long")
        self._wall = wall
        form = self._section("Material", "How much signal this wall absorbs, per "
                                         "band. Pick the closest match.")
        self.material_picker = _MaterialPicker(current_id=wall.material_id)
        form.addRow(self.material_picker)
        self._finish(min_width=460)

    def _apply(self) -> None:
        mid = self.material_picker.material_id()
        if mid is not None and mid != self._wall.material_id:
            self._canvas._push(EntityPropertyCommand(
                self._canvas, "wall", self._wall,
                {"material_id": str(mid)}))


class _ObstaclePropsDialog(_PropsDialogBase):
    """Obstacle properties: type, material, blocking, dimensions (goal §4.2)."""

    def __init__(self, canvas: "CanvasView", obstacle, parent=None) -> None:
        super().__init__(
            canvas, "Obstacle properties", parent, icon="obstacle",
            subtitle=f"{obstacle.id} · {obstacle.type} · "
                     f"{obstacle.width_ft:.1f} × {obstacle.height_ft:.1f} ft")
        self._obstacle = obstacle
        form = self._section("Obstacle")
        self.type_combo = QComboBox()
        self.type_combo.setObjectName("prop_type")
        for t in VALID_OBSTACLE_TYPES:
            self.type_combo.addItem(t)
        self.type_combo.setCurrentText(str(obstacle.type))
        form.addRow("Type", self.type_combo)

        self.width_spin = _unit_spin(" ft", 0.1, 1e6, 2, obstacle.width_ft, 0.5)
        self.height_spin = _unit_spin(" ft", 0.1, 1e6, 2, obstacle.height_ft, 0.5)
        self.width_spin.setToolTip("Width")
        self.height_spin.setToolTip("Depth (plan view)")
        form.addRow("Size (W × D)", _inline(self.width_spin, "×", self.height_spin))

        self.blocks_check = QCheckBox("Blocks AP placement")
        self.blocks_check.setChecked(bool(obstacle.blocks_ap_placement))
        form.addRow(self.blocks_check)
        form.addRow(ui_hint("When on, APs can't be placed or dragged onto it.", self))

        mform = self._section("Material", "Choose “No material” for open shelving "
                                          "or anything RF-transparent.")
        self.material_picker = _MaterialPicker(
            include_none=True, current_id=obstacle.material_id, min_height=200)
        mform.addRow(self.material_picker)
        self._finish(min_width=460)

    def _apply(self) -> None:
        changes: dict = {}
        new_type = self.type_combo.currentText()
        if new_type != self._obstacle.type:
            changes["type"] = new_type
        new_mat = self.material_picker.material_id()
        if new_mat != self._obstacle.material_id:
            changes["material_id"] = new_mat
        new_blocks = self.blocks_check.isChecked()
        if new_blocks != bool(self._obstacle.blocks_ap_placement):
            changes["blocks_ap_placement"] = new_blocks
        new_w = float(self.width_spin.value())
        if new_w != self._obstacle.width_ft:
            changes["width_ft"] = new_w
        new_h = float(self.height_spin.value())
        if new_h != self._obstacle.height_ft:
            changes["height_ft"] = new_h
        if changes:
            self._canvas._push(EntityPropertyCommand(
                self._canvas, "obstacle", self._obstacle, changes))


class _ZonePropsDialog(_PropsDialogBase):
    """Ceiling-zone properties: name, height, z-order (goal §4.3).

    Height edits ARE RF-dirty: APs inside the zone are height-locked to it and
    the slant-range FSPL reads that height (see _RF_DIRTY_FIELDS["zone"]).
    """

    def __init__(self, canvas: "CanvasView", zone, parent=None) -> None:
        n = len(zone.polygon_ft or [])
        super().__init__(canvas, "Ceiling zone properties", parent, icon="zone",
                         subtitle=f"{zone.id} · {n} corner{'s' if n != 1 else ''}")
        self._zone = zone
        form = self._section("Ceiling zone", "APs inside this zone are mounted at "
                                             "its ceiling height.")
        self.name_edit = QLineEdit(zone.name)
        self.name_edit.setObjectName("prop_name")
        self.name_edit.setPlaceholderText("e.g. Atrium, Warehouse")
        form.addRow("Name", self.name_edit)

        self.height_spin = _unit_spin(" ft", 0.1, 1e5, 2, zone.ceiling_height_ft, 0.5)
        form.addRow("Ceiling height", self.height_spin)

        self.zorder_spin = QSpinBox()
        self.zorder_spin.setRange(0, 1_000_000)
        self.zorder_spin.setValue(int(zone.z_order))
        self.zorder_spin.setToolTip("Where zones overlap, the smaller zone wins; "
                                    "if they are the same size, the higher "
                                    "priority wins.")
        form.addRow("Priority", self.zorder_spin)
        form.addRow(ui_hint("Only matters where zones overlap: the smaller zone "
                            "wins, then the higher priority.", self))
        self._finish()

    def _apply(self) -> None:
        changes: dict = {}
        new_name = self.name_edit.text()
        if new_name != self._zone.name:
            changes["name"] = new_name
        new_h = float(self.height_spin.value())
        if new_h != self._zone.ceiling_height_ft:
            changes["ceiling_height_ft"] = new_h
        new_z = int(self.zorder_spin.value())
        if new_z != self._zone.z_order:
            changes["z_order"] = new_z
        if changes:
            self._canvas._push(EntityPropertyCommand(
                self._canvas, "zone", self._zone, changes))


_CHANNEL_CATALOG: Optional[ChannelCatalog] = None


def _channel_catalog() -> Optional[ChannelCatalog]:
    """The built-in channel catalog (cached); ``None`` if it cannot load."""
    global _CHANNEL_CATALOG
    if _CHANNEL_CATALOG is None:
        try:
            _CHANNEL_CATALOG = ChannelCatalog.load(default_channels_path())
        except (OSError, ValueError):
            return None
    return _CHANNEL_CATALOG


class _BandRadioControls:
    """Per-band radio editor: enabled + antenna / channel / width.

    Channel and width choices come from the channel catalog for THIS band, so
    the dialog cannot produce a (band, channel) the propagation engine would
    reject. The radio fields are greyed out while the band is disabled.
    """

    def __init__(self, band: str, ap: APRecord) -> None:
        self.band = band
        self._ap = ap
        bc = ap.bands[band]
        catalog = _channel_catalog()
        self._antenna_entries = {e["id"]: e for e in _antenna_catalog()}

        layout = QFormLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setHorizontalSpacing(12)
        layout.setVerticalSpacing(8)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self.enabled_check = QCheckBox(f"{BAND_LABELS.get(band, band)} radio on")
        self.enabled_check.setObjectName(f"prop_band_enabled_{band}")
        self.enabled_check.setChecked(bool(bc.enabled))
        layout.addRow(self.enabled_check)

        self.antenna_combo = QComboBox()
        self.antenna_combo.setObjectName(f"prop_antenna_{band}")
        # Long catalog names must not stretch the whole dialog.
        self.antenna_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.antenna_combo.setMinimumContentsLength(28)
        self.antenna_combo.addItem("Isotropic (0 dBi)", "")
        for aid, name, gain, ant_band in _antenna_choices():
            # Show isotropic + antennas matching this band (or band-agnostic).
            if ant_band == "" or ant_band == band:
                self.antenna_combo.addItem(
                    f"{name} ({aid}, {gain} dBi)", aid)
        idx = self.antenna_combo.findData(bc.antenna_id)
        if idx < 0 and bc.antenna_id:
            # Keep an antenna that is not listed for this band selectable so
            # opening + OK never silently rewrites the record.
            self.antenna_combo.addItem(f"{bc.antenna_id} (not in catalog for "
                                       f"{band} GHz)", bc.antenna_id)
            idx = self.antenna_combo.count() - 1
        if idx >= 0:
            self.antenna_combo.setCurrentIndex(idx)
        layout.addRow("Antenna", self.antenna_combo)

        # Antenna pattern info: beamwidth / gain / sidelobe so the user can tell
        # whether the antenna is omnidirectional (rotation has no effect) or
        # directional (rotate the AP to aim the main lobe).
        self.pattern_label = QLabel()
        self.pattern_label.setObjectName(f"prop_pattern_info_{band}")
        self.pattern_label.setProperty("role", "hint")
        self.pattern_label.setWordWrap(True)
        layout.addRow(self.pattern_label)
        self.antenna_combo.currentIndexChanged.connect(
            self._refresh_pattern_info)
        self._refresh_pattern_info()

        self.channel_combo = QComboBox()
        self.channel_combo.setObjectName(f"prop_channel_{band}")
        channels = catalog.channel_numbers(band) if catalog is not None else []
        for ch in channels:
            dfs = catalog.is_dfs(band, ch) if catalog is not None else False
            self.channel_combo.addItem(f"{ch}{' (DFS)' if dfs else ''}", ch)
        cur_ch = bc.channel
        try:
            cur_ch = int(cur_ch)
        except (TypeError, ValueError):
            pass
        idx = self.channel_combo.findData(cur_ch)
        if idx < 0 and cur_ch is not None:
            self.channel_combo.addItem(f"{cur_ch} (invalid for {band} GHz)", cur_ch)
            idx = self.channel_combo.count() - 1
        if idx >= 0:
            self.channel_combo.setCurrentIndex(idx)
        layout.addRow("Channel", self.channel_combo)

        self.width_combo = QComboBox()
        self.width_combo.setObjectName(f"prop_width_{band}")
        widths = (catalog.widths_for_band(band) if catalog is not None
                  else list(VALID_WIDTHS_MHZ))
        for w in widths:
            self.width_combo.addItem(f"{w} MHz", int(w))
        idx = self.width_combo.findData(int(bc.width_mhz))
        if idx < 0:
            self.width_combo.addItem(f"{bc.width_mhz} (invalid)", int(bc.width_mhz))
            idx = self.width_combo.count() - 1
        self.width_combo.setCurrentIndex(idx)
        layout.addRow("Channel width", self.width_combo)

        self.enabled_check.toggled.connect(self._sync_enabled)
        self._sync_enabled(self.enabled_check.isChecked())

        self.widget = QWidget()
        self.widget.setLayout(layout)

    def _sync_enabled(self, on: bool) -> None:
        for w in (self.antenna_combo, self.channel_combo, self.width_combo):
            w.setEnabled(bool(on))
        self.pattern_label.setEnabled(bool(on))

    def _refresh_pattern_info(self) -> None:
        """Show the selected antenna's pattern characteristics.

        Omnidirectional entries (beamwidth_deg null) note that rotation has no
        RF effect; directional entries show beamwidth/gain/sidelobe so the user
        knows to rotate the AP (AP-level "Rotation (deg)" field above) to aim
        the main lobe.
        """
        aid = self.antenna_combo.currentData() or ""
        entry = self._antenna_entries.get(aid)
        if not entry or aid == "":
            self.pattern_label.setText(
                "Isotropic (0 dBi) — rotation has no RF effect")
            self.pattern_label.setVisible(False)
            return
        beamwidth = entry.get("beamwidth_deg")
        gain = entry.get("gain_dbi")
        sidelobe = entry.get("sidelobe_db")
        name = entry.get("name", aid)
        if beamwidth is None:
            text = (
                f"{name}: omnidirectional, {gain} dBi — "
                "rotation has no RF effect")
        else:
            text = (
                f"{name}: directional, {beamwidth}° beamwidth, {gain} dBi, "
                f"sidelobe {sidelobe} dB — rotate the AP to aim the main lobe")
        self.pattern_label.setText(text)
        self.pattern_label.setVisible(True)

    def values(self) -> dict:
        """Return the per-band values as a dict."""
        return {
            "enabled": self.enabled_check.isChecked(),
            "antenna_id": self.antenna_combo.currentData() or "",
            "channel": self.channel_combo.currentData(),
            "width_mhz": int(self.width_combo.currentData()),
        }

    def changes(self) -> dict:
        """Only the fields that differ from the AP's current BandConfig."""
        bc = self._ap.bands[self.band]
        return {k: v for k, v in self.values().items() if getattr(bc, k) != v}


class _APPropsDialog(_PropsDialogBase):
    """AP properties: per-band radio attributes (goal §4 multi-band model)."""

    def __init__(self, canvas: "CanvasView", ap, parent=None) -> None:
        super().__init__(canvas, "AP properties", parent, icon="ap_place",
                         subtitle=f"{ap.id} · at ({ap.x_ft:.1f}, {ap.y_ft:.1f}) ft")
        self._ap = ap

        # ---- General ----
        gen = self._section("General")
        self.name_edit = QLineEdit(ap.name or ap.id)
        self.name_edit.setObjectName("prop_name")
        gen.addRow("Name", self.name_edit)
        self.enabled_check = QCheckBox("AP enabled (all of its radios transmit)")
        self.enabled_check.setChecked(bool(ap.enabled))
        gen.addRow(self.enabled_check)

        # ---- Power & MIMO ----
        pw = self._section("Power & MIMO", "Shared by every radio on this AP.")
        self.tx_spin = _unit_spin(" dBm", -100.0, 60.0, 1, ap.tx_power_dbm, 1.0)
        self.tx_mw = ui_hint("", self)
        self.tx_mw.setObjectName("prop_tx_mw")
        self.tx_spin.valueChanged.connect(self._update_mw)
        self._update_mw(self.tx_spin.value())
        pw.addRow("TX power", _inline(self.tx_spin, self.tx_mw))

        self.nss_spin = QSpinBox()
        self.nss_spin.setObjectName("prop_spatial_streams")
        self.nss_spin.setRange(1, 8)
        self.nss_spin.setValue(int(ap.spatial_streams))
        self.nss_spin.setToolTip("MIMO spatial streams (1-8), shared by all of this "
                                 "AP's radios. Used for the PHY rate estimate; "
                                 "it does not change predicted signal strength.")
        pw.addRow("Spatial streams", _inline(
            self.nss_spin, "used for PHY rate, not signal strength"))

        # ---- Placement ----
        pl = self._section("Placement")
        self.height_spin = _unit_spin(" ft", 0.0, 1e5, 2, ap.mounting_height_ft, 0.5)
        pl.addRow("Mounting height", _inline(self.height_spin))
        self.rotation_spin = _unit_spin("°", 0.0, 359.0, 1, ap.rotation_deg, 15.0)
        self.rotation_spin.setWrapping(True)
        pl.addRow("Rotation", _inline(self.rotation_spin,
                                      "aims directional antennas; omni ignore it"))
        self.pattern_combo = QComboBox()
        self.pattern_combo.setObjectName("prop_pattern_plane")
        for p in VALID_PATTERN_PLANES:
            self.pattern_combo.addItem(p)
        self.pattern_combo.setCurrentText(str(ap.pattern_plane))
        pl.addRow("Pattern plane", _inline(self.pattern_combo))

        # ---- Radios: one tab per band ----
        rcard = ui_card(self._body_widget)
        rv = QVBoxLayout(rcard)
        rv.setContentsMargins(12, 10, 12, 12)
        rv.setSpacing(6)
        rv.addWidget(ui_title("Radios", rcard))
        rv.addWidget(ui_hint("Each band is its own radio with an antenna, channel "
                             "and width. A green dot means the radio is on.", rcard))
        self.radio_tabs = QTabWidget(rcard)
        self.radio_tabs.setObjectName("prop_radio_tabs")
        self.radio_tabs.setDocumentMode(True)
        rv.addWidget(self.radio_tabs)
        self._body.addWidget(rcard)
        self._band_controls: dict[str, _BandRadioControls] = {}
        first_on = None
        for band in VALID_BANDS:
            ctrl = _BandRadioControls(band, ap)
            idx = self.radio_tabs.addTab(ctrl.widget, BAND_LABELS[band])
            ctrl.enabled_check.toggled.connect(
                lambda on, i=idx: self._mark_tab(i, on))
            self._mark_tab(idx, ctrl.enabled_check.isChecked())
            if first_on is None and ctrl.enabled_check.isChecked():
                first_on = idx
            self._band_controls[band] = ctrl
        self.radio_tabs.setCurrentIndex(first_on or 0)
        self._finish(min_width=500, max_height=840)

    def _update_mw(self, dbm: float) -> None:
        mw = 10.0 ** (float(dbm) / 10.0)
        self.tx_mw.setText(f"≈ {mw:.1f} mW" if mw < 10 else f"≈ {mw:,.0f} mW")

    def _mark_tab(self, index: int, on: bool) -> None:
        pm = QPixmap(10, 10)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(16, 185, 129) if on else QColor(203, 213, 225))
        painter.drawEllipse(1, 1, 8, 8)
        painter.end()
        self.radio_tabs.setTabIcon(index, QIcon(pm))
        band = VALID_BANDS[index]
        self.radio_tabs.setTabToolTip(
            index, f"{BAND_LABELS[band]} radio {'on' if on else 'off'}")

    def _apply(self) -> None:
        changes: dict = {}
        new_name = self.name_edit.text()
        if new_name != self._ap.name:
            changes["name"] = new_name
        new_tx = float(self.tx_spin.value())
        if new_tx != self._ap.tx_power_dbm:
            changes["tx_power_dbm"] = new_tx
        new_nss = int(self.nss_spin.value())
        if new_nss != int(self._ap.spatial_streams):
            changes["spatial_streams"] = new_nss
        new_rot = float(self.rotation_spin.value())
        if new_rot != self._ap.rotation_deg:
            changes["rotation_deg"] = new_rot
        new_plane = self.pattern_combo.currentText()
        if new_plane != self._ap.pattern_plane:
            changes["pattern_plane"] = new_plane
        new_h = float(self.height_spin.value())
        if new_h != self._ap.mounting_height_ft:
            changes["mounting_height_ft"] = new_h
        new_en = self.enabled_check.isChecked()
        if new_en != bool(self._ap.enabled):
            changes["enabled"] = new_en

        band_changes = {band: ch for band, ctrl in self._band_controls.items()
                        if (ch := ctrl.changes())}

        # AP-level fields (EntityPropertyCommand) and per-band radio fields
        # (BandConfigCommand) land as ONE undo step.
        stack = self._canvas.undo_stack
        macro = stack is not None and bool(changes) and bool(band_changes)
        if macro:
            stack.beginMacro(f"Edit AP {self._ap.id}")
        try:
            if changes:
                self._canvas._push(EntityPropertyCommand(
                    self._canvas, "ap", self._ap, changes))
            if band_changes:
                self._canvas._push(BandConfigCommand(
                    self._canvas, self._ap, band_changes))
        finally:
            if macro:
                stack.endMacro()
        # Stream count only affects PHY-rate estimates (no RF recompute),
        # same routing as an NSS edit in the AP table.
        dispatcher = getattr(self._canvas, "dispatcher", None)
        if "spatial_streams" in changes and dispatcher is not None:
            dispatcher.mark_phy_dirty()
