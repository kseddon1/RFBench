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
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QTransform,
    QUndoCommand,
)
from PyQt6.QtWidgets import (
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
)

from rfbengine.floor import APRecord, CeilingZone, FloorDesign, Obstacle, Wall
from rfbengine.geometry import hit_test_distance, point_in_polygon, snap_angle_deg

__all__ = [
    "Tool",
    "LAYERS",
    "LAYER_LABELS",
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


#: Layer keys for the spec §7 layer checkboxes (order = UI order).
LAYERS: tuple[str, ...] = (
    "floor_image",
    "walls",
    "ceiling_zones",
    "ap_labels",
    "heatmap",
    "validation_pins",
)

#: Human-readable layer labels (spec §7 wording).
LAYER_LABELS: dict[str, str] = {
    "floor_image": "Base Floor Image",
    "walls": "Walls",
    "ceiling_zones": "Ceiling-Height Zones",
    "ap_labels": "AP Labels/Cones",
    "heatmap": "Heatmap Layers",
    "validation_pins": "Validation Pins",
}

#: Spec §7 hit-test tolerance in canvas px (converted to feet via fpp).
HIT_TOLERANCE_PX: int = 8

#: Wheel zoom step per notch.
ZOOM_FACTOR: float = 1.25

# Readability palette (spec §6): desaturated translucent fills ~12-18% alpha.
_FILL_ALPHA = int(round(0.15 * 255))  # ~15%
_ZONE_FILL = QColor(100, 116, 139, _FILL_ALPHA)  # slate, desaturated
_OBSTACLE_FILL = QColor(148, 163, 184, _FILL_ALPHA)
_WALL_PEN = QPen(QColor(51, 65, 85), 2)
_HIGHLIGHT_PEN = QPen(QColor(234, 88, 12), 3)
_HALO_FILL = QColor(241, 245, 249, 210)
_AP_MARKER = QColor(37, 99, 235, 200)
_SLATE_GREYOUT = QColor(71, 85, 105)

_WALL_SNAP_MODE = "0/45/90"


def _next_entity_id(prefix: str, existing: list[Any]) -> str:
    """Smallest unused ``prefix-N`` id against existing records."""
    taken = {getattr(rec, "id", None) for rec in existing}
    n = 1
    while f"{prefix}-{n}" in taken:
        n += 1
    return f"{prefix}-{n}"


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
        #: Injectable: pixels-span -> known real distance in feet (calibration).
        self.known_distance_provider: Optional[Callable[[float], float]] = None
        self.min_rssi_dbm: float = -67.0

        # in-progress drawing state (scene feet)
        self._pending_points: list[QPointF] = []
        self._pending_kind: Optional[Tool] = None
        self._calib_first_vp = None
        self._obstacle_anchor: Optional[QPointF] = None
        self._ap_drag: Optional[tuple[APRecord, QGraphicsItemGroup, tuple[float, float]]] = None
        self._measure_first: Optional[QPointF] = None
        self._selection: Optional[tuple[str, str]] = None  # (kind, id)
        self._preview_item: Optional[QGraphicsItem] = None

        # id -> list of QGraphicsItems backing one floor record
        self._items: dict[str, list[QGraphicsItem]] = {}
        self._layer_items: dict[str, list[QGraphicsItem]] = {name: [] for name in LAYERS}
        self._heatmap_bytes: Optional[bytes] = None  # keep QImage backing alive

        self._cum_scale: float = 1.0
        self._update_drag_mode()

    # ------------------------------------------------------------- model wiring

    @property
    def floor(self) -> Optional[FloorDesign]:
        return self._floor

    def set_floor(self, floor: Optional[FloorDesign]) -> None:
        """Adopt a FloorDesign as the editing target; rebuild all scene items."""
        self._floor = floor
        self._selection = None
        self._pending_points = []
        self._pending_kind = None
        self._calib_first_vp = None
        self._measure_first = None
        self._scene.clear()
        self._items.clear()
        for lst in self._layer_items.values():
            lst.clear()
        self._heatmap_bytes = None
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

    # ------------------------------------------------------------- view / zoom

    def reset_view(self) -> None:
        """Identity view transform, scrollbars to 0 (deterministic tests)."""
        self.resetTransform()
        self._cum_scale = 1.0
        self.horizontalScrollBar().setValue(0)
        self.verticalScrollBar().setValue(0)

    def fit_to_floor(self) -> None:
        """Fit the whole calibrated floor extent into the viewport."""
        self.reset_view()
        rect = self._scene.sceneRect()
        if rect.isEmpty():
            return
        self.fitInView(rect.adjusted(-2, -2, 2, 2),
                       Qt.AspectRatioMode.KeepAspectRatio)
        self._cum_scale = self.transform().m11()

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
            if self._obstacle_anchor is not None:
                self._commit_obstacle_drag(self.mapToScene(event.position().toPoint()))
                event.accept()
                return
        super().mouseReleaseEvent(event)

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
                new = (old + 45.0) % 360.0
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
                self._ap_drag = (ap, self._items[ap.id][0], (pt.x(), pt.y()))
            else:
                self._place_ap(pt)
            return True
        if tool == Tool.MEASURE:
            self._measure_click(pt)
            return True
        if tool in (Tool.SELECT, Tool.ERASE):
            hit = self._hit_entity(pt)
            self._selection = (hit[0], hit[1]) if hit else None
            self._apply_selection_highlight()
            if tool == Tool.ERASE and hit:
                self._remove_entity(hit[0], hit[1])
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
        # Span is measured in VIEWPORT pixels: the user clicks two points a
        # known real-world distance apart on screen, so fpp = known_ft / px.
        px_dist = math.hypot(viewport_pt.x() - first_vp.x(),
                              viewport_pt.y() - first_vp.y())
        if self._floor is None or px_dist <= 0:
            self.status_message.emit("calibration cancelled (zero pixel span)")
            return
        if self.known_distance_provider is None:
            self.status_message.emit(
                "calibration: set known_distance_provider to convert span to feet")
            return
        known_ft = self.known_distance_provider(px_dist)
        if known_ft is None or not (known_ft > 0):
            self.status_message.emit("calibration: invalid known distance")
            return
        self.apply_calibration(known_ft / px_dist)

    def apply_calibration(self, feet_per_pixel: float) -> None:
        """Set the floor scale + lock it (spec §7 floor_lock)."""
        if self._floor is None or not (feet_per_pixel > 0):
            return
        self._floor.calibration.feet_per_pixel = feet_per_pixel
        self._floor.view_state.floor_lock = True
        # Geometry is stored in feet and stays valid; only the image scale,
        # scene extent and view transform change.
        cal = self._floor.calibration
        self._scene.setSceneRect(0, 0, cal.width_px * cal.feet_per_pixel,
                                 cal.height_px * cal.feet_per_pixel)
        self._rescale_image_item()
        self.calibration_changed.emit()
        self._mark_tensor()
        self.status_message.emit(
            f"calibrated: {feet_per_pixel:.6g} ft/px (floor locked)")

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
        ap = APRecord(
            id=_next_entity_id("ap", self._floor.aps),
            name="",
            enabled=True,
            x_ft=pt.x(),
            y_ft=pt.y(),
            mounting_height_ft=self._floor.default_ceiling_height_ft,
            rotation_deg=0.0,
            pattern_plane="azimuth",
            antenna_id="",  # empty = isotropic (propagation treats "" as None pattern)
            band="5",
            channel=36,
            width_mhz=20,
            tx_power_dbm=20.0,
            spatial_streams=2,
            guard_interval_us=800,
            est_phy_mbps=0.0,
            channel_source="manual",
        )
        ap.name = f"AP {ap.id}"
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

    def _ap_at(self, pt: QPointF) -> Optional[APRecord]:
        if self._floor is None:
            return None
        tol = max(self.hit_tolerance_ft, 2.0)
        for ap in self._floor.aps:
            if math.hypot(pt.x() - ap.x_ft, pt.y() - ap.y_ft) <= tol:
                return ap
        return None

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
            self.measurement_changed.emit(dist)
            self.status_message.emit(f"measure: {dist:.2f} ft")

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
            self._selection = None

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

    # ------------------------------------------------------------- scene items

    def _attach_entity(self, kind: str, record, add: bool) -> None:
        if add:
            items = self._make_items_for(kind, record)
            self._items[record.id] = items
            layer = {"wall": "walls", "obstacle": "walls", "zone": "ceiling_zones",
                     "ap": "ap_labels"}[kind]
            for item in items:
                self._register_layer_item(layer, item)
            self._apply_selection_highlight()
        else:
            self._detach_entity(kind, record)

    def _detach_entity(self, kind: str, record) -> None:
        items = self._items.pop(record.id, None)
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
            QPen(_WALL_PEN), QBrush(_OBSTACLE_FILL),
        )
        item.setPos(ob.x_ft, ob.y_ft)
        item.setRotation(ob.rotation_deg)
        item.setZValue(5)
        return item

    def _make_zone_item(self, zone: CeilingZone) -> QGraphicsPolygonItem:
        from PyQt6.QtGui import QPolygonF

        polygon = QPolygonF([QPointF(x, y) for x, y in zone.polygon_ft])
        item = self._scene.addPolygon(polygon, QPen(_WALL_PEN),
                                      QBrush(_ZONE_FILL))
        item.setZValue(1)
        return item

    def _make_ap_items(self, ap: APRecord) -> list[QGraphicsItem]:
        group = QGraphicsItemGroup()
        marker = QGraphicsEllipseItem(-1.5, -1.5, 3.0, 3.0)
        marker.setBrush(QBrush(_AP_MARKER))
        marker.setPen(QPen(QColor(30, 58, 138), 1))
        bore = QGraphicsLineItem(0, 0, 4.0, 0)
        bore.setPen(QPen(QColor(30, 58, 138), 2))
        bore.setRotation(ap.rotation_deg)
        halo = QGraphicsRectItem()
        halo.setBrush(QBrush(_HALO_FILL))
        halo.setPen(QPen(Qt.PenStyle.NoPen))
        label = QGraphicsSimpleTextItem(ap.name or ap.id)
        label.setFont(QFont("Sans", 9))
        label.setPos(3.0, -6.0)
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
    def _size_halo(halo: QGraphicsRectItem, label: QGraphicsSimpleTextItem) -> None:
        br = label.boundingRect()
        halo.setRect(br.adjusted(-3, -2, 3, 2))
        halo.setPos(label.pos())

    def _refresh_ap_items(self, ap: APRecord) -> None:
        items = self._items.get(ap.id)
        if not items:
            return
        group = items[0]
        group.setPos(ap.x_ft, ap.y_ft)
        items[1].setRotation(0)  # marker ellipse: rotation-invariant
        items[1 + 1].setRotation(ap.rotation_deg)  # bore line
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

    # -------------------------------------------------------------- selection

    def _apply_selection_highlight(self) -> None:
        sel = self._selection
        for ent_id, items in self._items.items():
            selected = sel is not None and sel[1] == ent_id
            for item in items:
                if isinstance(item, (QGraphicsPathItem, QGraphicsRectItem,
                                     QGraphicsPolygonItem, QGraphicsEllipseItem)):
                    item.setPen(_HIGHLIGHT_PEN if selected else _WALL_PEN)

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
                       min_rssi_dbm: Optional[float] = None) -> None:
        """Render a (grid_y, grid_x, num_radios) RSSI tensor as the heatmap layer.

        Readability (spec §6): cells below ``min_rssi_dbm`` get a low-contrast
        slate grey-out; cells above ramp blue→red with ~15% alpha translucency.
        Visibility toggles for this layer never dirty the dispatcher.
        """
        for item in list(self._layer_items["heatmap"]):
            self._scene.removeItem(item)
        self._layer_items["heatmap"].clear()
        self._heatmap_bytes = None
        if tensor is None or tensor.ndim != 3 or tensor.size == 0:
            return
        cutoff = self.min_rssi_dbm if min_rssi_dbm is None else min_rssi_dbm
        per_cell = tensor.max(axis=2)  # (grid_y, grid_x)
        gy, gx = per_cell.shape
        span = max(40.0, cutoff + 40.0 - cutoff)
        arr = np.empty((gy, gx, 4), dtype=np.uint8)  # BGRA rows
        lo = np.clip((per_cell - cutoff) / span, 0.0, 1.0)
        # blue (low) -> red (high), translucent
        r = (lo * 239).astype(np.uint8)
        g = ((1.0 - lo) * 130).astype(np.uint8)
        b = ((1.0 - lo) * 246).astype(np.uint8)
        below = per_cell < cutoff
        arr[..., 0] = np.where(below, _SLATE_GREYOUT.blue(), b)
        arr[..., 1] = np.where(below, _SLATE_GREYOUT.green(), g)
        arr[..., 2] = np.where(below, _SLATE_GREYOUT.red(), r)
        arr[..., 3] = np.where(below, 30, _FILL_ALPHA)
        self._heatmap_bytes = arr.tobytes()
        image = QImage(arr.tobytes(), gx, gy, QImage.Format.Format_ARGB32)
        pixmap = QPixmap.fromImage(image)
        item = self._scene.addPixmap(pixmap)
        extent = self._scene.sceneRect()
        item.setPos(extent.topLeft())
        # QGraphicsItem.setScale is uniform-only; use a QTransform for the
        # (possibly anisotropic) cell->extent mapping.
        item.setTransform(
            QTransform.fromScale(extent.width() / gx, extent.height() / gy)
        )
        item.setZValue(0)
        self._register_layer_item("heatmap", item)

    def clear_heatmap(self) -> None:
        for item in list(self._layer_items["heatmap"]):
            self._scene.removeItem(item)
        self._layer_items["heatmap"].clear()
        self._heatmap_bytes = None
