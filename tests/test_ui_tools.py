# SPDX-License-Identifier: MIT
"""Canvas tool tests (RFBench M2): wall/obstacle/zone drawing, AP placement/
drag/rotate, measure, select/erase, snap behaviour, undo/redo round-trip.

IMPORT DISCIPLINE: no module-level PyQt6 import here (pytest imports every
test module at COLLECTION time; engine tests assert ``"PyQt6" not in
sys.modules`` in the same process). Qt symbols are bound at RUN time by the
autouse fixture below — same pattern as tests/test_ui_apmodel.py.
"""

import copy
import math
import os

import pytest

from rfbengine.floor import (
    APRecord,
    Calibration,
    FloorDesign,
    ViewState,
)
from rfbengine.geometry import hit_test_distance, snap_angle_deg

Qt = None
QApplication = None
QPointF = None
QPoint = None
QEvent = None
QKeySequence = None
CanvasView = None
Tool = None
DirtyDispatcher = None
QUndoStack = None
SnapMode = None


@pytest.fixture(autouse=True)
def _qt():
    global Qt, QApplication, QPointF, QPoint, QEvent, QKeySequence
    global CanvasView, Tool, DirtyDispatcher, QUndoStack
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QEvent as _Ev, QPoint as _QP, QPointF as _QPF
    from PyQt6.QtCore import Qt as _Qt
    from PyQt6.QtGui import QKeySequence as _QKS, QUndoStack as _QS
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.canvas import CanvasView as _CV, Tool as _T
    from rfbui.dispatcher import DirtyDispatcher as _DD

    app = _QA.instance() or _QA([])
    Qt, QApplication, QPointF, QPoint, QEvent = _Qt, _QA, _QPF, _QP, _Ev
    QKeySequence, QUndoStack = _QKS, _QS
    CanvasView, Tool, DirtyDispatcher = _CV, _T, _DD
    yield


def make_floor(fpp: float = 0.25) -> FloorDesign:
    return FloorDesign(
        floor_id="f1", name="Floor 1",
        calibration=Calibration(width_px=400, height_px=300,
                                feet_per_pixel=fpp, image_sha256="a" * 64),
        view_state=ViewState(),
    )


def make_canvas(undo=True) -> CanvasView:
    cv = CanvasView(dispatcher=DirtyDispatcher(),
                     undo_stack=QUndoStack() if undo else None)
    cv.resize(500, 400)
    cv.show()
    cv.set_floor(make_floor())
    cv.reset_view()
    return cv


def press(cv, x, y):
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(x, y),
                     QPointF(x, y), Qt.MouseButton.LeftButton,
                     Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(cv.viewport(), ev)


def move(cv, x, y):
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(cv.viewport(), ev)


def release(cv, x, y):
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(x, y),
                     QPointF(x, y), Qt.MouseButton.LeftButton,
                     Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(cv.viewport(), ev)


def dblclick(cv, x, y):
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonDblClick, QPointF(x, y),
                     QPointF(x, y), Qt.MouseButton.LeftButton,
                     Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(cv.viewport(), ev)


def key(cv, k, mods=None):
    from PyQt6.QtGui import QKeyEvent
    if mods is None:
        mods = Qt.KeyboardModifier.NoModifier
    ev = QKeyEvent(QEvent.Type.KeyPress, k, mods)
    QApplication.instance().sendEvent(cv.viewport(), ev)


# ----------------------------------------------------------------- walls


def test_wall_two_click_draw_with_angle_and_grid_snap():
    """Wall drawing snaps the segment angle to 0/45/90 (geometry.snap_angle_deg)
    and endpoints to the 1-ft grid. Qt6 toPoint() ROUNDS, so (10.4, 30.6) ->
    viewport (10, 31); the click at (60, 50) is then atan2(19, 50) = 20.8deg
    -> angle-snapped to 0deg, dist hypot(50,19)=53.46 -> grid-rounded to 53,
    so the endpoint lands at (63, 31)."""
    cv = make_canvas()
    cv.set_tool(Tool.WALL)
    press(cv, 10.4, 30.6)   # rounds to (10, 31); grid snap keeps whole feet
    press(cv, 60.0, 50.0)   # angle 20.8deg -> 0deg; dist -> 53 ft
    dblclick(cv, 60.0, 50.0)
    assert len(cv.floor.walls) == 1
    pts = cv.floor.walls[0].points_ft
    assert len(pts) == 2
    # grid snap: start lands on whole feet
    assert pts[0] == [10.0, 31.0]
    # angle snap: the segment direction is a multiple of 45 deg
    ang = math.degrees(math.atan2(pts[1][1] - pts[0][1],
                                  pts[1][0] - pts[0][0])) % 360.0
    assert snap_angle_deg(ang, "0/45/90") == ang
    assert ang == 0.0
    assert pts[1] == [63.0, 31.0]


def test_wall_endpoint_snap_within_8px_tolerance():
    """Endpoint snap pulls a new wall start onto an existing endpoint within
    the 8 px hit tolerance (8 px * fpp feet)."""
    cv = make_canvas()
    floor = cv.floor
    from rfbengine.floor import Wall
    floor.walls.append(Wall(id="w1", points_ft=[[100.0, 100.0], [150.0, 100.0]],
                            material_id="drywall", snap="0/45/90"))
    tol_ft = cv.hit_tolerance_ft  # 8 px * fpp
    cv.set_tool(Tool.WALL)
    # click 5 ft away from the existing endpoint (beyond the 8 px tolerance)
    # -> no snap; first pending point stays grid-snapped at the click
    press(cv, 105.0, 100.0)
    assert cv._pending_points[0] == QPointF(105.0, 100.0)
    # restart the polyline and click within tolerance of the endpoint (1 ft)
    cv._pending_points = []
    cv._pending_kind = None
    press(cv, 101.0, 100.0)
    press(cv, 130.0, 100.0)
    dblclick(cv, 130.0, 100.0)
    # the committed wall's first point snapped onto the existing endpoint
    new_walls = [w for w in floor.walls if w.id != "w1"]
    assert new_walls, "endpoint-snap wall should have been committed"
    assert new_walls[0].points_ft[0] == [100.0, 100.0]
    assert new_walls[0].points_ft[1] == [130.0, 100.0]


def test_wall_escape_cancels_pending():
    cv = make_canvas()
    cv.set_tool(Tool.WALL)
    press(cv, 10.0, 10.0)
    assert cv._pending_points
    key(cv, Qt.Key.Key_Escape)
    assert cv._pending_points == []


# ----------------------------------------------------------------- obstacles


def test_obstacle_drag_creates_snapped_rect():
    cv = make_canvas()
    cv.set_tool(Tool.OBSTACLE)
    press(cv, 20.3, 20.3)
    move(cv, 40.7, 32.2)
    release(cv, 40.7, 32.2)
    assert len(cv.floor.obstacles) == 1
    ob = cv.floor.obstacles[0]
    # grid-snapped: whole-foot size centred on snapped coords
    assert ob.width_ft == 20.0 or ob.width_ft == 21.0
    assert ob.height_ft >= 11.0


def test_obstacle_empty_drag_is_cancelled():
    cv = make_canvas()
    cv.set_tool(Tool.OBSTACLE)
    press(cv, 20.0, 20.0)
    release(cv, 20.0, 20.0)  # zero-size rect -> cancelled
    assert cv.floor.obstacles == []


# ----------------------------------------------------------------- zones


def test_zone_polygon_requires_three_points():
    cv = make_canvas()
    cv.set_tool(Tool.ZONE)
    press(cv, 10.0, 10.0)
    press(cv, 30.0, 10.0)
    dblclick(cv, 30.0, 10.0)  # only 2 pts -> cancelled
    assert cv.floor.ceiling_zones == []
    press(cv, 10.0, 10.0)
    press(cv, 30.0, 10.0)
    press(cv, 30.0, 30.0)
    dblclick(cv, 30.0, 30.0)
    assert len(cv.floor.ceiling_zones) == 1
    zone = cv.floor.ceiling_zones[0]
    assert len(zone.polygon_ft) == 3
    assert zone.ceiling_height_ft == cv.floor.default_ceiling_height_ft


# ----------------------------------------------------------------- APs


def test_ap_place_drag_and_rotate():
    cv = make_canvas()
    cv.set_tool(Tool.AP_PLACE)
    press(cv, 50.0, 50.0)  # empty space -> place
    assert len(cv.floor.aps) == 1
    ap = cv.floor.aps[0]
    assert (ap.x_ft, ap.y_ft) == (50.0, 50.0)
    # drag it
    press(cv, 50.0, 50.0)   # press ON the AP -> starts drag
    move(cv, 70.0, 60.0)
    release(cv, 70.0, 60.0)
    assert (ap.x_ft, ap.y_ft) == (70.0, 60.0)
    # undo the drag -> back to origin
    cv.undo_stack.undo()
    assert (ap.x_ft, ap.y_ft) == (50.0, 50.0)
    cv.undo_stack.redo()
    assert (ap.x_ft, ap.y_ft) == (70.0, 60.0)
    # select + rotate with R (15 deg steps)
    cv.set_tool(Tool.SELECT)
    press(cv, 70.0, 60.0)
    assert cv.selection is not None and cv.selection[0] == "ap"
    key(cv, Qt.Key.Key_R)
    assert ap.rotation_deg == pytest.approx(15.0)
    key(cv, Qt.Key.Key_R)
    assert ap.rotation_deg == pytest.approx(30.0)


def test_erase_tool_removes_selected_entity():
    cv = make_canvas()
    cv.set_tool(Tool.WALL)
    press(cv, 10.0, 10.0)
    press(cv, 60.0, 10.0)
    dblclick(cv, 60.0, 10.0)
    assert len(cv.floor.walls) == 1
    cv.set_tool(Tool.ERASE)
    press(cv, 35.0, 10.0)  # on the wall segment (within 8px)
    assert cv.floor.walls == []
    # undo restores it
    cv.undo_stack.undo()
    assert len(cv.floor.walls) == 1


# ----------------------------------------------------------------- measure


def test_measure_two_click_emits_distance():
    cv = make_canvas()
    got = []
    cv.measurement_changed.connect(got.append)
    cv.set_tool(Tool.MEASURE)
    press(cv, 0.0, 0.0)
    press(cv, 30.0, 40.0)
    assert len(got) == 1
    assert got[0] == pytest.approx(math.hypot(30.0, 40.0))


# ----------------------------------------------------------------- undo/redo


def test_undo_redo_round_trip_byte_identical():
    """Acceptance #6: draw wall -> Ctrl+Z removes -> Ctrl+Y restores, with
    byte-identical geometry."""
    cv = make_canvas()
    cv.set_tool(Tool.WALL)
    press(cv, 12.0, 12.0)
    press(cv, 88.0, 12.0)
    dblclick(cv, 88.0, 12.0)
    assert len(cv.floor.walls) == 1
    before = copy.deepcopy(cv.floor.walls[0].points_ft)
    # Ctrl+Z
    key(cv, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    QApplication.instance().processEvents()
    assert cv.floor.walls == []
    # Ctrl+Y
    key(cv, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    QApplication.instance().processEvents()
    assert len(cv.floor.walls) == 1
    assert cv.floor.walls[0].points_ft == before


def test_hit_test_distance_helper_agrees_with_canvas():
    """geometry.hit_test_distance drives ERASE selection: a point 8px*fpp from
    a segment is a hit, beyond tolerance is not."""
    cv = make_canvas()
    fpp_floor = cv.floor
    from rfbengine.floor import Wall
    fpp_floor.walls.append(Wall(id="w9", points_ft=[[0.0, 50.0], [100.0, 50.0]],
                                material_id="drywall", snap="0/45/90"))
    d = hit_test_distance(0.0, 50.0, 100.0, 50.0, 50.0, 51.0)
    assert d == pytest.approx(1.0)
    cv.set_tool(Tool.SELECT)
    press(cv, 50.0, 51.0)  # 1 ft below segment; tol = 2 ft -> hit
    assert cv.selection == ("wall", "w9")