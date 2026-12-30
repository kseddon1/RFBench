# SPDX-License-Identifier: MIT
"""MainWindow tests (RFBench M2): undo-stack ownership, dirty routing through
the dispatcher, layer checkboxes, floor switcher, offscreen construction.

IMPORT DISCIPLINE: no module-level PyQt6 import (pytest collects every test
module; engine tests assert ``"PyQt6" not in sys.modules`` in the same
process). Qt symbols bind at RUN time via the autouse fixture.
"""

import os

import numpy as np
import pytest

from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    FloorDesign,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
)

Qt = None
QApplication = None
QEvent = None
QPointF = None
QKeySequence = None
MainWindow = None
CanvasView = None
Tool = None
DirtyDispatcher = None
APTableModel = None
LAYERS = None


@pytest.fixture(autouse=True)
def _qt():
    global Qt, QApplication, QEvent, QPointF, QKeySequence
    global MainWindow, CanvasView, Tool, DirtyDispatcher, APTableModel, LAYERS
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QEvent as _Ev, QPointF as _QPF
    from PyQt6.QtCore import Qt as _Qt
    from PyQt6.QtGui import QKeySequence as _QKS
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.apmodel import APTableModel as _M
    from rfbui.canvas import LAYERS as _L, CanvasView as _CV, Tool as _T
    from rfbui.dispatcher import DirtyDispatcher as _DD
    from rfbui.main import MainWindow as _MW

    app = _QA.instance() or _QA([])
    Qt, QApplication, QEvent, QPointF = _Qt, _QA, _Ev, _QPF
    QKeySequence = _QKS
    MainWindow, CanvasView, Tool = _MW, _CV, _T
    DirtyDispatcher, APTableModel, LAYERS = _DD, _M, _L
    yield


def make_floor(floor_id="f1", name="Floor 1") -> FloorDesign:
    return FloorDesign(
        floor_id=floor_id, name=name,
        calibration=Calibration(width_px=400, height_px=300,
                                feet_per_pixel=0.25, image_sha256="a" * 64),
        view_state=ViewState(),
    )


def make_project(*floors) -> ProjectDesign:
    floors = floors or (make_floor(),)
    return ProjectDesign(site_name="Test Site", floors=list(floors))


def press_key(win, k, mods=None):
    from PyQt6.QtGui import QKeyEvent
    if mods is None:
        mods = Qt.KeyboardModifier.NoModifier
    ev = QKeyEvent(QEvent.Type.KeyPress, k, mods)
    QApplication.instance().sendEvent(win.canvas.viewport(), ev)


# ----------------------------------------------------------------- construction


def test_main_window_constructs_offscreen_with_all_docks():
    win = MainWindow()
    win.show()
    QApplication.instance().processEvents()
    assert win.canvas is not None
    assert win.ap_model is not None
    assert win.floor_combo is not None
    # every layer has a checkbox
    assert set(win.layer_checks) == set(LAYERS)
    win.close()


def test_project_floor_switcher_wires_canvas_and_model():
    f1, f2 = make_floor("f1", "Floor 1"), make_floor("f2", "Floor 2")
    f2.aps.append(APRecord(
        id="ap-x", name="AP X", enabled=True, x_ft=5.0, y_ft=5.0,
        mounting_height_ft=9.0, rotation_deg=0.0, pattern_plane="azimuth",
        bands={b: BandConfig(enabled=(b == "5"),
                             antenna_id=("omni_dipole_2dbi" if b == "5" else ""),
                             channel=(36 if b == "5" else (1 if b == "2.4" else 5)),
                             width_mhz=20) for b in VALID_BANDS},
        tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
        est_phy_mbps=0.0, channel_source="manual",
    ))
    win = MainWindow(project=make_project(f1, f2))
    win.show()
    QApplication.instance().processEvents()
    assert win.floor_combo.count() == 2
    assert win.canvas.floor is f1
    win.floor_combo.setCurrentIndex(1)
    QApplication.instance().processEvents()
    assert win.canvas.floor is f2
    assert win.current_floor is f2


# ----------------------------------------------------------------- dirty routing


def test_geometry_edit_marks_tensor_through_dispatcher():
    """Acceptance #8 support: a geometry edit (wall draw) produces a tensor
    mark; toggling layer checkboxes produces ZERO marks."""
    marks = {"tensor": [], "phy": 0}
    d = DirtyDispatcher()
    win = MainWindow(project=make_project(), dispatcher=d)
    # MainWindow wires its own dispatcher callbacks in __init__; register the
    # observation callbacks afterwards so we see the dispatched marks.
    d.set_callbacks(
        lambda region: marks["tensor"].append(region),
        lambda: marks.__setitem__("phy", marks["phy"] + 1),
    )
    win.show()
    QApplication.instance().processEvents()
    win.canvas.set_tool(Tool.WALL)
    # draw a wall with synthetic mouse events
    from PyQt6.QtCore import QPoint
    from PyQt6.QtGui import QMouseEvent

    def click(x, y, etype=QEvent.Type.MouseButtonPress):
        ev = QMouseEvent(etype, QPointF(x, y), QPointF(x, y),
                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier)
        QApplication.instance().sendEvent(win.canvas.viewport(), ev)

    click(10, 10)
    click(60, 10)
    click(60, 10, QEvent.Type.MouseButtonDblClick)
    QApplication.instance().processEvents()
    assert len(win.canvas.floor.walls) == 1
    win.flush_dirty()
    assert len(marks["tensor"]) == 1
    assert marks["tensor"][0] is None
    assert marks["phy"] == 0

    # layer toggles: visibility only -> zero marks
    before = len(marks["tensor"])
    for layer in LAYERS:
        win.layer_checks[layer].setChecked(False)
        win.layer_checks[layer].setChecked(True)
    win.flush_dirty()
    assert len(marks["tensor"]) == before
    assert marks["phy"] == 0


def test_injectable_recompute_hook_fires_on_tensor_flush():
    """The recompute hook is injectable; MainWindow's default hook computes the
    signal tensor and renders the heatmap layer."""
    calls = []
    win = MainWindow(project=make_project(), recompute=lambda region: calls.append(region))
    win.show()
    QApplication.instance().processEvents()
    win.canvas.set_tool(Tool.AP_PLACE)
    from PyQt6.QtCore import QPointF as _P, Qt as _Qt2
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, _P(50, 50), _P(50, 50),
                     _Qt2.MouseButton.LeftButton, _Qt2.MouseButton.LeftButton,
                     _Qt2.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(win.canvas.viewport(), ev)
    QApplication.instance().processEvents()
    assert len(win.canvas.floor.aps) == 1
    win.flush_dirty()
    assert calls == [None]  # AP add -> full-floor recompute


def test_default_recompute_renders_heatmap():
    """With no injected hook, the dispatcher callback computes the propagation
    tensor and renders it as the heatmap layer (real engine output)."""
    win = MainWindow(project=make_project())
    win.show()
    QApplication.instance().processEvents()
    win.canvas.set_tool(Tool.AP_PLACE)
    from PyQt6.QtCore import QPointF as _P, Qt as _Qt2
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, _P(50, 50), _P(50, 50),
                     _Qt2.MouseButton.LeftButton, _Qt2.MouseButton.LeftButton,
                     _Qt2.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(win.canvas.viewport(), ev)
    QApplication.instance().processEvents()
    win.flush_dirty()
    # one AP -> tensor (grid_y, grid_x, 1) rendered onto the heatmap layer
    assert len(win.canvas._layer_items["heatmap"]) == 1


# ----------------------------------------------------------------- undo/redo


def test_ctrl_z_ctrl_y_round_trip_through_main_window():
    """Acceptance #6 at the MainWindow level: draw wall -> Ctrl+Z removes ->
    Ctrl+Y restores,    byte-identical geometry."""
    win = MainWindow(project=make_project())
    win.show()
    QApplication.instance().processEvents()
    win.canvas.set_tool(Tool.WALL)
    from PyQt6.QtCore import QPointF as _P
    from PyQt6.QtGui import QMouseEvent

    def click(x, y, etype=QEvent.Type.MouseButtonPress):
        ev = QMouseEvent(etype, _P(x, y), _P(x, y),
                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier)
        QApplication.instance().sendEvent(win.canvas.viewport(), ev)

    click(12, 12)
    click(88, 12)
    click(88, 12, QEvent.Type.MouseButtonDblClick)
    QApplication.instance().processEvents()
    assert len(win.canvas.floor.walls) == 1
    before = win.canvas.floor.walls[0].points_ft
    press_key(win, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    QApplication.instance().processEvents()
    assert win.canvas.floor.walls == []
    press_key(win, Qt.Key.Key_Y, Qt.KeyboardModifier.ControlModifier)
    QApplication.instance().processEvents()
    assert len(win.canvas.floor.walls) == 1
    assert win.canvas.floor.walls[0].points_ft == before


def test_main_window_owns_single_undo_stack_shared_with_model():
    """The canvas and the AP table model edit through ONE QUndoStack."""
    win = MainWindow(project=make_project())
    win.show()
    QApplication.instance().processEvents()
    stack = win.undo_stack
    assert win.canvas.undo_stack is stack
    # AP add via canvas pushes onto the shared stack
    win.canvas.set_tool(Tool.AP_PLACE)
    from PyQt6.QtCore import QPointF as _P
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, _P(50, 50), _P(50, 50),
                     Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(win.canvas.viewport(), ev)
    QApplication.instance().processEvents()
    assert stack.count() == 1
    assert win.ap_model.rowCount() == 1
    # undo the AP add through the stack -> model empties
    stack.undo()
    QApplication.instance().processEvents()
    assert win.ap_model.rowCount() == 0


# ----------------------------------------------------------------- layers


def test_layer_checkboxes_toggle_visibility_only():
    """Acceptance #8: toggling every checkbox off/on leaves floor geometry and
    the dispatcher call count unchanged (zero marks)."""
    marks = {"tensor": [], "phy": 0}
    d = DirtyDispatcher()
    d.set_callbacks(
        lambda region: marks["tensor"].append(region),
        lambda: marks.__setitem__("phy", marks["phy"] + 1),
    )
    floor = make_floor()
    win = MainWindow(dispatcher=d)
    win.set_project(make_project(floor))
    win.show()
    QApplication.instance().processEvents()
    geom_before = [(w.id, w.points_ft) for w in floor.walls]
    ap_before = [(a.id, a.x_ft, a.y_ft) for a in floor.aps]

    for layer in LAYERS:
        win.layer_checks[layer].setChecked(False)
    QApplication.instance().processEvents()
    for layer in LAYERS:
        assert not win.canvas.layer_visible(layer)
    for layer in LAYERS:
        win.layer_checks[layer].setChecked(True)
    QApplication.instance().processEvents()
    for layer in LAYERS:
        assert win.canvas.layer_visible(layer)

    win.flush_dirty()
    assert marks["tensor"] == []
    assert marks["phy"] == 0
    assert [(w.id, w.points_ft) for w in floor.walls] == geom_before
    assert [(a.id, a.x_ft, a.y_ft) for a in floor.aps] == ap_before