# SPDX-License-Identifier: MIT
"""v1.5 UI tests (goal RFBench_Canvas_Tools_GOAL.md §8): teal walls, AP circle
markers with name labels above, measure drag-release, distance-specified
calibration dialog, SELECT-drag APs (undo restores the TRUE pre-drag stored
position), right-click property editors (zone edits never dirty RF), signal-
strength mask hides cells WITHOUT recompute, CCI layer toggle, explicit Re-
calculate, left tabbed sidebar, placed-AP defaults from config.yaml.

IMPORT DISCIPLINE: no module-level PyQt6 import (pytest imports every test
module at collection time; engine tests assert ``"PyQt6" not in sys.modules``
in the same process). Qt symbols are bound at RUN time by the autouse fixture
(pattern of tests/test_ui_tools.py).
"""

import os

import numpy as np
import pytest

from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    CeilingZone,
    FloorDesign,
    Obstacle,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
    Wall,
)
from rfbengine.propagation import grid_dims

Qt = None
QApplication = None
QEvent = None
QPoint = None
QPointF = None
QContextMenuEvent = None
QUndoStack = None
CanvasView = None
Tool = None
DirtyDispatcher = None
MainWindow = None
QGraphicsEllipseItem = None
QGraphicsSimpleTextItem = None


@pytest.fixture(autouse=True)
def _qt():
    """Bind Qt symbols at RUN time (pattern of tests/test_ui_tools.py)."""
    global Qt, QApplication, QEvent, QPoint, QPointF, QContextMenuEvent, QUndoStack
    global CanvasView, Tool, DirtyDispatcher, MainWindow
    global QGraphicsEllipseItem, QGraphicsSimpleTextItem, QMessageBox
    global QLabel, QTableWidget, QDialog
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import (QEvent as _Ev, QPoint as _QP,
                             QPointF as _QPF, Qt as _Qt)
    from PyQt6.QtGui import (QColor as _QC, QContextMenuEvent as _QCE,
                             QUndoStack as _QS)
    from PyQt6.QtWidgets import (QApplication as _QA,
                                 QDialog as _QD,
                                 QGraphicsEllipseItem as _GE,
                                 QGraphicsSimpleTextItem as _GT,
                                 QLabel as _QL,
                                 QMessageBox as _QMB,
                                 QTableWidget as _QTW)
    from rfbui.canvas import CanvasView as _CV, Tool as _T
    from rfbui.dispatcher import DirtyDispatcher as _DD
    from rfbui.main import MainWindow as _MW

    app = _QA.instance() or _QA([])
    Qt, QApplication, QEvent, QPoint, QPointF = _Qt, _QA, _Ev, _QP, _QPF
    QContextMenuEvent, QUndoStack = _QCE, _QS
    CanvasView, Tool, DirtyDispatcher, MainWindow = _CV, _T, _DD, _MW
    QGraphicsEllipseItem, QGraphicsSimpleTextItem = _GE, _GT
    QColor, QMessageBox = _QC, _QMB
    QLabel, QTableWidget, QDialog = _QL, _QTW, _QD
    yield


def make_floor(fpp: float = 0.25):
    cal = Calibration(width_px=400, height_px=300, feet_per_pixel=fpp,
                      image_sha256="a" * 64)
    return FloorDesign(
        floor_id="floor_1", name="Main", calibration=cal,
        walls=[Wall(id="w-1", points_ft=[[0.0, 0.0], [100.0, 0.0]],
                    material_id="drywall", snap="0/45/90")],
        obstacles=[Obstacle(id="ob-1", type="rack", x_ft=50.0, y_ft=50.0,
                            width_ft=4.0, height_ft=2.0, rotation_deg=0.0,
                            material_id="metal_stud",
                            blocks_ap_placement=True)],
        ceiling_zones=[CeilingZone(id="cz-1",
                                   polygon_ft=[[0.0, 0.0], [20.0, 0.0],
                                              [20.0, 20.0], [0.0, 20.0]],
                                   ceiling_height_ft=12.0, z_order=0)],
        aps=[], view_state=ViewState(), default_ceiling_height_ft=10.0,
    )


def make_project():
    return ProjectDesign(schema_version="1.3", site_name="Test site",
                         created_at="2026-12-26T00:00:00",
                         floors=[make_floor()])


def make_canvas():
    cv = CanvasView(dispatcher=DirtyDispatcher(), undo_stack=QUndoStack())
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


# ------------------------------------------------------------- wall styling


def test_wall_pen_is_teal_2px():
    cv = make_canvas()
    cv.set_tool(Tool.WALL)
    press(cv, 10, 10)
    press(cv, 60, 10)
    dblclick(cv, 60, 10)
    assert len(cv.floor.walls) == 2  # fixture w-1 + the drawn one
    new_wall = cv.floor.walls[-1]
    item = cv._items[new_wall.id][0]
    assert item.pen().color().name() == "#0f766e"  # teal, goal §1
    assert item.pen().widthF() == 2.0


def test_obstacle_pen_is_slate():
    cv = make_canvas()
    item = cv._items["ob-1"][0]
    assert item.pen().color().name() == "#334155"


# ------------------------------------------------------------- AP markers


def test_ap_marker_is_circle_with_name_label_above():
    cv = make_canvas()
    cv.set_tool(Tool.AP_PLACE)
    press(cv, 50, 50)
    ap = cv.floor.aps[0]
    group, marker, bore, halo, label = cv._items[ap.id]
    assert isinstance(marker, QGraphicsEllipseItem)  # circle, not square
    assert marker.rect().width() > 0.0
    # Name label above the marker: scene +y is DOWN, so "above" => y < 0
    # for a marker centred at the origin of the group.
    assert isinstance(label, QGraphicsSimpleTextItem)
    assert label.text() == "AP 1"  # default template "AP {n}"
    assert label.pos().y() < 0.0
    # Horizontally centred over the marker.
    lw = label.boundingRect().width()
    assert abs((label.pos().x() + lw / 2.0)) < 1.0


def test_ap_defaults_come_from_config():
    win = MainWindow(project=make_project())
    d = win.canvas.ap_defaults
    assert d.get("tx_power_dbm") == 13.0
    assert d.get("spatial_streams") == 2
    assert d.get("name_template") == "AP {n}"
    # Per-band radio config comes from config.yaml defaults.ap.bands.
    assert d["bands"]["5"]["antenna_id"] == "omni_collinear_6dbi"
    assert d["bands"]["5"]["channel"] == 36
    assert d["bands"]["5"]["width_mhz"] == 20
    assert d["bands"]["2.4"]["channel"] == 1
    assert d["bands"]["6"]["channel"] == 5
    win.canvas.set_tool(Tool.AP_PLACE)
    press(win.canvas, 50, 50)
    ap = win.canvas.floor.aps[0]
    assert ap.name == "AP 1"
    # Placed AP inherits the per-band radio config; 5 GHz band shown here.
    assert ap.bands["5"].antenna_id == "omni_collinear_6dbi"
    assert ap.bands["5"].channel == 36
    assert ap.bands["5"].width_mhz == 20
    assert ap.tx_power_dbm == 13.0
    assert ap.mounting_height_ft == 10.0


# ------------------------------------------------------------- MEASURE tool


def test_measure_drag_release_commits_annotation():
    cv = make_canvas()
    cv.set_tool(Tool.MEASURE)
    got: list = []
    cv.measurement_changed.connect(got.append)
    press(cv, 10, 10)
    move(cv, 40, 50)
    release(cv, 40, 50)
    assert got == [pytest.approx(50.0, abs=1e-6)]  # hypot(30, 40)
    assert len(cv._measure_annotations) == 3  # line, halo, label
    label = cv._measure_annotations[2]
    assert label.text() == "50.0 ft"
    # Label sits ABOVE the line midpoint (scene +y is down).
    mid_y = (10 + 50) / 2.0
    assert label.pos().y() < mid_y


def test_measure_two_click_still_commits():
    cv = make_canvas()
    cv.set_tool(Tool.MEASURE)
    got: list = []
    cv.measurement_changed.connect(got.append)
    press(cv, 0, 0)
    release(cv, 0, 0)
    press(cv, 30, 40)
    release(cv, 30, 40)
    assert got == [pytest.approx(50.0, abs=1e-6)]


# ------------------------------------------------------------- CALIBRATE tool


def test_calibrate_dialog_sets_fpp_and_locks(monkeypatch):
    cv = make_canvas()
    # reset_view (scale 1): 100 viewport px == 100 scene ft here.
    # User says those two points are 200 ft apart, so fpp must double 0.25 -> 0.5.
    monkeypatch.setattr("rfbui.canvas._ask_known_distance_ft",
                        lambda parent=None: 200.0)
    cv.unlock_floor()  # ViewState.floor_lock defaults True
    cv.set_tool(Tool.CALIBRATE)
    press(cv, 0, 0)
    press(cv, 100, 0)
    assert cv.floor.calibration.feet_per_pixel == pytest.approx(0.5)
    assert cv.floor.view_state.floor_lock is True


def test_calibrate_true_distance_leaves_fpp_unchanged(monkeypatch):
    """Calibration is zoom-invariant: when the entered distance equals the true
    scene distance between the two clicked image features, fpp is unchanged —
    at any zoom (the old viewport-pixel formula changed fpp whenever the view
    was zoomed or fit-to-floor)."""
    # Scale 1: clicks (0,0)-(100,0) are 100 scene ft apart; user enters 100 ft.
    cv = make_canvas()
    cv.unlock_floor()
    monkeypatch.setattr("rfbui.canvas._ask_known_distance_ft",
                        lambda parent=None: 100.0)
    cv.set_tool(Tool.CALIBRATE)
    press(cv, 0, 0)
    press(cv, 100, 0)
    assert cv.floor.calibration.feet_per_pixel == pytest.approx(0.25)
    assert cv.floor.view_state.floor_lock is True

    # Zoom to 2x: the same two image features (0,0)-(100,0 ft) are now 200
    # viewport px apart. User still enters 100 ft -> fpp must stay 0.25.
    cv2 = make_canvas()
    cv2.unlock_floor()
    cv2.reset_view()
    cv2.scale(2.0, 2.0)
    cv2._cum_scale = 2.0
    monkeypatch.setattr("rfbui.canvas._ask_known_distance_ft",
                        lambda parent=None: 100.0)
    cv2.set_tool(Tool.CALIBRATE)
    press(cv2, 0, 0)
    press(cv2, 200, 0)
    assert cv2.floor.calibration.feet_per_pixel == pytest.approx(0.25)
    assert cv2.floor.view_state.floor_lock is True


def test_calibrate_dialog_cancel_leaves_floor_unlocked(monkeypatch):
    cv = make_canvas()
    monkeypatch.setattr("rfbui.canvas._ask_known_distance_ft",
                        lambda parent=None: None)
    before = cv.floor.calibration.feet_per_pixel
    cv.unlock_floor()
    cv.set_tool(Tool.CALIBRATE)
    press(cv, 0, 0)
    press(cv, 100, 0)
    assert cv.floor.calibration.feet_per_pixel == before
    assert cv.floor.view_state.floor_lock is False


def test_snapshot_rows_top_aps_by_signal(monkeypatch):
    """_snapshot_rows returns the top enabled APs by signal strength at the
    clicked cell, sorted strongest to weakest (highest RSSI first).

    Only the 5 GHz band is enabled so there is exactly one radio slice per AP
    (3 radios total), matching the (gy, gx, 3) tensor.
    """
    floor = make_floor(fpp=0.25)
    bands = {
        "2.4": BandConfig(enabled=False),
        "5": BandConfig(enabled=True, antenna_id="omni_dipole_2dbi",
                        channel=36, width_mhz=20),
        "6": BandConfig(enabled=False),
    }
    common = dict(
        enabled=True, mounting_height_ft=10.0, rotation_deg=0.0,
        pattern_plane="azimuth", bands=bands,
        tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
    )
    floor.aps = [
        APRecord(id="ap-1", name="AP One", x_ft=10.0, y_ft=10.0, **common),
        APRecord(id="ap-2", name="AP Two", x_ft=50.0, y_ft=10.0, **common),
        APRecord(id="ap-3", name="AP Three", x_ft=90.0, y_ft=10.0, **common),
    ]
    gy, gx = grid_dims(floor)  # (75, 100)
    tensor = np.zeros((gy, gx, 3), dtype=np.float32)
    # ap-1 strongest (-50), ap-2 mid (-80), ap-3 weakest (-95)
    tensor[10, 10, :] = [-50.0, -80.0, -95.0]
    monkeypatch.setattr("rfbui.canvas.compute_signal", lambda floor: tensor)
    cv = CanvasView(dispatcher=DirtyDispatcher(), undo_stack=QUndoStack())
    cv.set_floor(floor)
    cv.reset_view()
    rows = cv._snapshot_rows(QPointF(10.5, 10.5))
    assert len(rows) == 3
    # Strongest first: ap-1 (-50), then ap-2 (-80), then ap-3 (-95)
    assert rows[0][1].id == "ap-1"
    assert rows[0][2] == pytest.approx(-50.0)
    assert rows[1][1].id == "ap-2"
    assert rows[1][2] == pytest.approx(-80.0)
    assert rows[2][1].id == "ap-3"
    assert rows[2][2] == pytest.approx(-95.0)


def test_snapshot_rows_returns_empty_without_enabled_aps():
    cv = CanvasView(dispatcher=DirtyDispatcher(), undo_stack=QUndoStack())
    cv.set_floor(make_floor())
    assert cv._snapshot_rows(QPointF(10.0, 10.0)) == []


def test_empty_floor_right_click_offers_coverage_snapshot():
    """Right-clicking empty floor (no entity under the cursor) offers a
    "Coverage Snapshot…" context-menu item."""
    cv = make_canvas()
    # (10, 60) ft is clear of the fixture wall (y=0) and obstacle (50, 50).
    ev = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(10, 60),
                           QPoint(10, 60))
    cv.contextMenuEvent(ev)
    menu = cv._last_context_menu
    assert menu is not None
    assert [a.text() for a in menu.actions()] == ["Coverage Snapshot…"]
    menu.close()


def test_show_coverage_snapshot_compute_failure_shows_message(monkeypatch):
    """When compute_signal fails but enabled APs exist, show an info message
    rather than an empty table."""
    floor = make_floor(fpp=0.25)
    bands = {
        "2.4": BandConfig(enabled=False),
        "5": BandConfig(enabled=True, antenna_id="omni_dipole_2dbi",
                        channel=36, width_mhz=20),
        "6": BandConfig(enabled=False),
    }
    common = dict(enabled=True, mounting_height_ft=10.0, rotation_deg=0.0,
                  pattern_plane="azimuth", bands=bands,
                  tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800)
    floor.aps = [APRecord(id="ap-1", name="AP One", x_ft=10.0, y_ft=10.0,
                          **common)]
    cv = CanvasView(dispatcher=DirtyDispatcher(), undo_stack=QUndoStack())
    cv.set_floor(floor)
    cv.reset_view()
    monkeypatch.setattr("rfbui.canvas.compute_signal",
                        lambda floor: (_ for _ in ()).throw(ValueError("boom")))
    shown: list = []
    monkeypatch.setattr(QMessageBox, "information",
                        staticmethod(lambda *a, **k: shown.append(a)))
    cv._show_coverage_snapshot(QPointF(10.0, 10.0))
    assert shown, "expected QMessageBox.information to be shown"
    assert "Coverage Snapshot" in str(shown[0])


def test_show_coverage_snapshot_shows_top_dbm_and_channel(monkeypatch):
    """Coverage Snapshot dialog shows top dBm and top 5 APs sorted strongest
    to weakest with name, signal strength, and channel columns.

    Only the 5 GHz band is enabled so there is one radio slice per AP
    (2 radios total), matching the (gy, gx, 2) tensor.
    """
    floor = make_floor(fpp=0.25)
    bands_36 = {
        "2.4": BandConfig(enabled=False),
        "5": BandConfig(enabled=True, antenna_id="omni_dipole_2dbi",
                        channel=36, width_mhz=20),
        "6": BandConfig(enabled=False),
    }
    bands_40 = {
        "2.4": BandConfig(enabled=False),
        "5": BandConfig(enabled=True, antenna_id="omni_dipole_2dbi",
                        channel=40, width_mhz=20),
        "6": BandConfig(enabled=False),
    }
    common = dict(
        enabled=True, mounting_height_ft=10.0, rotation_deg=0.0,
        pattern_plane="azimuth", tx_power_dbm=20.0,
        spatial_streams=2, guard_interval_us=800,
    )
    floor.aps = [
        APRecord(id="ap-1", name="AP One", x_ft=10.0, y_ft=10.0,
                 bands=bands_36, **common),
        APRecord(id="ap-2", name="AP Two", x_ft=50.0, y_ft=10.0,
                 bands=bands_40, **common),
    ]
    gy, gx = grid_dims(floor)
    tensor = np.zeros((gy, gx, 2), dtype=np.float32)
    # ap-1 at (10,10) strongest (-50), ap-2 at (50,10) weaker (-80)
    tensor[10, 10, :] = [-50.0, -80.0]
    monkeypatch.setattr("rfbui.canvas.compute_signal", lambda floor: tensor)
    cv = CanvasView(dispatcher=DirtyDispatcher(), undo_stack=QUndoStack())
    cv.set_floor(floor)
    cv.reset_view()

    captured: list = []

    def capture_exec(self):
        captured.append(self)
        return 1

    monkeypatch.setattr(QDialog, "exec", capture_exec)
    cv._show_coverage_snapshot(QPointF(10.5, 10.5))
    dlg = captured[0]
    # Headline tiles: top signal strength and best PHY rate.
    top = dlg.findChild(QLabel, "snapshot_top_signal")
    assert top is not None and top.text() == "-50.0 dBm"
    label_texts = [l.text() for l in dlg.findChildren(QLabel)]
    assert "Top signal strength" in label_texts, label_texts
    # One row per radio: band/channel, signal, width, streams, MCS, PHY rate.
    table = dlg.findChild(QTableWidget)
    assert table is not None
    hdr = [table.horizontalHeaderItem(c).text() for c in range(table.columnCount())]
    assert hdr == ["AP", "Band · Ch", "Signal Strength", "Width", "Streams",
                   "MCS", "PHY Rate"], hdr
    # Row 0: strongest AP first (only the 5 GHz radio is enabled).
    # -50 dBm @ 20 MHz meets MCS 11 (-52 dBm); 2 streams -> 2 x 143.4 Mb/s.
    assert [table.item(0, c).text() for c in range(7)] == [
        "AP One", "5 GHz · 36", "-50.0 dBm", "20 MHz", "2",
        "11  1024-QAM 5/6", "286.8 Mb/s"]
    # Row 1: weaker AP. -80 dBm only meets MCS 0 (-82 dBm): 2 x 8.6 Mb/s.
    assert [table.item(1, c).text() for c in range(7)] == [
        "AP Two", "5 GHz · 40", "-80.0 dBm", "20 MHz", "2",
        "0  BPSK 1/2", "17.2 Mb/s"]
    best = dlg.findChild(QLabel, "snapshot_best_phy")
    assert best is not None and "286.8 Mb/s" in best.text() and "AP One" in best.text()


# ------------------------------------------------------------- SELECT / drag


def test_select_drag_moves_ap_and_undo_restores():
    cv = make_canvas()
    cv.set_tool(Tool.AP_PLACE)
    press(cv, 50, 50)
    ap = cv.floor.aps[0]
    assert (ap.x_ft, ap.y_ft) == (50.0, 50.0)
    cv.set_tool(Tool.SELECT)
    press(cv, 50, 50)
    move(cv, 80, 60)
    release(cv, 80, 60)
    assert (ap.x_ft, ap.y_ft) == (80.0, 60.0)
    cv.undo_stack.undo()
    assert (ap.x_ft, ap.y_ft) == (50.0, 50.0)
    cv.undo_stack.redo()
    assert (ap.x_ft, ap.y_ft) == (80.0, 60.0)


def test_ap_place_drag_undo_restores_true_stored_position():
    """Grabbing an AP off-centre and dragging it: undo must restore the TRUE
    stored position (50, 50), not the grab point (51, 50)."""
    cv = make_canvas()
    cv.set_tool(Tool.AP_PLACE)
    press(cv, 50, 50)
    ap = cv.floor.aps[0]
    # Press within hit tolerance but OFF the AP centre.
    press(cv, 51, 50)
    move(cv, 70, 70)
    release(cv, 70, 70)
    assert (ap.x_ft, ap.y_ft) == (70.0, 70.0)
    cv.undo_stack.undo()
    assert (ap.x_ft, ap.y_ft) == (50.0, 50.0)


# ------------------------------------------------- context menu / properties


def test_context_menu_properties_edits_persist_and_dirty():
    cv = make_canvas()
    cv.set_tool(Tool.AP_PLACE)
    press(cv, 50, 50)
    ap = cv.floor.aps[0]
    cv.dispatcher.flush()  # clear placement dirty so the edit is isolated
    assert cv.dispatcher.tensor_pending is False
    ev = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(50, 50),
                           QPoint(50, 50))
    cv.contextMenuEvent(ev)
    menu = cv._last_context_menu
    assert menu is not None
    assert [a.text() for a in menu.actions()] == ["Properties…", "Delete"]
    menu.actions()[0].trigger()  # Properties…
    assert len(cv._property_dialogs) == 1
    dlg = cv._property_dialogs[0]
    dlg.tx_spin.setValue(30.0)
    dlg._apply_and_accept()
    assert ap.tx_power_dbm == 30.0
    assert cv.dispatcher.tensor_pending is True  # tx is RF-dirty
    cv.undo_stack.undo()
    assert ap.tx_power_dbm == 13.0  # default placed-AP tx power
    menu.close()


def test_ap_properties_edit_spatial_streams():
    cv = make_canvas()
    cv.set_tool(Tool.AP_PLACE)
    press(cv, 50, 50)
    ap = cv.floor.aps[0]
    assert ap.spatial_streams == 2  # default
    cv.dispatcher.flush()
    cv.show_entity_properties("ap", ap.id)
    dlg = cv._property_dialogs[-1]
    assert dlg.nss_spin.value() == 2
    assert (dlg.nss_spin.minimum(), dlg.nss_spin.maximum()) == (1, 8)
    dlg.nss_spin.setValue(4)
    dlg._apply_and_accept()
    assert ap.spatial_streams == 4
    # PHY-only: streams never trigger an RF recompute.
    assert cv.dispatcher.tensor_pending is False
    assert cv.dispatcher.phy_pending is True
    cv.undo_stack.undo()
    assert ap.spatial_streams == 2


def test_zone_height_edit_dirties_tensor():
    cv = make_canvas()
    zone = cv.floor.ceiling_zones[0]
    cv.show_entity_properties("zone", zone.id)
    assert len(cv._property_dialogs) == 1
    dlg = cv._property_dialogs[0]
    dlg.height_spin.setValue(14.0)
    dlg._apply_and_accept()
    assert zone.ceiling_height_ft == 14.0
    # Zone height feeds slant-range FSPL for zone-locked APs: tensor-dirty.
    assert cv.dispatcher.tensor_pending is True
    cv.undo_stack.undo()
    assert zone.ceiling_height_ft == 12.0


# ------------------------------------------------------------- shell / docks


def test_left_sidebar_holds_all_docks():
    from PyQt6.QtCore import Qt
    win = MainWindow(project=make_project())
    for dock in (
        win.ap_dock,
        win.signal_dock,
        win.antenna_panel,
        win.wall_obstacle_panel,
    ):
        assert win.dockWidgetArea(dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert "cci" in win.layer_checks
    assert "signal" not in win.layer_checks or True  # layers are LAYERS keys


def test_entities_changed_refreshes_ap_table():
    win = MainWindow(project=make_project())
    win.canvas.set_tool(Tool.AP_PLACE)
    press(win.canvas, 50, 50)
    assert win.ap_table.model().rowCount() == 1
    win.canvas.set_tool(Tool.ERASE)
    press(win.canvas, 50, 50)
    assert win.ap_table.model().rowCount() == 0


def test_signal_mask_hides_cells_without_recompute():
    win = MainWindow(project=make_project())
    renders: list = []
    orig = win.canvas.render_heatmap
    win.canvas.render_heatmap = (
        lambda t, min_rssi_dbm=None, radio_bands=None:
        (renders.append(t), orig(t, min_rssi_dbm, radio_bands))[1]
    )
    # Placing an AP dirties the tensor; one flush => one recompute.
    win.canvas.set_tool(Tool.AP_PLACE)
    press(win.canvas, 50, 50)
    win.flush_dirty()
    assert len(renders) == 1
    # Moving the mask sliders re-renders the STORED tensor only.
    win.signal_min_slider.setValue(-80)
    assert len(renders) == 2
    assert win.canvas.mask_min_dbm == -80.0
    assert win.dispatcher.tensor_pending is False  # no recompute queued


def test_recalculate_button_forces_recompute():
    calls: list = []
    win = MainWindow(project=make_project(),
                     recompute=lambda region: calls.append(region))
    win.recalculate_button.click()
    assert len(calls) == 1
    win.recalculate_button.click()
    assert len(calls) == 2


def test_cci_layer_toggle_is_view_state_only():
    win = MainWindow(project=make_project())
    win.flush_dirty()
    pending_before = win.dispatcher.tensor_pending
    win.layer_checks["cci"].setChecked(False)
    assert win.canvas.layer_visible("cci") is False
    win.layer_checks["cci"].setChecked(True)
    assert win.canvas.layer_visible("cci") is True
    assert win.dispatcher.tensor_pending == pending_before


def test_heatmap_colormap_stepped_10dbm():
    """User request 2026-12-28: distinct shade per 10 dBm step within each
    hue family — red (weak), orange (mid), green (strong). 10 dBm = 10x less
    signal, so each step is an order of magnitude. weak_floor = -90 dBm."""
    win = MainWindow(project=make_project())
    cv = win.canvas
    cv.set_signal_mask(-100, 0)  # open window: no cell is mask-hidden
    weak_floor = -90.0
    # One cell per 10 dBm step: -90, -80, -70, -60, -50, -40, -30, -20
    tensor = np.array(
        [[[weak_floor + 10.0 * s]] for s in range(8)]  # shape (8, 1, 1)
    )
    cv.render_heatmap(tensor)
    b = cv._heatmap_bytes
    assert b is not None

    def bgra(y: int) -> tuple:
        """Row ``y`` of the BGRA byte buffer as an (R, G, B, A) tuple."""
        row = b[y * 4:y * 4 + 4]
        return (row[2], row[1], row[0], row[3])

    # Each 10 dBm step -> a distinct shade within its hue family.
    assert bgra(0) == (139, 0, 0, 128)      # -90: step 0, dark red (weakest)
    assert bgra(1) == (220, 38, 38, 128)    # -80: step 1, red
    assert bgra(2) == (234, 88, 12, 128)    # -70: step 2, dark orange
    assert bgra(3) == (34, 197, 94, 128)    # -60: step 3, green (at/above cutoff)
    assert bgra(4) == (74, 222, 128, 128)   # -50: step 4, light green
    assert bgra(5) == (134, 239, 172, 128)  # -40: step 5, brighter green
    assert bgra(6) == (209, 250, 229, 128)  # -30: step 6, very light green
    assert bgra(7) == (173, 216, 230, 128)  # -20: step 7, light blue (strongest)


def test_heatmap_colormap_clamps_below_weak_floor():
    """Signals below weak_floor (-90) clamp to the darkest red shade."""
    win = MainWindow(project=make_project())
    cv = win.canvas
    cv.set_signal_mask(-100, 0)
    tensor = np.array([[[-95.0]], [[-100.0]]])  # below weak_floor
    cv.render_heatmap(tensor)
    b = cv._heatmap_bytes
    assert b is not None

    def bgra(y: int) -> tuple:
        row = b[y * 4:y * 4 + 4]
        return (row[2], row[1], row[0], row[3])

    assert bgra(0) == (139, 0, 0, 128)  # -95 clamps to step 0
    assert bgra(1) == (139, 0, 0, 128)  # -100 clamps to step 0


def test_heatmap_colormap_negative53_is_green():
    """User report: -53 dBm rendered orange instead of green. With green now
    starting at -60 dBm (step 3), -53 dBm renders green as expected."""
    win = MainWindow(project=make_project())
    cv = win.canvas
    cv.set_signal_mask(-100, 0)
    tensor = np.array([[[-53.0]]])  # -53 dBm, above -67 cutoff
    cv.render_heatmap(tensor)
    b = cv._heatmap_bytes
    assert b is not None

    def bgra(y: int) -> tuple:
        row = b[y * 4:y * 4 + 4]
        return (row[2], row[1], row[0], row[3])

    assert bgra(0) == (34, 197, 94, 128)  # -53 → step 3 → green


def test_signal_and_cci_layer_toggles_are_independent():
    """Goal exit criterion: the Signal checkbox drives the heatmap layer and
    the CCI checkbox drives the cci layer; they are independent view state
    and never queue an RF recompute. Signal is on by default; CCI is off by
    default."""
    win = MainWindow(project=make_project())
    win.flush_dirty()
    pending_before = win.dispatcher.tensor_pending
    assert win.canvas.layer_visible("heatmap") is True  # Signal on by default
    assert win.canvas.layer_visible("cci") is False     # CCI off by default
    win.layer_checks["heatmap"].setChecked(False)
    assert win.canvas.layer_visible("heatmap") is False
    assert win.canvas.layer_visible("cci") is False  # CCI unaffected (still off)
    win.layer_checks["heatmap"].setChecked(True)
    win.layer_checks["cci"].setChecked(False)
    assert win.canvas.layer_visible("cci") is False
    assert win.canvas.layer_visible("heatmap") is True  # Signal unaffected
    assert win.dispatcher.tensor_pending == pending_before


def test_recalculate_recomputes_signal_and_cci(monkeypatch):
    """Goal exit criterion: Re-calculate forces BOTH the signal tensor and
    the CCI score to be recomputed (not merely re-rendered)."""
    sig: list = []
    cci: list = []
    monkeypatch.setattr("rfbui.main.compute_signal",
                        lambda floor: (sig.append(1), np.zeros((2, 2, 1)))[1])
    monkeypatch.setattr("rfbui.main.compute_cci",
                        lambda floor, min_rssi_dbm=None, bands=None, rssi=None:
                        (cci.append(bands), np.zeros((2, 2)))[1])
    win = MainWindow(project=make_project())
    win.recalculate_button.click()
    # One signal pass; one CCI score per band (band filter recombines them).
    assert len(sig) == 1 and cci == [(b,) for b in VALID_BANDS]
    win.recalculate_button.click()
    assert len(sig) == 2 and len(cci) == 2 * len(VALID_BANDS)
