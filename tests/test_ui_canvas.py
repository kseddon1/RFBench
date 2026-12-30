# SPDX-License-Identifier: MIT
"""CanvasView tests (RFBench M2): view transform, floor_lock, layer toggles,
heatmap, offscreen render smoke.

IMPORT DISCIPLINE: this module must NOT import PyQt6 (or rfbui.canvas /
rfbui.apmodel / tests.ui_qapp) at module level. pytest imports every test
module during COLLECTION, and the engine wave-1/2 tests assert
``"PyQt6" not in sys.modules`` in the same process; a collection-time Qt
import would fail those assertions. Qt symbols are bound lazily by the
autouse ``_qt`` fixture at test RUN time (same pattern as
tests/test_ui_apmodel.py).
"""

import copy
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
    VALID_BANDS,
    ViewState,
    Wall,
)

# Qt-dependent names, bound at test RUN time (see module docstring).
Qt = None
QApplication = None
QPointF = None
QPoint = None
QEvent = None
QWheelEvent = None
QKeySequence = None
CanvasView = None
Tool = None
DirtyDispatcher = None
LAYERS = None
QUndoStack = None


@pytest.fixture(autouse=True)
def _qt():
    """Bind Qt + rfbui names into this module's globals at runtime."""
    global Qt, QApplication, QPointF, QPoint, QEvent, QWheelEvent, QKeySequence
    global CanvasView, Tool, DirtyDispatcher, LAYERS, QUndoStack
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QEvent as _Ev, QPoint as _QP, QPointF as _QPF
    from PyQt6.QtCore import Qt as _Qt
    from PyQt6.QtGui import QKeySequence as _QKS, QUndoStack as _QS
    from PyQt6.QtGui import QWheelEvent as _QWE
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.canvas import LAYERS as _L, CanvasView as _CV, Tool as _T
    from rfbui.dispatcher import DirtyDispatcher as _DD

    app = _QA.instance() or _QA([])
    Qt, QApplication, QPointF, QPoint, QEvent = _Qt, _QA, _QPF, _QP, _Ev
    QWheelEvent, QKeySequence, QUndoStack = _QWE, _QKS, _QS
    CanvasView, Tool, DirtyDispatcher, LAYERS = _CV, _T, _DD, _L
    yield


# ----------------------------------------------------------------- builders


def make_floor(fpp: float = 0.25) -> FloorDesign:
    return FloorDesign(
        floor_id="f1",
        name="Floor 1",
        calibration=Calibration(
            width_px=400, height_px=300, feet_per_pixel=fpp,
            image_sha256="a" * 64,
        ),
        view_state=ViewState(),
    )


def _bands() -> dict:
    return {b: BandConfig(enabled=(b == "5"),
                          antenna_id=("omni_dipole_2dbi" if b == "5" else ""),
                          channel=(36 if b == "5" else (1 if b == "2.4" else 5)),
                          width_mhz=20) for b in VALID_BANDS}


def make_ap(ap_id: str = "ap-1", **over) -> APRecord:
    fields = dict(
        id=ap_id, name=f"AP {ap_id}", enabled=True,
        x_ft=10.0, y_ft=10.0, mounting_height_ft=9.0, rotation_deg=0.0,
        pattern_plane="azimuth", bands=_bands(),
        tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
        est_phy_mbps=0.0, channel_source="manual",
    )
    fields.update(over)
    return APRecord(**fields)


def geometry_snapshot(floor: FloorDesign) -> dict:
    """Deep-copied stored-geometry state used for immutability assertions."""
    return {
        "walls": [[float(x) for x in p] for w in floor.walls
                  for p in w.points_ft],
        "aps": [(a.id, float(a.x_ft), float(a.y_ft)) for a in floor.aps],
        "obstacles": [(o.id, float(o.x_ft), float(o.y_ft),
                       float(o.width_ft), float(o.height_ft))
                      for o in floor.obstacles],
        "zones": [[float(x) for x in p] for z in floor.ceiling_zones
                  for p in z.polygon_ft],
        "fpp": float(floor.calibration.feet_per_pixel),
    }


def make_canvas(dispatcher=None, stack=None, floor=None) -> CanvasView:
    cv = CanvasView(dispatcher=dispatcher, undo_stack=stack)
    cv.resize(500, 400)
    cv.show()
    cv.set_floor(floor if floor is not None else make_floor())
    cv.reset_view()
    return cv


def send_wheel(cv: CanvasView, x: int, y: int, delta: int) -> None:
    ev = QWheelEvent(
        QPointF(x, y), QPointF(x, y), QPoint(0, 0), QPoint(0, delta),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase, False,
    )
    QApplication.instance().sendEvent(cv.viewport(), ev)


def send_mouse(cv: CanvasView, x: int, y: int, etype, button=None) -> None:
    from PyQt6.QtGui import QMouseEvent
    button = button if button is not None else Qt.MouseButton.LeftButton
    ev = QMouseEvent(etype, QPointF(x, y), QPointF(x, y), button, button,
                     Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(cv.viewport(), ev)


def send_key(cv, key, modifiers=None):
    from PyQt6.QtGui import QKeyEvent
    if modifiers is None:
        modifiers = Qt.KeyboardModifier.NoModifier
    ev = QKeyEvent(QEvent.Type.KeyPress, key, modifiers)
    QApplication.instance().sendEvent(cv.viewport(), ev)


# ----------------------------------------------------------------- wheel zoom


def test_wheel_zoom_is_cursor_anchored():
    """Cursor-anchored wheel zoom: the scene point under the cursor is kept.

    Viewport is smaller than the scene so the scrollbars have range (the
    anchoring correction works through scrollbar offsets; with a scene smaller
    than the viewport there is nothing to scroll and Qt pins to alignment).
    """
    cv = make_canvas()
    cv.resize(80, 60)
    QApplication.instance().processEvents()
    cv.reset_view()
    anchor = QPoint(40, 30)
    before = cv.mapToScene(anchor)
    send_wheel(cv, 40, 30, 120)
    after = cv.mapToScene(anchor)
    # scroll offsets are integer-corrected, so allow <=1 scene-foot drift
    assert abs(after.x() - before.x()) <= 1.0
    assert abs(after.y() - before.y()) <= 1.0
    assert cv._cum_scale == pytest.approx(1.25)
    # zoom out returns toward the original scale
    send_wheel(cv, 40, 30, -120)
    assert cv._cum_scale == pytest.approx(1.0)


def test_wheel_zoom_clamped_at_extremes():
    cv = make_canvas()
    for _ in range(200):
        send_wheel(cv, 250, 200, 120)
    assert cv._cum_scale <= 200.0 + 1e-9
    for _ in range(600):
        send_wheel(cv, 250, 200, -120)
    assert cv._cum_scale >= 0.02 - 1e-9


def test_wheel_without_floor_is_ignored():
    cv = CanvasView(dispatcher=None, undo_stack=None)
    cv.resize(400, 300)
    cv.show()
    send_wheel(cv, 100, 100, 120)  # must not raise, scale stays 1
    assert cv._cum_scale == 1.0


# ----------------------------------------------------------------- hit tolerance


def test_hit_tolerance_is_8px_via_calibration():
    cv = make_canvas(floor=make_floor(fpp=0.25))
    assert cv.hit_tolerance_ft == pytest.approx(8 * 0.25)
    cv2 = make_canvas(floor=make_floor(fpp=0.5))
    assert cv2.hit_tolerance_ft == pytest.approx(8 * 0.5)


# ----------------------------------------------------------------- floor_lock


def test_apply_calibration_sets_scale_and_locks():
    dispatcher = DirtyDispatcher()
    marks = {"tensor": [], "phy": 0}
    dispatcher.set_callbacks(
        lambda region: marks["tensor"].append(region),
        lambda: marks.__setitem__("phy", marks["phy"] + 1),
    )
    floor = make_floor(fpp=0.25)
    cv = make_canvas(dispatcher=dispatcher, floor=floor)
    # engine default: floors start locked (ViewState.floor_lock = True);
    # the canvas exposes the explicit unlock path for recalibration.
    assert cv.floor_locked
    cv.unlock_floor()
    assert not cv.floor_locked
    cv.apply_calibration(0.5)
    assert floor.calibration.feet_per_pixel == pytest.approx(0.5)
    assert floor.view_state.floor_lock is True
    assert cv.floor_locked
    dispatcher.flush()
    assert marks["tensor"] == [None]  # scale change coalesces to one mark
    assert marks["phy"] == 0


def test_locked_floor_rejects_recalibration_clicks():
    cv = make_canvas(floor=make_floor(fpp=0.25))
    cv.apply_calibration(0.4)
    cv.known_distance_provider = lambda px: px * 0.5
    cv.set_tool(Tool.CALIBRATE)
    send_mouse(cv, 0, 0, QEvent.Type.MouseButtonPress)
    send_mouse(cv, 100, 0, QEvent.Type.MouseButtonPress)
    # still locked at the applied scale — clicks are rejected
    assert cv.floor.calibration.feet_per_pixel == pytest.approx(0.4)
    # explicit unlock re-enables calibration
    cv.unlock_floor()
    assert not cv.floor_locked
    assert not cv.floor.view_state.floor_lock


def test_post_lock_view_ops_do_not_shift_stored_coords():
    """Acceptance #7: after calibration, zoom/pan/drag view ops cannot change
    stored calibration or AP coordinates.

    Recalibration semantics (user-reported bug, 2026-12-28): apply_calibration
    rescales stored foot geometry by fpp_new/fpp_old so every entity stays
    anchored to the same floor-plan image feature — the AP moves 37.5 -> 56.25
    ft here (ratio 0.375/0.25 = 1.5) BY DESIGN. The view ops below must not
    shift the stored coordinates any further (the original acceptance intent).
    """
    floor = make_floor(fpp=0.25)
    floor.aps.append(make_ap("ap-1", x_ft=37.5, y_ft=42.25))
    cv = make_canvas(floor=floor)
    cv.apply_calibration(0.375)
    before = geometry_snapshot(floor)
    # wheel zoom
    send_wheel(cv, 200, 150, 120)
    send_wheel(cv, 100, 100, -120)
    # scrollbar pan
    cv.horizontalScrollBar().setValue(37)
    cv.verticalScrollBar().setValue(11)
    # synthetic drag with the PAN tool (ScrollHandDrag)
    cv.set_tool(Tool.PAN)
    send_mouse(cv, 200, 150, QEvent.Type.MouseButtonPress)
    send_mouse(cv, 120, 90, QEvent.Type.MouseMove)
    send_mouse(cv, 120, 90, QEvent.Type.MouseButtonRelease)
    assert geometry_snapshot(floor) == before
    assert floor.calibration.feet_per_pixel == pytest.approx(0.375)
    assert floor.view_state.floor_lock is True
    # stored geometry rescaled by the fpp ratio (anchored to image features)
    assert cv.floor.aps[0].x_ft == pytest.approx(56.25)   # 37.5 * 1.5
    assert cv.floor.aps[0].y_ft == pytest.approx(63.375)  # 42.25 * 1.5


def test_recalibration_rescales_stored_geometry_by_ratio():
    """Recalibration semantics (user-reported bug, 2026-12-28): every stored
    foot coordinate is rescaled by fpp_new/fpp_old, so each entity's
    image-pixel anchor (x_ft / fpp) is invariant — entities stay glued to the
    same floor-plan features instead of drifting when the scale is corrected.
    """
    floor = make_floor(fpp=0.25)
    floor.walls.append(Wall(id="w-1", points_ft=[[0.0, 0.0], [40.0, 0.0],
                                                 [40.0, 30.0]],
                            material_id="drywall", snap="0/45/90"))
    floor.obstacles.append(Obstacle(
        id="ob-1", type="rack", x_ft=20.0, y_ft=10.0, width_ft=8.0,
        height_ft=4.0, rotation_deg=0.0, material_id=None,
        blocks_ap_placement=True,
    ))
    floor.ceiling_zones.append(CeilingZone(
        id="cz-1", polygon_ft=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
        ceiling_height_ft=10.0, z_order=0,
    ))
    floor.aps.append(make_ap("ap-1", x_ft=37.5, y_ft=42.25))
    cv = make_canvas(floor=floor)
    anchor_before = floor.aps[0].x_ft / floor.calibration.feet_per_pixel
    cv.apply_calibration(0.375)  # ratio 1.5
    assert floor.calibration.feet_per_pixel == pytest.approx(0.375)
    # walls / obstacles / zones / APs all scale by exactly the ratio
    assert floor.walls[0].points_ft[1] == [pytest.approx(60.0),
                                           pytest.approx(0.0)]
    assert floor.walls[0].points_ft[2][0] == pytest.approx(60.0)
    assert floor.walls[0].points_ft[2][1] == pytest.approx(45.0)
    assert floor.obstacles[0].x_ft == pytest.approx(30.0)
    assert floor.obstacles[0].y_ft == pytest.approx(15.0)
    assert floor.obstacles[0].width_ft == pytest.approx(12.0)
    assert floor.obstacles[0].height_ft == pytest.approx(6.0)
    assert floor.ceiling_zones[0].polygon_ft[1][0] == pytest.approx(15.0)
    assert floor.ceiling_zones[0].polygon_ft[2][1] == pytest.approx(15.0)
    assert floor.aps[0].x_ft == pytest.approx(56.25)
    assert floor.aps[0].y_ft == pytest.approx(63.375)
    # the whole point: the image-pixel anchor is invariant
    assert floor.aps[0].x_ft / floor.calibration.feet_per_pixel == \
        pytest.approx(anchor_before)


def test_recalibration_keeps_on_screen_footprint():
    """Calibration must not visually shrink/grow the floor plan: the scene
    extent and the GEOMETRIC extent of walls / AP dots are invariant in
    pixels across apply_calibration (geometry rescales by the ratio while
    the view transform compensates). Pen strokes follow the view scale
    exactly as they do for wheel zoom — pre-existing scene behavior."""
    floor = make_floor(fpp=0.25)
    floor.walls.append(Wall(id="w-1", points_ft=[[0.0, 0.0], [40.0, 0.0]],
                            material_id="drywall", snap="0/45/90"))
    floor.aps.append(make_ap("ap-1", x_ft=10.0, y_ft=10.0))
    cv = make_canvas(floor=floor)
    scale0 = cv.transform().m11()
    extent_px0 = cv.sceneRect().width() * scale0
    wall_px0 = cv._items["w-1"][0].path().boundingRect().width() * scale0
    marker_px0 = cv._items["ap-1"][1].rect().width() * scale0
    cv.apply_calibration(0.375)  # ratio 1.5, view compensated by 1/1.5
    scale1 = cv.transform().m11()
    assert scale1 == pytest.approx(scale0 / 1.5)
    assert cv.sceneRect().width() * scale1 == pytest.approx(extent_px0)
    assert cv._items["w-1"][0].path().boundingRect().width() * scale1 == \
        pytest.approx(wall_px0)
    assert cv._items["ap-1"][1].rect().width() * scale1 == \
        pytest.approx(marker_px0)


# ----------------------------------------------------------------- layer toggles


def test_layer_toggles_never_dirty_and_preserve_geometry():
    """Acceptance #8: toggling every layer off/on changes item visibility only —
    stored geometry is untouched and the dispatcher sees ZERO marks."""
    dispatcher = DirtyDispatcher()
    marks = {"tensor": [], "phy": 0}
    dispatcher.set_callbacks(
        lambda region: marks["tensor"].append(region),
        lambda: marks.__setitem__("phy", marks["phy"] + 1),
    )
    floor = make_floor()
    floor.walls.append(Wall(id="w1", points_ft=[[0.0, 0.0], [50.0, 0.0]],
                            material_id="drywall", snap="0/45/90"))
    floor.obstacles.append(Obstacle(
        id="ob1", type="rack", x_ft=20.0, y_ft=20.0, width_ft=8.0,
        height_ft=4.0, rotation_deg=0.0, material_id=None,
        blocks_ap_placement=True,
    ))
    floor.ceiling_zones.append(CeilingZone(
        id="cz1", polygon_ft=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
        ceiling_height_ft=10.0, z_order=0,
    ))
    floor.aps.append(make_ap("ap-1"))
    cv = make_canvas(dispatcher=dispatcher, stack=QUndoStack(), floor=floor)
    before = geometry_snapshot(floor)

    # every layer has backing items to toggle
    assert set(cv._layer_items) == set(LAYERS)
    for layer in LAYERS:
        cv.set_layer_visible(layer, False)
        assert not cv.layer_visible(layer)
        for item in cv._layer_items[layer]:
            assert not item.isVisible()
        cv.set_layer_visible(layer, True)
        assert cv.layer_visible(layer)
        for item in cv._layer_items[layer]:
            assert item.isVisible()

    dispatcher.flush()
    assert marks["tensor"] == []
    assert marks["phy"] == 0
    assert geometry_snapshot(floor) == before


def test_unknown_layer_raises():
    cv = make_canvas()
    with pytest.raises(KeyError):
        cv.set_layer_visible("not_a_layer", False)


# ----------------------------------------------------------------- heatmap


def test_render_heatmap_does_not_dirty_dispatcher():
    """Heatmap rendering is view state: it must never dirty the dispatcher."""
    dispatcher = DirtyDispatcher()
    marks = {"tensor": [], "phy": 0}
    dispatcher.set_callbacks(
        lambda region: marks["tensor"].append(region),
        lambda: marks.__setitem__("phy", marks["phy"] + 1),
    )
    cv = make_canvas(dispatcher=dispatcher)
    tensor = np.full((12, 16, 2), -80.0, dtype=float)
    cv.render_heatmap(tensor)
    assert len(cv._layer_items["heatmap"]) == 1
    cv.clear_heatmap()
    assert cv._layer_items["heatmap"] == []
    dispatcher.flush()
    assert marks["tensor"] == []
    assert marks["phy"] == 0


# ----------------------------------------------------------------- render smoke


def test_offscreen_grab_smoke_png(tmp_path):
    """Acceptance #5: calibrated floor + APs grabs to a non-empty PNG without
    a display (QT_QPA_PLATFORM=offscreen)."""
    floor = make_floor(fpp=0.25)
    floor.walls.append(Wall(id="w1", points_ft=[[10.0, 10.0], [90.0, 10.0]],
                            material_id="drywall", snap="0/45/90"))
    floor.aps.append(make_ap("ap-1", x_ft=50.0, y_ft=50.0))
    cv = make_canvas(floor=floor)
    cv.render_heatmap(np.full((30, 40, 1), -60.0, dtype=float))
    QApplication.instance().processEvents()
    pixmap = cv.grab()
    assert not pixmap.isNull()
    out = tmp_path / "smoke.png"
    assert pixmap.save(str(out), "PNG")
    data = out.read_bytes()
    assert len(data) > 0
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_set_floor_rebuilds_scene_items():
    floor = make_floor()
    floor.aps.append(make_ap("ap-1"))
    cv = make_canvas(floor=floor)
    assert len(cv._items) == 1
    cv.set_floor(make_floor())
    assert cv._items == {}
    assert cv.floor is not None
    cv.set_floor(None)
    assert cv.floor is None

# ------------------------------------------------ v1.7 measured layer + stamp


def test_measured_layer_toggle_is_view_state_only():
    disp = DirtyDispatcher()
    cv = make_canvas(dispatcher=disp)
    assert "measured" in LAYERS
    cv.set_measured_points([{"x_ft": 10.0, "y_ft": 12.0, "rssi_dbm": -55.0}])
    items = cv._layer_items["measured"]
    assert len(items) == 1 and items[0].pos() == QPointF(10.0, 12.0)
    cv.set_layer_visible("measured", False)
    assert not items[0].isVisible()
    assert disp.tensor_pending is False and disp.phy_pending is False
    cv.set_layer_visible("measured", True)
    assert items[0].isVisible()


def test_survey_stamp_emits_scene_feet():
    disp = DirtyDispatcher()
    cv = make_canvas(dispatcher=disp)
    got = []
    cv.survey_stamp_requested.connect(lambda x, y: got.append((x, y)))
    cv.set_tool(Tool.SURVEY_STAMP)
    send_mouse(cv, 40, 30, QEvent.Type.MouseButtonPress)
    assert got == [(40.0, 30.0)]
    assert disp.tensor_pending is False  # stamping never edits the design
    assert cv.floor.aps == []


def test_measured_residual_colours_diverge():
    from rfbui.canvas import residual_color

    cv = make_canvas()
    cv.set_measured_points([
        {"x_ft": 1, "y_ft": 1, "rssi_dbm": -50, "residual_db": 8.0},
        {"x_ft": 2, "y_ft": 2, "rssi_dbm": -50, "residual_db": -8.0},
        {"x_ft": 3, "y_ft": 3, "rssi_dbm": -50, "residual_db": None},
    ], mode="residual")
    pos, neg, none = cv._layer_items["measured"]
    assert pos.brush().color().getRgb()[:3] == residual_color(8.0)
    assert neg.brush().color().getRgb()[:3] == residual_color(-8.0)
    assert residual_color(8.0)[2] > residual_color(8.0)[0]   # purple: stronger
    assert residual_color(-8.0)[0] > residual_color(-8.0)[2]  # orange: weaker
    assert none.brush().style() == Qt.BrushStyle.NoBrush
    with pytest.raises(ValueError):
        cv.set_measured_points([], mode="bogus")


def test_measured_points_cleared_on_floor_switch():
    cv = make_canvas()
    cv.set_measured_points([{"x_ft": 1, "y_ft": 1, "rssi_dbm": -50}])
    cv.set_floor(make_floor())
    assert cv.measured_points() == [] and cv._layer_items["measured"] == []
