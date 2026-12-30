# SPDX-License-Identifier: MIT
"""Measure + heatmap integration through MainWindow (real app flow)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    DEFAULT_CHANNEL,
    FloorDesign,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
)
from rfbengine.propagation import compute_signal

Qt = None
QApplication = None
QPointF = None
QEvent = None
MainWindow = None
Tool = None


@pytest.fixture(autouse=True)
def _qt():
    global Qt, QApplication, QPointF, QEvent, MainWindow, Tool
    from PyQt6.QtCore import QEvent as _Ev, QPointF as _QPF, Qt as _Qt
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.main import MainWindow as _MW
    from rfbui.canvas import Tool as _T

    app = _QA.instance() or _QA([])
    Qt, QApplication, QPointF, QEvent = _Qt, _QA, _QPF, _Ev
    MainWindow, Tool = _MW, _T
    yield


def make_project(floor):
    return ProjectDesign(site_name="Test Site", floors=[floor])


def press(canvas, x, y):
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(x, y),
                     QPointF(x, y), Qt.MouseButton.LeftButton,
                     Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(canvas.viewport(), ev)


def move(canvas, x, y):
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(canvas.viewport(), ev)


def release(canvas, x, y):
    from PyQt6.QtGui import QMouseEvent
    ev = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(x, y),
                     QPointF(x, y), Qt.MouseButton.LeftButton,
                     Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QApplication.instance().sendEvent(canvas.viewport(), ev)


def make_floor():
    cal = Calibration(width_px=400, height_px=300, feet_per_pixel=0.25,
                      image_sha256="a" * 64)
    # Per-band radio model (spec §4): single-band AP on "5" (ch36, omni);
    # other bands disabled. Mirrors rf_core_fixtures.make_ap_record.
    bands = {b: BandConfig(enabled=False, antenna_id="",
                            channel=DEFAULT_CHANNEL[b], width_mhz=20)
             for b in VALID_BANDS}
    bands["5"] = BandConfig(enabled=True, antenna_id="omni_dipole_2dbi",
                             channel=36, width_mhz=20)
    return FloorDesign(
        floor_id="f1", name="Floor 1", calibration=cal,
        view_state=ViewState(),
        aps=[
            APRecord(
                id="ap-1", name="AP 1", enabled=True,
                x_ft=50.0, y_ft=50.0, mounting_height_ft=10.0,
                rotation_deg=0.0, pattern_plane="azimuth",
                bands=bands, tx_power_dbm=20.0, spatial_streams=2,
                guard_interval_us=800, est_phy_mbps=0.0, channel_source="manual",
            )
        ],
    )


def test_mainwindow_measure_then_heatmap():
    """Through MainWindow: measure first, then heatmap via recalculate."""
    win = MainWindow(project=make_project(make_floor()))
    win.show()
    QApplication.instance().processEvents()

    # Measure tool: drag from 10,10 to 40,50
    win.canvas.set_tool(Tool.MEASURE)
    got = []
    win.canvas.measurement_changed.connect(got.append)
    press(win.canvas, 10, 10)
    move(win.canvas, 40, 50)
    release(win.canvas, 40, 50)
    QApplication.instance().processEvents()

    assert got == [pytest.approx(50.0, abs=1e-6)], f"measurement not emitted: {got}"
    assert len(win.canvas._measure_annotations) == 3

    # Re-calculate heatmap
    win.recalculate_button.click()
    QApplication.instance().processEvents()
    assert len(win.canvas._layer_items["heatmap"]) == 1, \
        f"heatmap not rendered after measure: {len(win.canvas._layer_items['heatmap'])}"

    # Measure annotations survive
    assert len(win.canvas._measure_annotations) == 3, \
        f"measure annotations lost after heatmap"

    win.close()


def test_mainwindow_heatmap_then_measure():
    """Through MainWindow: heatmap first, then measure."""
    win = MainWindow(project=make_project(make_floor()))
    win.show()
    QApplication.instance().processEvents()

    # Heatmap first
    win.recalculate_button.click()
    QApplication.instance().processEvents()
    assert len(win.canvas._layer_items["heatmap"]) == 1

    # Measure tool: drag from 10,10 to 40,50
    win.canvas.set_tool(Tool.MEASURE)
    got = []
    win.canvas.measurement_changed.connect(got.append)
    press(win.canvas, 10, 10)
    move(win.canvas, 40, 50)
    release(win.canvas, 40, 50)
    QApplication.instance().processEvents()

    assert got == [pytest.approx(50.0, abs=1e-6)], f"measurement not emitted: {got}"
    assert len(win.canvas._measure_annotations) == 3, \
        f"measure annotation not placed: {len(win.canvas._measure_annotations)}"
    assert len(win.canvas._layer_items["heatmap"]) == 1, \
        f"heatmap lost after measure"

    win.close()


def test_mainwindow_measure_stuck_state_clear_on_tool_switch():
    """After a single measure click (re-anchor), switching tools clears the
    pending state so other operations work."""
    win = MainWindow(project=make_project(make_floor()))
    win.show()
    QApplication.instance().processEvents()

    win.canvas.set_tool(Tool.MEASURE)
    press(win.canvas, 10, 10)
    release(win.canvas, 10, 10)  # re-anchor: _measure_first still set

    assert win.canvas._measure_first is not None, \
        "_measure_first should be set after single click (re-anchor)"
    assert win.canvas._pending_kind == Tool.MEASURE

    # Switch to AP_PLACE -> should clear pending measure state
    win.canvas.set_tool(Tool.AP_PLACE)
    assert win.canvas._measure_first is None, \
        "_measure_first should be cleared on tool switch"
    assert win.canvas._pending_kind is None, \
        "_pending_kind should be cleared on tool switch"

    # Now place an AP -> should mark tensor dirty
    press(win.canvas, 200, 200)
    QApplication.instance().processEvents()
    assert len(win.canvas.floor.aps) == 2, \
        f"AP not placed after tool switch: {len(win.canvas.floor.aps)}"

    win.close()


def test_mainwindow_measure_then_place_ap_triggers_heatmap():
    """After completing a measure, switch to AP_PLACE and place AP -> heatmap
    recalculates via tensor dirty mark."""
    win = MainWindow(project=make_project(make_floor()))
    win.show()
    QApplication.instance().processEvents()

    # Complete a measure
    win.canvas.set_tool(Tool.MEASURE)
    press(win.canvas, 10, 10)
    move(win.canvas, 40, 50)
    release(win.canvas, 40, 50)
    QApplication.instance().processEvents()

    assert win.canvas._measure_first is None
    assert win.canvas._pending_kind is None
    assert len(win.canvas._measure_annotations) == 3

    # Switch to AP_PLACE and place an AP
    win.canvas.set_tool(Tool.AP_PLACE)
    press(win.canvas, 200, 200)
    win.flush_dirty()
    QApplication.instance().processEvents()

    assert len(win.canvas.floor.aps) == 2
    assert len(win.canvas._layer_items["heatmap"]) == 1, \
        f"heatmap not re-rendered after AP placement"

    win.close()
