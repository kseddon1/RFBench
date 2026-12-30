# SPDX-License-Identifier: MIT
"""RF Calibration dock tests (offscreen). Lazy ``_qt`` fixture — no
module-level PyQt6 (engine tests assert it is absent from sys.modules)."""

import json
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
    Wall,
)
from rfbengine.propagation import compute_signal, load_material_losses
from rfbengine.survey import Sample, SurveyFile, Target, calibrated_material_losses, load_survey
from rfbui.wlanscope_client import BssReading, WlanscopeError

SurveyPanel = MainWindow = Tool = DirtyDispatcher = CanvasView = QUndoStack = None
_APP = None


@pytest.fixture(autouse=True)
def _qt():
    global SurveyPanel, MainWindow, Tool, DirtyDispatcher, CanvasView, QUndoStack, _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtGui import QUndoStack as _QS
    from PyQt6.QtWidgets import QApplication
    from rfbui.canvas import CanvasView as _CV, Tool as _T
    from rfbui.dispatcher import DirtyDispatcher as _DD
    from rfbui.main import MainWindow as _MW
    from rfbui.survey_panel import SurveyPanel as _SP

    _APP = QApplication.instance() or QApplication([])
    SurveyPanel, MainWindow, Tool, DirtyDispatcher = _SP, _MW, _T, _DD
    CanvasView, QUndoStack = _CV, _QS
    yield


_CAL = Calibration(width_px=400, height_px=300, feet_per_pixel=0.25, image_sha256="a" * 64)
TRUE = {"concrete": {"5": -4.0}, "drywall": {"5": 2.0}}


def _ap(ap_id, x, y):
    return APRecord(id=ap_id, name=ap_id, enabled=True, x_ft=x, y_ft=y,
                    mounting_height_ft=10.0, rotation_deg=0.0, pattern_plane="azimuth",
                    tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
                    bands={b: BandConfig(enabled=b == "5", antenna_id="",
                                         channel={"2.4": 1, "5": 36, "6": 5}[b],
                                         width_mhz=20) for b in VALID_BANDS})


def _floor():
    return FloorDesign(
        floor_id="floor_1", name="F", calibration=_CAL,
        walls=[Wall(id="w1", points_ft=[[40.0, 0.0], [40.0, 75.0]], material_id="drywall", snap="none"),
               Wall(id="w2", points_ft=[[70.0, 0.0], [70.0, 75.0]], material_id="concrete", snap="none")],
        obstacles=[], ceiling_zones=[], aps=[_ap("ap-a", 10, 20), _ap("ap-b", 10, 55)],
        view_state=ViewState(), default_ceiling_height_ft=10.0)


def _survey(floor, mapped=True):
    truth = calibrated_material_losses(load_material_losses(), {"material_deltas_db": TRUE})
    tensor = compute_signal(floor, material_losses=truth)
    sf = SurveyFile(floor_id=floor.floor_id)
    for k, ap in enumerate(floor.aps):
        bssid = f"02:00:00:00:00:0{k}"
        sf.targets.append(Target(bssid=bssid, ap_id=ap.id if mapped else None))
        for x in (20, 30, 50, 60, 80, 90):
            for y in range(5, 75, 5):
                sf.samples.append(Sample(t=0, x_ft=x + 0.5, y_ft=y + 0.5, bssid=bssid,
                                         rssi_dbm=float(tensor[y, x, k]) - 3.0, band="5",
                                         source="walk:pi"))
    return sf


class FakeClient:
    def __init__(self, host, readings=None, dead=False, bss=None):
        self.host, self._readings, self.dead, self._bss = host, readings or [], dead, bss
        self.polls = 0

    def readings(self):
        if self.dead:
            raise WlanscopeError(f"http://{self.host}:8088/state: unreachable (refused)")
        self.polls += 1
        return [BssReading(b, "Socrates", "5", 36, r, 100 + self.polls, 0.1)
                for b, r in self._readings]

    def bss_reading(self, bssid):
        self.polls += 1
        return None if self._bss is None else BssReading(
            bssid, "Socrates", "5", 36, self._bss, 100 + self.polls, 0.1)


def _panel(tmp_path, floor=None, project=None, sf=None, clients=None):
    floor = floor or _floor()
    project = project or ProjectDesign(site_name="s", created_at="x", floors=[floor])
    disp = DirtyDispatcher()
    cv = CanvasView(dispatcher=disp, undo_stack=QUndoStack())
    cv.set_floor(floor)
    clients = clients or {}
    p = SurveyPanel(canvas=cv, dispatcher=disp, project_getter=lambda: project,
                    config_path="/nonexistent.yaml",
                    client_factory=lambda host, tok: clients[host])
    p.synchronous = True
    p.set_floor(floor)
    if sf is not None:
        p.set_survey(sf, str(tmp_path / "floor_1.survey.json"))
    return p, cv, disp, project


def test_graceful_degradation_without_survey(tmp_path):
    p, *_ = _panel(tmp_path)
    assert not p.fit_button.isEnabled() and "survey" in p.fit_button.toolTip()
    assert not p.collect_button.isEnabled()
    assert not p.apply_button.isEnabled()
    assert not p.walk_button.isEnabled()
    assert p.fit() is None


def test_target_table_and_mapping_persist(tmp_path):
    floor = _floor()
    p, *_ = _panel(tmp_path, floor=floor, sf=_survey(floor, mapped=False))
    assert p.target_table.rowCount() == 2
    assert p.target_table.item(0, 5).text() == str(6 * 14)  # points, not raw polls
    assert not p.fit_button.isEnabled()  # nothing mapped yet
    combo = p.target_table.cellWidget(0, 6)
    combo.setCurrentIndex(combo.findData("ap-a"))
    assert p.survey.target_map() == {"02:00:00:00:00:00": "ap-a"}
    assert load_survey(p.survey_path).target_map() == {"02:00:00:00:00:00": "ap-a"}
    assert p.fit_button.isEnabled()


def test_fit_apply_updates_project_and_heatmap(tmp_path):
    floor = _floor()
    project = ProjectDesign(site_name="s", created_at="x", floors=[floor])
    win = MainWindow(project=project)
    p = win.survey_panel
    p.synchronous = True
    p.set_survey(_survey(floor), str(tmp_path / "s.json"))
    win.recalculate_button.click()
    before = win.canvas._heatmap_tensor.copy()
    prop = p.fit()
    assert prop is not None and p.proposal_table.rowCount() == 2
    rows = {(p.proposal_table.item(r, 0).text(), p.proposal_table.item(r, 1).text()):
            p.proposal_table.item(r, 4).text() for r in range(2)}
    assert rows == {("concrete", "5"): "fitted", ("drywall", "5"): "fitted"}
    assert "RMSE before" in p.stats_label.text()
    assert "not applied" in p.diag_label.text()
    seen = []
    p.calibration_changed.connect(seen.append)
    assert p.apply()
    assert project.rf_calibration["material_deltas_db"]["concrete"]["5"] == pytest.approx(-4.0, abs=0.2)
    assert seen and seen[0] is project.rf_calibration
    after = win.canvas._heatmap_tensor
    # Behind the concrete wall (x>70) prediction rises ~4 dB; before x=40 unchanged.
    assert after[20, 85, 0] - before[20, 85, 0] == pytest.approx(2.0, abs=0.3)  # -2 dry +4 con
    assert after[20, 30, 0] == before[20, 30, 0]
    p.clear_calibration()
    assert project.rf_calibration is None
    assert np.array_equal(win.canvas._heatmap_tensor, before)


def test_insufficient_samples_status(tmp_path):
    floor = _floor()
    sf = _survey(floor)
    sf.samples = [s for s in sf.samples if s.x_ft < 60 or s.y_ft < 10]  # few past concrete
    p, *_ = _panel(tmp_path, floor=floor, sf=sf)
    p.fit()
    statuses = {p.proposal_table.item(r, 0).text(): p.proposal_table.item(r, 4).text()
                for r in range(p.proposal_table.rowCount())}
    assert statuses["concrete"].startswith("insufficient samples")
    assert statuses["drywall"] == "fitted"


def test_fixed_collection_appends_samples_and_reports_dead_node(tmp_path):
    floor = _floor()
    sf = SurveyFile(floor_id="floor_1")
    from rfbengine.survey import Sensor
    sf.sensors = [Sensor("pi1", host="h1", x_ft=12.0, y_ft=8.0, role="fixed"),
                  Sensor("pi2", host="h2", x_ft=50.0, y_ft=30.0, role="fixed")]
    clients = {"h1": FakeClient("h1", readings=[("aa:00:00:00:00:01", -61.0)]),
               "h2": FakeClient("h2", dead=True)}
    p, *_ = _panel(tmp_path, floor=floor, sf=sf, clients=clients)
    p.window_spin.setValue(2.0)
    p.config["poll_interval_s"] = 3.0  # interval > window: exactly one poll, no wait
    assert p.collect_button.isEnabled()
    assert p.start_collection()
    got = p.survey.samples
    assert len(got) == 1 and (got[0].x_ft, got[0].y_ft) == (12.0, 8.0)
    assert got[0].source == "wlanscope:pi1" and got[0].band == "5"
    assert "pi2" in p.status_label.text() and "unreachable" in p.status_label.text()
    assert any(t.bssid == "aa:00:00:00:00:01" for t in p.survey.targets)
    assert len(load_survey(p.survey_path).samples) == 1  # autosaved


def test_walk_manual_stamp(tmp_path, monkeypatch):
    floor = _floor()
    sf = SurveyFile(floor_id="floor_1", targets=[Target("02:00:00:00:00:00", "ap-a")])
    p, cv, disp, _ = _panel(tmp_path, floor=floor, sf=sf)
    monkeypatch.setattr("rfbui.survey_panel._ask_manual_rssi", lambda *a: -58.5)
    p.walk_button.setChecked(True)
    assert cv.tool == Tool.SURVEY_STAMP
    assert p.walk_source_combo.currentText() == "Manual entry"
    cv.survey_stamp_requested.emit(33.0, 44.0)
    s = p.survey.samples[-1]
    assert (s.x_ft, s.y_ft, s.rssi_dbm, s.source, s.band) == (33.0, 44.0, -58.5, "manual", "5")
    assert len(cv.measured_points()) == 1
    assert disp.tensor_pending is False
    p.walk_button.setChecked(False)
    assert cv.tool == Tool.PAN


def test_walk_mobile_dwell_stamp(tmp_path):
    from rfbengine.survey import Sensor
    floor = _floor()
    sf = SurveyFile(floor_id="floor_1", targets=[Target("02:00:00:00:00:00", "ap-a")],
                    sensors=[Sensor("walker", host="m1", role="mobile")])
    clients = {"m1": FakeClient("m1", bss=-66.0)}
    p, cv, *_ = _panel(tmp_path, floor=floor, sf=sf, clients=clients)
    p.config["walk_dwell_s"] = 0.0
    assert p.walk_source_combo.currentData() == "walker"
    p.on_stamp(25.0, 30.0)
    s = p.survey.samples[-1]
    assert (s.x_ft, s.y_ft, s.rssi_dbm, s.source) == (25.0, 30.0, -66.0, "walk:walker")
    # Not heard -> no sample, clear message.
    clients["m1"]._bss = None
    p.on_stamp(26.0, 30.0)
    assert len(p.survey.samples) == 1 and "not heard" in p.status_label.text()


def test_residual_mode_colours_against_current_prediction(tmp_path):
    floor = _floor()
    p, cv, *_ = _panel(tmp_path, floor=floor, sf=_survey(floor))
    p.color_mode_combo.setCurrentIndex(p.color_mode_combo.findData("residual"))
    pts = cv.measured_points()
    assert pts and all(pt["residual_db"] is not None for pt in pts)


def test_survey_for_other_floor_is_unloaded(tmp_path):
    floor = _floor()
    p, *_ = _panel(tmp_path, floor=floor, sf=_survey(floor))
    other = _floor()
    other.floor_id = "floor_2"
    p.set_floor(other)
    assert p.survey is None


def _wait_for(pred, timeout_s=5.0):
    import time as _t
    from PyQt6.QtWidgets import QApplication
    end = _t.monotonic() + timeout_s
    while _t.monotonic() < end:
        QApplication.processEvents()
        if pred():
            return True
        _t.sleep(0.01)
    return False


def _threaded_panel(tmp_path):
    from rfbengine.survey import Sensor
    floor = _floor()
    sf = SurveyFile(floor_id="floor_1",
                    sensors=[Sensor("pi1", host="h1", x_ft=12.0, y_ft=8.0, role="fixed")])
    clients = {"h1": FakeClient("h1", readings=[("aa:00:00:00:00:01", -61.0)])}
    p, *_ = _panel(tmp_path, floor=floor, sf=sf, clients=clients)
    p.synchronous = False  # real QThread
    p.window_spin.setValue(30.0)
    p.config["poll_interval_s"] = 0.05
    return p


def test_real_thread_stop_button_keeps_partial_window(tmp_path):
    p = _threaded_panel(tmp_path)
    assert p.start_collection() and p.busy
    assert not p.collect_button.isEnabled() and p.stop_button.isEnabled()
    p.request_stop()
    assert _wait_for(lambda: not p.busy and p.survey.samples)
    assert p.survey.samples[0].source == "wlanscope:pi1"


def test_real_thread_floor_switch_discards_late_result(tmp_path):
    p = _threaded_panel(tmp_path)
    assert p.start_collection()
    sf = p.survey
    p.stop_workers()  # waits for the thread
    _wait_for(lambda: False, timeout_s=0.2)  # drain any queued signal
    assert sf.samples == [] and not p.busy


def test_residual_display_removes_receiver_gain_and_flattens_after_apply(tmp_path):
    floor = _floor()
    p, cv, _disp, project = _panel(tmp_path, floor=floor, sf=_survey(floor))
    p.color_mode_combo.setCurrentIndex(p.color_mode_combo.findData("residual"))
    p.fit()
    # Before applying: residual = material error only (−3 dB receiver gain removed).
    first = {(pt["x_ft"], pt["y_ft"]): pt["residual_db"] for pt in cv.measured_points()}
    assert first[(30.5, 20.5)] == pytest.approx(0.0, abs=0.1)   # no wall crossed
    assert first[(50.5, 20.5)] == pytest.approx(-2.0, abs=0.3)  # +2 dB drywall truth
    p.apply()
    assert max(abs(pt["residual_db"]) for pt in cv.measured_points()) < 0.3


def test_signal_strength_tab_selected_at_launch():
    from PyQt6.QtWidgets import QTabBar
    win = MainWindow()
    win.show()
    try:
        _APP.processEvents()
        bars = [tb for tb in win.findChildren(QTabBar)
                if "Signal Strength" in [tb.tabText(i) for i in range(tb.count())]]
        assert len(bars) == 1
        assert bars[0].tabText(bars[0].currentIndex()) == "Signal Strength"
    finally:
        # A shown MainWindow would keep its Undo/Redo shortcuts live and
        # swallow Ctrl+Z/Ctrl+Y sent by later tests (test_ui_tools).
        win.close()
        win.deleteLater()
        _APP.processEvents()
