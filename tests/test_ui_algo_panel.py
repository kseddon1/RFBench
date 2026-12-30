# SPDX-License-Identifier: MIT
"""rfbui/algo_panel.py tests (RFBench v1.6): AlgorithmOptimizationPanel lifecycle.

IMPORT DISCIPLINE: this module must NOT import PyQt6 (or rfbui.algo_panel /
rfbui.canvas / tests.ui_qapp) at module level — pytest imports every test
module during COLLECTION and engine tests in the same process assert
``"PyQt6" not in sys.modules``. Qt symbols are bound lazily by the autouse
``_qt`` fixture at test RUN time (pattern of tests/test_ui_vlm_panel.py).

The panel is tested with an injected fake loop (no real engine run, no
network, no Ollama): run/stop lifecycle on a QThread, iteration table
population (energy columns), best_state revert, and graceful degradation
when ``rfbengine.algo_opt`` is not importable.
"""

import os
import sys
import threading
import time

import pytest

from rfbengine.floor import APRecord, BandConfig, Calibration, FloorDesign, VALID_BANDS, ViewState

# Qt-dependent names, bound at test RUN time (see module docstring).
QApplication = None
AlgorithmOptimizationPanel = None
ITERATION_COLUMNS = None
algo_panel_module = None


@pytest.fixture(autouse=True)
def _qt():
    """Bind Qt + rfbui names into this module's globals at runtime."""
    global QApplication, AlgorithmOptimizationPanel, ITERATION_COLUMNS
    global algo_panel_module
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication as _QA
    import rfbui.algo_panel as _ap
    from rfbui.algo_panel import ITERATION_COLUMNS as _COLS
    from rfbui.algo_panel import AlgorithmOptimizationPanel as _P

    app = _QA.instance() or _QA([])
    QApplication = _QA
    AlgorithmOptimizationPanel = _P
    ITERATION_COLUMNS = _COLS
    algo_panel_module = _ap
    yield


# --------------------------------------------------------------------- fakes


class FakeRecord:
    """Duck-type of the engine's frozen AnnealIteration."""

    def __init__(self, iteration, energy_before, energy_after, applied, reason):
        self.iteration = iteration
        self.energy_before = energy_before
        self.energy_after = energy_after
        self.applied = applied
        self.reason = reason


class FakeResult:
    """Duck-type of the engine's frozen AnnealResult."""

    def __init__(self, iterations, best_state_path=None, energy_current=0.0,
                 energy_best=0.0, converged=False, stopped_reason=""):
        self.iterations = iterations
        self.best_state_path = best_state_path
        self.energy_current = energy_current
        self.energy_best = energy_best
        self.converged = converged
        self.stopped_reason = stopped_reason


class FakeLoop:
    """Loop duck-type: run(floor, max_iterations) + stop() + revert_to_best."""

    def __init__(self, n_iterations=3, per_iter_s=0.0,
                 best_state_path="exports/.best_state/floor_1.json"):
        self.n_iterations = n_iterations
        self.per_iter_s = per_iter_s
        self.best_state_path = best_state_path
        self._stop = threading.Event()
        self.run_calls = 0
        self.revert_calls = 0
        self.stopped = False

    def stop(self):
        self.stopped = True
        self._stop.set()

    def run(self, floor, max_iterations=None):
        self.run_calls += 1
        n = self.n_iterations if max_iterations is None else min(
            self.n_iterations, max_iterations)
        records = []
        energy = 100.0
        for i in range(1, n + 1):
            if self._stop.is_set():
                return FakeResult(tuple(records), best_state_path=None,
                                  stopped_reason="stopped")
            if self.per_iter_s:
                time.sleep(self.per_iter_s)
            energy -= 10.0
            records.append(FakeRecord(i, energy + 10.0, energy, True, "improved"))
        return FakeResult(tuple(records),
                          best_state_path=self.best_state_path,
                          energy_current=energy, energy_best=energy,
                          converged=True, stopped_reason="max_iterations")

    def revert_to_best(self, floor):
        self.revert_calls += 1
        return floor


# ------------------------------------------------------------------- helpers


def wait_until(predicate, timeout_s=10.0):
    """Spin the Qt event loop until ``predicate()`` is true or time expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.instance().processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def make_panel(**kwargs):
    kwargs.setdefault("config_path", "/nonexistent.yaml")
    return AlgorithmOptimizationPanel(**kwargs)


# --------------------------------------------------------------------- tests


def test_panel_title_and_iteration_columns():
    panel = make_panel()
    assert panel.windowTitle() == "Algorithm Optimization"
    assert ITERATION_COLUMNS == (
        "iteration", "energy_before", "energy_after", "applied", "reason")
    headers = [
        panel.iteration_table.horizontalHeaderItem(c).text()
        for c in range(len(ITERATION_COLUMNS))
    ]
    assert headers == list(ITERATION_COLUMNS)
    panel.deleteLater()


def test_engine_available_and_run_button_enabled():
    import rfbengine.algo_opt  # noqa: F401

    panel = make_panel()
    assert panel.engine_available is True
    assert panel.run_button.isEnabled() is True
    assert panel.stop_button.isEnabled() is False
    assert panel.revert_button.isEnabled() is False
    panel.deleteLater()


def test_run_without_floor_emits_status_and_does_not_crash():
    messages = []
    panel = make_panel()
    panel.status_message.connect(messages.append)
    panel.run()
    assert any("no floor" in m for m in messages)
    assert panel.running is False
    panel.deleteLater()


def test_run_populates_table_and_last_result():
    loop = FakeLoop(n_iterations=4)
    panel = make_panel(loop_factory=lambda cfg: loop)
    floor = _make_floor()
    panel.set_floor(floor)
    panel.run()
    assert panel.running is True
    assert wait_until(lambda: panel.last_result is not None)
    QApplication.instance().processEvents()
    assert panel.last_result is not None
    assert panel.iteration_table.rowCount() == 4
    assert panel.run_button.isEnabled() is True
    assert panel.stop_button.isEnabled() is False
    assert panel.revert_button.isEnabled() is True
    panel.deleteLater()


def test_stop_button_requests_loop_stop():
    loop = FakeLoop(n_iterations=200, per_iter_s=0.02)
    panel = make_panel(loop_factory=lambda cfg: loop)
    panel.set_floor(_make_floor())
    panel.run()
    assert wait_until(lambda: panel.running)
    panel.stop()
    assert wait_until(lambda: loop.stopped)
    assert wait_until(lambda: panel.last_result is not None)
    assert panel.last_result.stopped_reason == "stopped"
    panel.deleteLater()


def test_revert_button_calls_loop_revert_and_emits_signal():
    loop = FakeLoop(n_iterations=2)
    panel = make_panel(loop_factory=lambda cfg: loop)
    floor = _make_floor()
    panel.set_floor(floor)
    reverted = []
    panel.state_reverted.connect(reverted.append)
    panel.run()
    assert wait_until(lambda: panel.last_result is not None)
    panel.revert_to_best()
    assert loop.revert_calls == 1
    assert len(reverted) == 1
    panel.deleteLater()


def test_run_refreshes_canvas_to_optimized_positions():
    """Regression test for the stale-render bug: ``AnnealOptimizer.run`` mutates
    the floor in place but is Qt-free, so the panel must rebuild the canvas
    scene and recompute the heatmap after a finished run. On-screen AP markers
    must match the optimized model, not the pre-run positions."""
    import rfbengine.algo_opt as algo_opt  # runtime import only (see module docstring)

    from rfbui.canvas import CanvasView

    def factory(cfg):
        return algo_opt.AnnealOptimizer(config_path=cfg, snapshot_dir=None)

    canvas = CanvasView()
    recomputed = {"n": 0}

    def recompute(region):
        recomputed["n"] += 1

    floor = _make_floor()
    floor.aps = [
        APRecord(id="ap-1", name="AP 1", enabled=True, x_ft=10.0, y_ft=10.0,
                 mounting_height_ft=10.0, rotation_deg=0.0, pattern_plane="azimuth",
                 bands={b: BandConfig(enabled=(b == "5"),
                                      antenna_id=("" if b == "5" else ""),
                                      channel=(36 if b == "5" else (1 if b == "2.4" else 5)),
                                      width_mhz=20) for b in VALID_BANDS},
                 tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800),
        APRecord(id="ap-2", name="AP 2", enabled=True, x_ft=90.0, y_ft=70.0,
                 mounting_height_ft=10.0, rotation_deg=0.0, pattern_plane="azimuth",
                 bands={b: BandConfig(enabled=(b == "5"),
                                      antenna_id=("" if b == "5" else ""),
                                      channel=(149 if b == "5" else (1 if b == "2.4" else 5)),
                                      width_mhz=20) for b in VALID_BANDS},
                 tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800),
    ]

    panel = make_panel(loop_factory=factory, canvas=canvas, recompute=recompute)
    panel.set_floor(floor)
    panel._max_iterations = 6
    panel.run()
    assert wait_until(lambda: panel.last_result is not None)
    QApplication.instance().processEvents()

    # Canvas markers must sit at the optimized (mutated) model positions.
    for ap in floor.aps:
        items = canvas._items.get(ap.id)
        assert items is not None, f"AP {ap.id} missing from canvas scene"
        group = items[0]
        assert (group.pos().x(), group.pos().y()) == (ap.x_ft, ap.y_ft), \
            f"canvas {ap.id} at ({group.pos().x()},{group.pos().y()}) != model " \
            f"({ap.x_ft},{ap.y_ft})"
    assert recomputed["n"] >= 1, "heatmap/CCI must be recomputed after the run"
    panel.deleteLater()
    canvas.deleteLater()


def test_graceful_degradation_when_engine_missing(monkeypatch):
    monkeypatch.setattr(algo_panel_module, "_algo_opt_module",
                        lambda: None)
    monkeypatch.setattr(algo_panel_module, "_load_algo_config",
                        lambda path: {})
    panel = make_panel()
    assert panel.engine_available is False
    assert panel.run_button.isEnabled() is False
    assert "not importable" in panel.run_button.toolTip()
    messages = []
    panel.status_message.connect(messages.append)
    panel.set_floor(_make_floor())
    panel.run()
    assert any("unavailable" in m for m in messages)
    panel.deleteLater()


def test_config_label_has_no_model_path():
    panel = make_panel()
    text = panel.config_text
    assert "seed" in text.lower()
    for banned in ("endpoint", "model", "ollama", "http"):
        assert banned not in text.lower()
    panel.deleteLater()


# ------------------------------------------------------------------- fixture


def _make_floor():
    from rfbengine.floor import Calibration

    return FloorDesign(
        floor_id="f1",
        name="panel-test",
        calibration=Calibration(width_px=100, height_px=80, feet_per_pixel=1.0,
                                image_sha256="a" * 64),
        walls=[],
        obstacles=[],
        ceiling_zones=[],
        aps=[],
        view_state=ViewState(),
        default_ceiling_height_ft=10.0,
    )