# SPDX-License-Identifier: MIT
"""rfbui/vlm_panel.py tests (RFBench M3): OptimizationPanel lifecycle.

IMPORT DISCIPLINE: this module must NOT import PyQt6 (or rfbui.vlm_panel /
rfbui.canvas / tests.ui_qapp) at module level — pytest imports every test
module during COLLECTION and engine tests in the same process assert
``"PyQt6" not in sys.modules``. Qt symbols are bound lazily by the autouse
``_qt`` fixture at test RUN time (pattern of tests/test_ui_apmodel.py).

The panel is tested with an injected fake loop/proposer (no real engine, no
network, no Ollama): run/stop lifecycle on a QThread, iteration table
population, best_state revert, config label, and graceful degradation when
``rfbengine.optimizer`` is not importable.
"""

import os
import sys
import threading
import time

import pytest

from rfbengine.floor import APRecord, BandConfig, Calibration, FloorDesign, VALID_BANDS, ViewState

# Qt-dependent names, bound at test RUN time (see module docstring).
QApplication = None
OptimizationPanel = None
ITERATION_COLUMNS = None


@pytest.fixture(autouse=True)
def _qt():
    """Bind Qt + rfbui names into this module's globals at runtime."""
    global QApplication, OptimizationPanel, ITERATION_COLUMNS
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.vlm_panel import ITERATION_COLUMNS as _COLS
    from rfbui.vlm_panel import OptimizationPanel as _P

    app = _QA.instance() or _QA([])
    QApplication, OptimizationPanel, ITERATION_COLUMNS = _QA, _P, _COLS
    yield


# --------------------------------------------------------------------- fakes


class FakeProposer:
    """Proposer duck-type: records calls; never touches the network."""

    def __init__(self):
        self.calls = 0
        self.multimodal_model = "fake-mm-model"
        self.text_model = "fake-text-model"
        self.endpoint = "http://fake:11434"

    def propose(self, render_png, metrics, constraints):  # pragma: no cover
        self.calls += 1
        raise AssertionError("panel must not call proposer.propose directly")


class FakeRecord:
    """Duck-type of the engine's frozen IterationRecord."""

    def __init__(self, iteration, score_before, score_after, applied, reason):
        self.iteration = iteration
        self.score_before = score_before
        self.score_after = score_after
        self.applied = applied
        self.reason = reason


class FakeResult:
    """Duck-type of the engine's frozen OptimizationResult."""

    def __init__(self, iterations, best_state_path=None, score_current=0.0,
                 score_best=0.0, converged=False, stopped_reason=""):
        self.iterations = iterations
        self.best_state_path = best_state_path
        self.score_current = score_current
        self.score_best = score_best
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

    def run(self, floor, max_iterations=20):
        self.run_calls += 1
        n = min(self.n_iterations, max_iterations)
        records = []
        score = 0.0
        for i in range(1, n + 1):
            if self._stop.is_set():
                return FakeResult(tuple(records), best_state_path=None,
                                  stopped_reason="stopped")
            if self.per_iter_s:
                time.sleep(self.per_iter_s)
            score += 1.0
            records.append(FakeRecord(i, score - 1.0, score, True, "improved"))
        return FakeResult(tuple(records),
                          best_state_path=self.best_state_path,
                          score_current=score, score_best=score,
                          converged=True, stopped_reason="max_iterations")

    def revert_to_best(self, floor):
        self.revert_calls += 1
        return floor


class FakeCanvas:
    """Canvas duck-type: records set_floor calls."""

    def __init__(self):
        self.floors = []

    def set_floor(self, floor):
        self.floors.append(floor)


def make_floor() -> FloorDesign:
    return FloorDesign(
        floor_id="f1",
        name="Floor 1",
        calibration=Calibration(
            width_px=100, height_px=100, feet_per_pixel=1.0,
            image_sha256="a" * 64,
        ),
        view_state=ViewState(),
        aps=[APRecord(
            id="ap-1", name="AP ap-1", enabled=True,
            x_ft=10.0, y_ft=10.0, mounting_height_ft=9.0, rotation_deg=0.0,
            pattern_plane="azimuth",
            bands={b: BandConfig(enabled=(b == "5"),
                                 antenna_id=("omni_dipole_2dbi" if b == "5" else ""),
                                 channel=(36 if b == "5" else (1 if b == "2.4" else 5)),
                                 width_mhz=20) for b in VALID_BANDS},
            tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
            est_phy_mbps=0.0, channel_source="manual",
        )],
    )


def wait_until(predicate, timeout_s=5.0, poll_s=0.005):
    """Spin the Qt event loop until ``predicate()`` is true (or timeout)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.instance().processEvents()
        if predicate():
            return True
        time.sleep(poll_s)
    return predicate()


def make_panel(loop=None, proposer=None, canvas=None, recompute=None,
               max_iterations=20):
    panel = OptimizationPanel(
        proposer=proposer if proposer is not None else FakeProposer(),
        loop_factory=(lambda p, cfg: loop) if loop is not None else None,
        config_path="config.yaml",
        canvas=canvas,
        recompute=recompute,
        max_iterations=max_iterations,
    )
    panel.set_floor(make_floor())
    return panel


# ------------------------------------------------------------- run lifecycle


def test_run_completes_and_populates_iteration_table():
    loop = FakeLoop(n_iterations=4)
    panel = make_panel(loop=loop)
    statuses = []
    panel.status_message.connect(statuses.append)

    panel.run()
    assert wait_until(lambda: loop.run_calls == 1)
    assert wait_until(lambda: panel.last_result is not None)
    QApplication.instance().processEvents()

    table = panel.iteration_table
    assert table.rowCount() == 4
    assert table.columnCount() == len(ITERATION_COLUMNS)
    assert table.horizontalHeaderItem(0).text() == "iteration"
    # Row 1: iteration=1, score_before=0.0, score_after=1.0, applied=True
    assert table.item(0, 0).text() == "1"
    assert float(table.item(0, 1).text()) == 0.0
    assert float(table.item(0, 2).text()) == 1.0
    assert table.item(0, 3).text() == "True"
    assert table.item(0, 4).text() == "improved"
    # Buttons back to idle state.
    assert panel.run_button.isEnabled()
    assert not panel.stop_button.isEnabled()
    assert panel.revert_button.isEnabled()  # best_state_path was set
    assert any("finished" in s for s in statuses)


def test_run_does_not_block_the_event_loop():
    """run() returns immediately; the loop executes on a worker QThread and
    signals back to the GUI thread (queued) while events keep flowing."""
    loop = FakeLoop(n_iterations=5, per_iter_s=0.05)
    panel = make_panel(loop=loop)

    main_id = threading.get_ident()
    signal_threads = []
    panel.run_finished.connect(lambda _r: signal_threads.append(threading.get_ident()))

    t0 = time.monotonic()
    panel.run()
    elapsed = time.monotonic() - t0
    # run() must not wait for the ~0.25 s loop to finish.
    assert elapsed < 0.2, f"run() blocked the caller for {elapsed:.3f}s"
    assert wait_until(lambda: panel.running)

    # GUI thread stays responsive while the worker runs: a QTimer fires.
    from PyQt6.QtCore import QTimer
    ticks = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start()
    assert wait_until(lambda: panel.last_result is not None, timeout_s=5.0)
    timer.stop()
    assert ticks, "event loop was starved while the loop ran"
    assert signal_threads and signal_threads[0] == main_id, (
        "run_finished must be delivered on the GUI thread")


def test_double_run_is_refused_while_running():
    loop = FakeLoop(n_iterations=200, per_iter_s=0.02)
    panel = make_panel(loop=loop)
    panel.run()
    assert wait_until(lambda: panel.running)
    panel.run()  # second call must be a no-op, not a second thread
    assert loop.run_calls == 1
    panel.stop()
    assert wait_until(lambda: not panel.running)


def test_stop_interrupts_cleanly():
    loop = FakeLoop(n_iterations=500, per_iter_s=0.005)
    panel = make_panel(loop=loop)
    panel.run()
    assert wait_until(lambda: loop.run_calls == 1)
    time.sleep(0.02)
    panel.stop()
    assert loop.stopped
    assert wait_until(lambda: panel.last_result is not None, timeout_s=5.0)
    QApplication.instance().processEvents()
    result = panel.last_result
    assert result.stopped_reason == "stopped"
    assert result.iterations  # partial records surfaced, not lost
    assert len(result.iterations) < 500
    assert panel.iteration_table.rowCount() == len(result.iterations)
    assert not panel.stop_button.isEnabled()
    assert panel.run_button.isEnabled()


def test_stop_when_nothing_running_is_safe():
    panel = make_panel(loop=FakeLoop())
    panel.stop()  # must not raise


def test_run_without_floor_reports_and_does_not_start():
    panel = make_panel(loop=FakeLoop())
    panel.set_floor(None)
    statuses = []
    panel.status_message.connect(statuses.append)
    panel.run()
    assert any("floor" in s for s in statuses)
    assert not panel.running


def test_loop_exception_surfaces_as_run_failed():
    class BoomLoop:
        def run(self, floor, max_iterations=20):
            raise RuntimeError("engine exploded")

    panel = make_panel(loop=BoomLoop())
    failures = []
    panel.run_failed.connect(failures.append)
    panel.run()
    assert wait_until(lambda: len(failures) == 1, timeout_s=5.0)
    QApplication.instance().processEvents()
    assert "engine exploded" in failures[0]
    assert panel.run_button.isEnabled()  # restored after failure


# ------------------------------------------------------------- best_state revert


def test_revert_button_restores_best_state_and_refreshes_canvas():
    loop = FakeLoop(n_iterations=3)
    canvas = FakeCanvas()
    recomputes = []
    panel = make_panel(loop=loop, canvas=canvas,
                       recompute=lambda region: recomputes.append(region))
    floor = panel._floor
    panel.run()
    assert wait_until(lambda: panel.last_result is not None)
    QApplication.instance().processEvents()
    assert panel.revert_button.isEnabled()

    reverted = panel.revert_to_best()
    assert loop.revert_calls == 1
    assert reverted is floor  # best_state restore returns the floor
    assert canvas.floors == [floor]  # canvas refreshed with the reverted floor
    assert recomputes == [None]  # tensor recompute hook fired once
    panel.revert_to_best()
    assert loop.revert_calls == 2


def test_revert_without_loop_reports_safely():
    panel = OptimizationPanel(proposer=FakeProposer(), loop_factory=None,
                              config_path="nonexistent-config.yaml")
    panel.set_floor(make_floor())
    statuses = []
    panel.status_message.connect(statuses.append)
    assert panel.revert_to_best() is None
    assert any("revert" in s.lower() for s in statuses)


# ------------------------------------------------------- config label / degradation


def test_config_label_shows_multimodal_and_text_model_paths():
    panel = make_panel(loop=FakeLoop())
    text = panel.config_text
    assert "fake-mm-model" in text
    assert "fake-text-model" in text
    assert "FakeProposer" in text  # label names the active proposer type


def test_config_label_reports_unavailable_proposer():
    panel = OptimizationPanel(proposer=None, loop_factory=None,
                              config_path="definitely-not-a-config-file.yaml")
    # Without rfbengine.vlm/config the label must degrade, not raise.
    assert "unavailable" in panel.config_text.lower()


def test_run_disabled_with_tooltip_when_optimizer_unimportable(monkeypatch):
    """Graceful degradation: no loop_factory AND rfbengine.optimizer missing."""
    monkeypatch.setitem(sys.modules, "rfbengine.optimizer", None)
    panel = OptimizationPanel(proposer=None, loop_factory=None,
                              config_path="definitely-not-a-config-file.yaml")
    assert not panel.engine_available
    assert not panel.run_button.isEnabled()
    tooltip = panel.run_button.toolTip()
    assert tooltip and "optimizer" in tooltip.lower()
    panel.run()  # must be a safe no-op
    assert not panel.running


def test_engine_available_with_injected_loop_factory():
    panel = make_panel(loop=FakeLoop())
    assert panel.engine_available
    assert panel.run_button.isEnabled()
