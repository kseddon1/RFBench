# SPDX-License-Identifier: MIT
"""RFBench M3 — VLM optimization panel (goal spec §10 loop, UI side).

:class:`OptimizationPanel` is a ``QDockWidget`` that drives the
:mod:`rfbengine.optimizer` fit loop **off the GUI thread**:

* ``run()`` starts a :class:`QThread` worker executing ``VLMFitLoop.run``;
  results/errors come back via queued signals, so the event loop never blocks.
* ``stop()`` requests cooperative cancellation: if the loop exposes ``stop()``
  it is called (loop implementations own their interruption semantics); the
  panel also flips an internal flag so ``run()`` refuses to start while a
  worker is in flight.
* The iteration table (``QTableWidget``) shows, per iteration: iteration,
  score_before, score_after, applied, reason — read defensively from the
  engine's ``IterationRecord`` (fields pinned in docs/ARCHITECTURE.md).
* The best_state revert button calls ``loop.revert_to_best(floor)`` and
  refreshes the canvas when one is attached.
* The config label reports the active model path (multimodal vs text-only),
  derived from the proposer built by G's ``rfbengine.vlm.get_proposer``
  factory when config.yaml is loadable.

Graceful degradation
--------------------
``rfbengine.optimizer`` (Agent H) may not be importable yet. The panel then
disables the Run button with an explanatory tooltip instead of raising; an
injected ``loop_factory`` / ``proposer`` (tests, or a future engine drop)
re-enables it. Nothing outside ``rfbui/`` imports Qt.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

__all__ = ["OptimizationPanel", "ITERATION_COLUMNS", "_LoopThread"]

#: Iteration table columns (goal spec §10 step 6; ARCHITECTURE M3 pin).
ITERATION_COLUMNS: tuple[str, ...] = (
    "iteration",
    "score_before",
    "score_after",
    "applied",
    "reason",
)


class _LoopThread(QThread):
    """Worker thread: runs ``loop.run(floor, max_iterations)`` off the GUI thread.

    Emits ``finished_ok(result)`` on success or ``finished_err(message)`` on
    any exception. Signals are queued to the panel (different thread), so the
    GUI event loop is never blocked.
    """

    finished_ok = pyqtSignal(object)
    finished_err = pyqtSignal(str)

    def __init__(
        self,
        loop: Any,
        floor: Any,
        max_iterations: int = 20,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._loop = loop
        self._floor = floor
        self._max_iterations = int(max_iterations)

    def run(self) -> None:  # noqa: D102 (QThread entry, runs in worker thread)
        try:
            result = self._loop.run(self._floor, self._max_iterations)
        except BaseException as exc:  # surfaced to the GUI thread, never swallowed
            self.finished_err.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished_ok.emit(result)


class OptimizationPanel(QDockWidget):
    """VLM optimization dock: run/stop, iteration table, best_state revert.

    Parameters
    ----------
    parent:
        Optional Qt parent.
    proposer:
        Injected proposer (tests / custom paths). When None, the panel tries
        to build one from ``config.yaml`` via :func:`rfbengine.vlm.get_proposer`.
    loop_factory:
        Injected ``callable(proposer, config_path) -> loop``. When None, the
        panel tries :class:`rfbengine.optimizer.VLMFitLoop`. A loop must
        implement ``run(floor, max_iterations)`` and, for stop support, an
        optional ``stop()``.
    config_path:
        Path to config.yaml (default: ``config.yaml`` in the CWD).
    canvas:
        Optional :class:`rfbui.canvas.CanvasView`; refreshed after a successful
        best_state revert.
    recompute:
        Optional ``callable(region|None)`` invoked after revert (e.g. the
        MainWindow dirty hook) so tensors/heatmap follow the restored floor.
    """

    run_finished = pyqtSignal(object)  # OptimizationResult
    run_failed = pyqtSignal(str)
    state_reverted = pyqtSignal(object)  # reverted FloorDesign
    status_message = pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        proposer: Any = None,
        loop_factory: Optional[Callable[[Any, str], Any]] = None,
        config_path: str = "config.yaml",
        canvas: Any = None,
        recompute: Optional[Callable[[Any], None]] = None,
        max_iterations: int = 20,
    ) -> None:
        super().__init__("VLM Optimization", parent)
        self._proposer = proposer
        self._loop_factory = loop_factory
        self._config_path = config_path
        self._canvas = canvas
        self._recompute = recompute
        self._max_iterations = int(max_iterations)
        self._thread: Optional[_LoopThread] = None
        self._last_result: Any = None
        self._last_loop: Any = None
        self._floor: Any = None

        # ---- content widget ----
        # QDockWidget already owns an internal layout; parenting controls to
        # the dock itself leaves them unmanaged (Qt refuses the second layout:
        # 'QLayout: Attempting to add QLayout ... already has a layout').
        # Standard pattern: controls live in a content widget, docked via
        # setWidget (fixed 2026-12-26, M5 interactive smoke).
        content = QWidget()
        content.setObjectName("vlm_content")

        # ---- controls ----
        self.run_button = QPushButton("Run", content)
        self.run_button.setObjectName("vlm_run_button")
        self.stop_button = QPushButton("Stop", content)
        self.stop_button.setObjectName("vlm_stop_button")
        self.stop_button.setEnabled(False)
        self.revert_button = QPushButton("Revert to best_state", content)
        self.revert_button.setObjectName("vlm_revert_button")
        self.revert_button.setEnabled(False)

        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.revert_button)

        # ---- iteration table ----
        self.iteration_table = QTableWidget(0, len(ITERATION_COLUMNS), content)
        self.iteration_table.setObjectName("vlm_iteration_table")
        self.iteration_table.setHorizontalHeaderLabels(list(ITERATION_COLUMNS))
        self.iteration_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.iteration_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        # ---- config label (active model path) ----
        self.config_label = QLabel(content)
        self.config_label.setObjectName("vlm_config_label")
        self.config_label.setWordWrap(True)

        self.status_label = QLabel(content)
        self.status_label.setObjectName("vlm_status_label")
        self.status_label.setWordWrap(True)

        layout = QVBoxLayout(content)
        layout.addLayout(buttons)
        layout.addWidget(self.iteration_table, stretch=1)
        layout.addWidget(self.config_label)
        layout.addWidget(self.status_label)
        self.setWidget(content)

        self.run_button.clicked.connect(self.run)
        self.stop_button.clicked.connect(self.stop)
        self.revert_button.clicked.connect(self.revert_to_best)

        self._refresh_availability()
        self._update_config_label()

    # ------------------------------------------------------------ availability

    @property
    def engine_available(self) -> bool:
        """True when a fit loop can be constructed (engine importable or injected)."""
        return self._loop_factory is not None or _optimizer_module() is not None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    @property
    def last_result(self) -> Any:
        return self._last_result

    def set_floor(self, floor: Any) -> None:
        """Set the floor the loop optimizes (and reverts)."""
        self._floor = floor

    def _refresh_availability(self) -> None:
        if self.engine_available:
            self.run_button.setEnabled(True)
            self.run_button.setToolTip("")
        else:
            self.run_button.setEnabled(False)
            self.run_button.setToolTip(
                "rfbengine.optimizer (Agent H) is not importable yet; "
                "the optimization loop cannot run."
            )

    # ------------------------------------------------------------- config label

    def _update_config_label(self) -> None:
        proposer = self._proposer
        if proposer is None:
            proposer = _build_proposer(self._config_path)
            self._proposer = proposer  # cache: avoids repeated file reads
        if proposer is None:
            self.config_label.setText(
                "VLM: unavailable (rfbengine.vlm not importable or no config)"
            )
            return
        mm = getattr(proposer, "multimodal_model", None)
        text_model = getattr(proposer, "text_model", None)
        if text_model is None:
            text_model = getattr(proposer, "model", None)
        endpoint = getattr(proposer, "endpoint", None)
        parts = [f"VLM proposer: {type(proposer).__name__}"]
        if mm:
            parts.append(f"multimodal: {mm}")
        if text_model:
            parts.append(f"text-only fallback: {text_model}")
        if not mm and text_model:
            parts.append("path: text-only (PNG never sent)")
        if endpoint:
            parts.append(f"endpoint: {endpoint}")
        self.config_label.setText(" | ".join(parts))

    @property
    def config_text(self) -> str:
        return self.config_label.text()

    # -------------------------------------------------------------------- run

    def run(self) -> None:
        """Start the fit loop on a worker thread (never blocks the event loop)."""
        if self.running:
            self.status_message.emit("loop already running")
            return
        if not self.engine_available:
            self.status_message.emit(
                "optimizer engine unavailable; run disabled"
            )
            return
        if self._floor is None:
            self.status_message.emit("no floor set; call set_floor() first")
            return

        loop = self._make_loop()
        if loop is None:
            self.status_message.emit("failed to construct optimization loop")
            return
        self._last_loop = loop

        thread = _LoopThread(loop, self._floor, self._max_iterations, self)
        thread.finished_ok.connect(self._on_loop_finished)
        thread.finished_err.connect(self._on_loop_failed)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread

        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.revert_button.setEnabled(False)
        self.iteration_table.setRowCount(0)
        self.status_message.emit("optimization running…")
        thread.start()

    def _make_loop(self) -> Any:
        if self._loop_factory is not None:
            return self._loop_factory(self._proposer, self._config_path)
        optimizer = _optimizer_module()
        if optimizer is None:
            return None
        proposer = self._proposer
        if proposer is None:
            proposer = _build_proposer(self._config_path)
            self._proposer = proposer
        return optimizer.VLMFitLoop(
            proposer, config_path=self._config_path
        )

    def stop(self) -> None:
        """Request cooperative cancellation of the running loop."""
        if not self.running:
            self.status_message.emit("nothing running")
            return
        loop = self._last_loop
        stopper = getattr(loop, "stop", None)
        if callable(stopper):
            try:
                stopper()
            except Exception as exc:  # noqa: BLE001 — report, never crash GUI
                self.status_message.emit(f"loop stop() raised: {exc}")
        else:
            self.status_message.emit(
                "loop has no stop() — cancellation not supported by engine"
            )
        self.status_message.emit("stop requested")

    # ----------------------------------------------------------------- results

    def _on_loop_finished(self, result: Any) -> None:
        self._last_result = result
        self._populate_table(result)
        self.run_button.setEnabled(self.engine_available)
        self.stop_button.setEnabled(False)
        best_path = getattr(result, "best_state_path", None)
        self.revert_button.setEnabled(bool(best_path))
        converged = getattr(result, "converged", None)
        reason = getattr(result, "stopped_reason", "")
        self.status_message.emit(
            f"loop finished (converged={converged}, reason={reason!r})"
        )
        self.run_finished.emit(result)

    def _on_loop_failed(self, message: str) -> None:
        self.run_button.setEnabled(self.engine_available)
        self.stop_button.setEnabled(False)
        self.status_message.emit(f"loop failed: {message}")
        self.run_failed.emit(message)

    def _populate_table(self, result: Any) -> None:
        iterations = tuple(getattr(result, "iterations", ()) or ())
        self.iteration_table.setRowCount(len(iterations))
        for row, record in enumerate(iterations):
            values = (
                _record_get(record, "iteration", row),
                _record_get(record, "score_before", ""),
                _record_get(record, "score_after", ""),
                _record_get(record, "applied", ""),
                _record_get(record, "reason", ""),
            )
            for col, value in enumerate(values):
                self.iteration_table.setItem(
                    row, col, QTableWidgetItem("" if value is None else str(value))
                )

    # ------------------------------------------------------------------ revert

    def revert_to_best(self) -> Any:
        """One-click revert: ``loop.revert_to_best(floor)`` + canvas refresh."""
        loop = self._last_loop
        if loop is None or self._floor is None:
            self.status_message.emit("nothing to revert (no loop/floor)")
            return None
        reverted = loop.revert_to_best(self._floor)
        self._floor = reverted
        if self._canvas is not None:
            try:
                self._canvas.set_floor(reverted)
            except Exception as exc:  # noqa: BLE001
                self.status_message.emit(f"canvas refresh failed: {exc}")
        if self._recompute is not None:
            try:
                self._recompute(None)
            except Exception as exc:  # noqa: BLE001
                self.status_message.emit(f"recompute hook failed: {exc}")
        self.status_message.emit("reverted to best_state")
        self.state_reverted.emit(reverted)
        return reverted


# ------------------------------------------------------------------- engine glue


def _optimizer_module() -> Any:
    """Import rfbengine.optimizer if present; None when not yet available."""
    try:
        import rfbengine.optimizer as optimizer  # Agent H owns this module

        return optimizer
    except Exception:  # noqa: BLE001 — ModuleNotFoundError today, may change
        return None


def _build_proposer(config_path: str) -> Any:
    """Build a proposer from config.yaml via G's factory; None on any failure."""
    try:
        import rfbengine.vlm as vlm

        config = vlm.load_config(config_path)
        return vlm.get_proposer(config)
    except Exception:  # noqa: BLE001 — missing module/config must degrade gracefully
        return None


def _record_get(record: Any, name: str, default: Any) -> Any:
    """Defensive field read: dataclass attr, mapping key, or default."""
    if record is None:
        return default
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)
