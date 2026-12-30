# SPDX-License-Identifier: MIT
"""RFBench v1.6 — algorithmic optimization panel (replaces the VLM tab).

:class:`AlgorithmOptimizationPanel` is a ``QDockWidget`` that drives the
:mod:`rfbengine.algo_opt` simulated-annealing optimizer **off the GUI thread**:

* ``run()`` starts a :class:`QThread` worker executing
  ``AnnealOptimizer.run(floor, max_iterations)``; results/errors come back via
  queued signals, so the event loop never blocks.
* ``stop()`` requests cooperative cancellation (the engine loop owns its
  interruption semantics via ``threading.Event``); the panel also refuses to
  start a second worker while one is in flight.
* The iteration table (``QTableWidget``) shows, per iteration: iteration,
  energy_before, energy_after, applied, reason — read defensively from the
  engine's ``AnnealIteration``.
* A finished run refreshes the attached canvas (AP markers + heatmap follow
  the optimized floor) via ``_sync_view_to_floor``; the best_state revert
  button calls ``loop.revert_to_best(floor)`` and refreshes the canvas the
  same way.

No VLM proposer, no model-path label, no PNG render: the v1.6 optimization
path is deterministic headless NumPy (goal v1.6 §5). ``rfbengine/vlm.py``
and ``rfbengine/optimizer.py`` remain importable for backward compatibility
but are NOT wired to this tab. Nothing outside ``rfbui/`` imports Qt.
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

__all__ = ["AlgorithmOptimizationPanel", "ITERATION_COLUMNS", "_LoopThread"]

#: Iteration table columns (goal v1.6 §5/§6 pin).
ITERATION_COLUMNS: tuple[str, ...] = (
    "iteration",
    "energy_before",
    "energy_after",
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
        max_iterations: Optional[int] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._loop = loop
        self._floor = floor
        self._max_iterations = max_iterations
        self._max_iterations = (
            None if max_iterations is None else int(max_iterations)
        )

    def run(self) -> None:  # noqa: D102 (QThread entry, runs in worker thread)
        try:
            result = self._loop.run(self._floor, self._max_iterations)
        except BaseException as exc:  # surfaced to the GUI thread, never swallowed
            self.finished_err.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished_ok.emit(result)


class AlgorithmOptimizationPanel(QDockWidget):
    """Algorithm optimization dock: run/stop, iteration table, best_state revert.

    Parameters
    ----------
    parent:
        Optional Qt parent.
    loop_factory:
        Injected ``callable(config_path) -> loop`` (tests / custom paths).
        When None the panel constructs :class:`rfbengine.algo_opt.AnnealOptimizer`.
        A loop must implement ``run(floor, max_iterations)`` and, for stop
        support, an optional ``stop()``.
    config_path:
        Path to config.yaml (default: ``config.yaml`` in the CWD).
    canvas:
        Optional :class:`rfbui.canvas.CanvasView`; refreshed after a successful
        best_state revert.
    recompute:
        Optional ``callable(region|None)`` invoked after revert (e.g. the
        MainWindow dirty hook) so tensors/heatmap follow the restored floor.
    max_iterations:
        Iteration cap handed to ``loop.run``; None => engine config value
        (``algo_optimizer.max_iterations``, default 200).
    seed:
        RNG seed override; None => config ``algo_optimizer.seed``.
    """

    run_finished = pyqtSignal(object)  # AnnealResult
    run_failed = pyqtSignal(str)
    state_reverted = pyqtSignal(object)  # reverted FloorDesign
    status_message = pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        loop_factory: Optional[Callable[[str], Any]] = None,
        config_path: str = "config.yaml",
        canvas: Any = None,
        recompute: Optional[Callable[[Any], None]] = None,
        max_iterations: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__("Algorithm Optimization", parent)
        self._loop_factory = loop_factory
        self._config_path = config_path
        self._canvas = canvas
        self._recompute = recompute
        self._max_iterations = max_iterations
        self._seed = seed
        self._thread: Optional[_LoopThread] = None
        self._last_result: Any = None
        self._last_loop: Any = None
        self._floor: Any = None

        # ---- content widget ----
        # QDockWidget already owns an internal layout; parenting controls to
        # the dock itself leaves them unmanaged (Qt refuses the second layout).
        # Standard pattern: controls live in a content widget, docked via
        # setWidget (fixed 2026-12-26, M5 interactive smoke).
        content = QWidget()
        content.setObjectName("algo_content")

        # ---- controls ----
        self.run_button = QPushButton("Run", content)
        self.run_button.setObjectName("algo_run_button")
        self.stop_button = QPushButton("Stop", content)
        self.stop_button.setObjectName("algo_stop_button")
        self.stop_button.setEnabled(False)
        self.revert_button = QPushButton("Revert to best_state", content)
        self.revert_button.setObjectName("algo_revert_button")
        self.revert_button.setEnabled(False)

        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.revert_button)

        # ---- iteration table ----
        self.iteration_table = QTableWidget(0, len(ITERATION_COLUMNS), content)
        self.iteration_table.setObjectName("algo_iteration_table")
        self.iteration_table.setHorizontalHeaderLabels(list(ITERATION_COLUMNS))
        self.iteration_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.iteration_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        # ---- SA configuration summary (no model path — deterministic path) ----
        self.config_label = QLabel(content)
        self.config_label.setObjectName("algo_config_label")
        self.config_label.setWordWrap(True)

        self.status_label = QLabel(content)
        self.status_label.setObjectName("algo_status_label")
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
        """True when an SA loop can be constructed (engine importable or injected)."""
        return self._loop_factory is not None or _algo_opt_module() is not None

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
                "rfbengine.algo_opt is not importable; "
                "the optimization loop cannot run."
            )

    # ------------------------------------------------------------- config label

    def _update_config_label(self) -> None:
        """Summarize the active SA parameters (seed, temperature schedule).

        Deterministic path: no model, no endpoint — only the knobs that make
        the run reproducible.
        """
        cfg = _load_algo_config(self._config_path)
        algo = cfg.get("algo_optimizer") or {}
        if not isinstance(algo, dict):
            algo = {}

        def _fmt(key: str, default: Any) -> Any:
            value = algo.get(key, default)
            return value

        parts = [
            "SA optimizer: simulated annealing + graph-coloring repair",
            f"seed: {_fmt('seed', 42)}",
            f"t0: {_fmt('t0', 5.0)} -> t_min: {_fmt('t_min', 0.01)} "
            f"(cooling {_fmt('cooling', 0.95)})",
            f"lam_cov: {_fmt('lam_cov', 1.0)}, lam_cci: {_fmt('lam_cci', 1.0)}, "
            f"sinr_floor_db: {_fmt('sinr_floor_db', 15.0)}",
        ]
        self.config_label.setText(" | ".join(parts))

    @property
    def config_text(self) -> str:
        return self.config_label.text()

    # -------------------------------------------------------------------- run

    def run(self) -> None:
        """Start the SA loop on a worker thread (never blocks the event loop)."""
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
            return self._loop_factory(self._config_path)
        algo_opt = _algo_opt_module()
        if algo_opt is None:
            return None
        kwargs = {"config_path": self._config_path}
        if self._seed is not None:
            kwargs["seed"] = self._seed
        return algo_opt.AnnealOptimizer(**kwargs)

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
        self._sync_view_to_floor()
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
        # A failed loop may have left the floor partially mutated; sync the view
        # to the actual model state instead of leaving a stale rendering.
        self._sync_view_to_floor()
        self.run_failed.emit(message)

    def _populate_table(self, result: Any) -> None:
        iterations = tuple(getattr(result, "iterations", ()) or ())
        self.iteration_table.setRowCount(len(iterations))
        for row, record in enumerate(iterations):
            values = (
                _record_get(record, "iteration", row),
                _record_get(record, "energy_before", ""),
                _record_get(record, "energy_after", ""),
                _record_get(record, "applied", ""),
                _record_get(record, "reason", ""),
            )
            for col, value in enumerate(values):
                self.iteration_table.setItem(
                    row, col, QTableWidgetItem("" if value is None else str(value))
                )

    # ------------------------------------------------------------------ revert

    def _sync_view_to_floor(self) -> None:
        """Rebuild the canvas scene from ``self._floor`` and recompute views.

        ``AnnealOptimizer.run`` mutates the floor in place (AP positions,
        channels) but is Qt-free by design: it neither dirties the RF
        dispatcher nor touches the scene. Without this sync the on-screen AP
        markers and heatmap stay at the pre-run positions while the model has
        moved — the floor layout rendering diverges from the optimized state,
        and any later floor switch or property edit makes the markers jump.
        Rebuild the scene from the mutated floor and force a tensor recompute
        so the heatmap / CCI follow.
        """
        if self._canvas is None or self._floor is None:
            return
        self._canvas.set_floor(self._floor)
        if self._recompute is not None:
            try:
                self._recompute(None)
            except Exception as exc:  # noqa: BLE001 — report, never crash GUI
                self.status_message.emit(f"view refresh failed: {exc}")

    def revert_to_best(self) -> Any:
        """One-click revert: ``loop.revert_to_best(floor)`` + canvas refresh."""
        loop = self._last_loop
        if loop is None or self._floor is None:
            self.status_message.emit("nothing to revert (no loop/floor)")
            return None
        reverted = loop.revert_to_best(self._floor)
        # Fold the best state into the live FloorDesign object — the one shared
        # by the canvas, the AP table and the MainWindow project — instead of
        # swapping object identity. Otherwise a floor switch after revert
        # resurrects the post-run state from the project's original floor.
        self._floor.aps[:] = reverted.aps
        self._sync_view_to_floor()
        self.status_message.emit("reverted to best_state")
        self.state_reverted.emit(self._floor)
        return self._floor


# ------------------------------------------------------------------- engine glue


def _algo_opt_module() -> Any:
    """Import rfbengine.algo_opt if present; None when not importable."""
    try:
        import rfbengine.algo_opt as algo_opt

        return algo_opt
    except Exception:  # noqa: BLE001 — missing module must degrade gracefully
        return None


def _load_algo_config(path: str) -> dict:
    """Load config.yaml for the label; {} on any failure (label degrades)."""
    try:
        import rfbengine.vlm as vlm

        cfg = vlm.load_config(path)
    except Exception:  # noqa: BLE001 — missing module/config must degrade gracefully
        return {}
    return cfg if isinstance(cfg, dict) else {}


def _record_get(record: Any, name: str, default: Any) -> Any:
    """Defensive field read: dataclass attr, mapping key, or default."""
    if record is None:
        return default
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)