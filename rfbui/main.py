"""RFBench M2 — MainWindow: single QUndoStack, canvas + AP dock wiring.

Contracts (docs/ARCHITECTURE.md "M2 UI contracts"):
- MainWindow owns the ONE QUndoStack (Ctrl+Z / Ctrl+Y) shared by the canvas
  entity commands and the AP table model's bulk-edit commands.
- The AP dock is a non-modal QDockWidget holding a QTableView backed by
  :class:`rfbui.apmodel.APTableModel(stack, dispatcher)`.
- Layer checkboxes toggle QGraphicsItem visibility ONLY (spec §7): they never
  mutate stored geometry and never dirty the RF dispatcher.
- Dirty routing (spec §9): the dispatcher callbacks trigger propagation
  recompute + view refresh. The recompute step is injectable
  (``MainWindow(recompute=...)``); the default computes the full signal tensor
  via :func:`rfbengine.propagation.compute_signal` and renders the heatmap.

PyQt6 note (verified on 6.12.2): QUndoStack / QUndoCommand live in
PyQt6.QtGui, NOT PyQt6.QtWidgets.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Optional

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QUndoStack
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QTableView,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from rfbengine.floor import FloorDesign, ProjectDesign
from rfbengine.propagation import compute_signal
from rfbui.apmodel import APTableModel
from rfbui.canvas import LAYERS, LAYER_LABELS, CanvasView
from rfbui.dispatcher import DirtyDispatcher

__all__ = ["MainWindow", "main"]

#: Scope choices for the AP dock (spec §8: Current Floor / All Floors).
SCOPES: tuple[str, ...] = ("Current Floor", "All Floors")


class MainWindow(QMainWindow):
    """Top-level application window (goal spec §7/§8).

    Parameters
    ----------
    project:
        Optional :class:`ProjectDesign` to load immediately.
    dispatcher:
        Optional pre-built :class:`DirtyDispatcher`; one is created if omitted.
    recompute:
        Injectable tensor-recompute hook ``hook(region | None) -> None``. When
        None, the default hook computes the full signal tensor for the current
        floor and renders it as the heatmap layer. Tests inject a recorder.
    """

    def __init__(
        self,
        project: Optional[ProjectDesign] = None,
        dispatcher: Optional[DirtyDispatcher] = None,
        recompute: Optional[Callable[[Any], None]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("RFBench — wireless design workbench")
        self._project: Optional[ProjectDesign] = None
        self._recompute_hook = recompute

        # ---- the single undo stack (canvas + AP model share it) ----
        self.undo_stack = QUndoStack(self)

        # ---- dirty dispatcher (Agent F) + routing wiring (spec §9) ----
        self.dispatcher = dispatcher if dispatcher is not None else DirtyDispatcher()
        self.dispatcher.set_callbacks(self._on_tensor_dirty, self._on_phy_dirty)

        # ---- canvas ----
        self.canvas = CanvasView(
            dispatcher=self.dispatcher, undo_stack=self.undo_stack
        )
        self.setCentralWidget(self.canvas)
        self.canvas.entities_changed.connect(self._sync_ap_rows)
        self.canvas.status_message.connect(self._set_status)

        # ---- toolbar: floor switcher, scope, undo/redo ----
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("main_toolbar")
        toolbar.addWidget(QLabel(" Floor: "))
        self.floor_combo = QComboBox(toolbar)
        self.floor_combo.setObjectName("floor_switcher")
        self.floor_combo.currentIndexChanged.connect(self._switch_floor)
        toolbar.addWidget(self.floor_combo)
        toolbar.addWidget(QLabel(" Scope: "))
        self.scope_combo = QComboBox(toolbar)
        self.scope_combo.setObjectName("scope")
        self.scope_combo.addItems(list(SCOPES))
        toolbar.addWidget(self.scope_combo)

        self.undo_action = toolbar.addAction("Undo", self.undo_stack.undo)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.redo_action = toolbar.addAction("Redo", self.undo_stack.redo)
        self.redo_action.setShortcut(QKeySequence("Ctrl+Y"))

        # ---- layer checkboxes (spec §7): visibility ONLY, never dirty ----
        layer_dock = QDockWidget("Layers", self)
        layer_dock.setObjectName("layers_dock")
        layer_widget = QWidget(layer_dock)
        layer_layout = QVBoxLayout(layer_widget)
        self.layer_checks: dict[str, QCheckBox] = {}
        for layer in LAYERS:
            box = QCheckBox(LAYER_LABELS[layer], layer_widget)
            box.setObjectName(f"layer_{layer}")
            box.setChecked(True)
            box.toggled.connect(
                lambda checked, name=layer: self.canvas.set_layer_visible(
                    name, bool(checked)
                )
            )
            layer_layout.addWidget(box)
            self.layer_checks[layer] = box
        layer_dock.setWidget(layer_widget)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, layer_dock)

        # ---- AP dock (non-modal; QTableView + APTableModel) ----
        self.ap_model = APTableModel(self.undo_stack, self.dispatcher)
        self.ap_table = QTableView(self)
        self.ap_table.setObjectName("ap_table")
        self.ap_table.setModel(self.ap_model)
        self.ap_table.resizeColumnsToContents()
        ap_dock = QDockWidget("APs", self)
        ap_dock.setObjectName("ap_dock")
        ap_dock.setWidget(self.ap_table)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, ap_dock)

        self.statusBar().showMessage("ready")

        if project is not None:
            self.set_project(project)

    # ------------------------------------------------------------------ project

    def set_project(self, project: Optional[ProjectDesign]) -> None:
        """Load a project: populate the floor switcher, show the first floor."""
        self._project = project
        self.floor_combo.blockSignals(True)
        self.floor_combo.clear()
        if project is not None:
            for floor in project.floors:
                self.floor_combo.addItem(floor.name or floor.floor_id)
        self.floor_combo.blockSignals(False)
        if self.floor_combo.count() > 0:
            self.floor_combo.setCurrentIndex(0)
            self._switch_floor(0)
        else:
            self.canvas.set_floor(None)
            self.ap_model.set_floor(None)
        self._sync_layer_checks()

    @property
    def project(self) -> Optional[ProjectDesign]:
        return self._project

    @property
    def current_floor(self) -> Optional[FloorDesign]:
        """The floor currently shown on the canvas / edited by the AP dock."""
        idx = self.floor_combo.currentIndex()
        if self._project is None or idx < 0 or idx >= len(self._project.floors):
            return None
        return self._project.floors[idx]

    @property
    def scope(self) -> str:
        """AP dock scope: 'Current Floor' or 'All Floors' (spec §8)."""
        return self.scope_combo.currentText()

    def _switch_floor(self, index: int) -> None:
        floor = self.current_floor if index >= 0 else None
        self.canvas.set_floor(floor)
        self.ap_model.set_floor(floor)
        self._sync_layer_checks()
        self._set_status(
            f"floor: {floor.name if floor else '(none)'}"
        )

    # ------------------------------------------------------------------ layers

    def _sync_layer_checks(self) -> None:
        """Mirror the floor's stored layer_visibility into the checkboxes."""
        floor = self.canvas.floor
        for layer, box in self.layer_checks.items():
            box.blockSignals(True)
            box.setChecked(True if floor is None else self.canvas.layer_visible(layer))
            box.blockSignals(False)

    # ------------------------------------------------------------------ dirty

    def flush_dirty(self) -> None:
        """Dispatch any coalesced dirty marks now (spec §9)."""
        self.dispatcher.flush()

    def _on_tensor_dirty(self, region: Any) -> None:
        """Dispatcher tensor callback: recompute + refresh views (spec §9)."""
        if self._recompute_hook is not None:
            self._recompute_hook(region)
        else:
            self._default_recompute(region)

    def _on_phy_dirty(self) -> None:
        """Dispatcher PHY-only callback: no RF recompute (spec §9)."""
        self._set_status("phy dirty: estimates refreshed on next edit")

    def _default_recompute(self, region: Any) -> None:
        """Default tensor hook: full signal compute + heatmap render.

        ``region`` is accepted for contract completeness; the M1 propagation
        model is ray-crossing based, so a partial-grid recompute would drop
        cells — full recompute is the only always-correct choice (see
        rfbui/canvas.py module docstring).
        """
        floor = self.canvas.floor
        if floor is None:
            return
        tensor = compute_signal(floor)
        self.canvas.render_heatmap(tensor)

    # ------------------------------------------------------------------ sync

    def _sync_ap_rows(self) -> None:
        """Canvas entity mutations change floor.aps; refresh the AP view."""
        if self.ap_model.floor is not None:
            # Same FloorDesign object: begin/endResetModel refreshes the view.
            self.ap_model.set_floor(self.ap_model.floor)

    def _set_status(self, message: str) -> None:
        self.statusBar().showMessage(message)


def main(argv: Optional[list[str]] = None) -> int:
    """Bootstrap entry point.

    Respects ``QT_QPA_PLATFORM`` from the environment (spec §17): interactive
    runs use WSLg with ``DISPLAY=:0`` (platform ``xcb``); headless runs set
    ``QT_QPA_PLATFORM=offscreen`` externally. This function never overrides
    the platform itself.
    """
    from PyQt6.QtWidgets import QApplication

    args = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(args)
    window = MainWindow()
    window.resize(1200, 800)
    window.show()
    return app.exec()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())