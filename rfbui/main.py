# SPDX-License-Identifier: MIT
"""RFBench M5 — MainWindow: the application shell.

Contracts (docs/ARCHITECTURE.md "M5 application-shell contracts"):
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
- M5 shell: ``&File`` menu (New Project / Open Bundle / Save Bundle /
  Save Bundle As / Import Floor-Plan Image / Export… / About RFBench… /
  Exit), tool-palette
  toolbar (9 exclusive canvas tools + Fit + Unlock Floor), modeless
  ExportDialog. All file pickers route through the monkeypatchable module-level
  helpers ``_pick_open_bundle`` / ``_pick_save_bundle`` / ``_pick_image_file``.

v1.5 (goal RFBench_Canvas_Tools_GOAL.md):
- ALL docks live in the LEFT dock area, tabified as one sidebar: Layers /
  APs / Signal Strength (goal §6 moves the AP dock LEFT).
- The tensor callback renders BOTH the signal heatmap and the CCI layer
  (``rfbengine.propagation.compute_cci``) when dirty.
- The Signal Strength tab holds the display-only signal-strength mask sliders
  (``canvas.set_signal_mask`` — no RF recompute) and an explicit Re-calculate
  button (marks tensor-dirty + flushes → forced recompute).
- Placed-AP radio defaults come from ``config.yaml`` ``defaults.ap``
  (``canvas.ap_defaults``); antenna default there is omni_dipole_2dbi.
- Canvas AP selection highlights the matching row in the AP table.

PyQt6 note (verified on 6.12.2): QUndoStack / QUndoCommand / QActionGroup
live in PyQt6.QtGui, NOT PyQt6.QtWidgets.
"""

from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import numpy as np

from PyQt6.QtCore import QEvent, QSize, Qt
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QImage,
    QKeySequence,
    QUndoStack,
)
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTableView,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from rfbengine.bundle import (
    BundleError,
    get_floor_plan_bytes,
    import_floor_plan,
    load_bundle,
    save_bundle,
)
from rfbengine.floor import VALID_BANDS, Calibration, FloorDesign, ProjectDesign, ViewState
from rfbengine.propagation import compute_cci, compute_signal, load_material_losses
from rfbengine.survey import calibrated_material_losses
from rfbui.apmodel import APTableModel
from rfbui.canvas import (
    BAND_LABELS,
    LAYERS,
    LAYER_LABELS,
    CanvasView,
    Tool,
    radio_bands_of,
)
from rfbui.dispatcher import DirtyDispatcher
from rfbui.export_dialog import ExportDialog
from rfbui.antenna_panel import AntennaManagerPanel
from rfbui.wall_obstacle_panel import WallObstacleManagerPanel
from rfbui.survey_panel import SurveyPanel
from rfbui.ap_panel import APPanel
from rfbui.toolbar_icons import toolbar_icon
from rfbui.layers_panel import LayerPanel
from rfbui.signal_panel import SignalPanel

__all__ = [
    "MainWindow",
    "main",
    "_pick_open_bundle",
    "_pick_save_bundle",
    "_pick_image_file",
]

#: Scope choices for the AP dock (spec §8: Current Floor / All Floors).
SCOPES: tuple[str, ...] = ("Current Floor", "All Floors")

#: Repo root (rfbui/main.py -> parent -> parent); config.yaml lives there.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(_REPO_ROOT, "config.yaml")

#: Human-friendly labels for the nine canvas tools (objectNames are pinned:
#: ``tool_<Tool value>``; texts are not part of the contract).
TOOL_LABELS: dict[str, str] = {
    "pan": "Pan",
    "calibrate": "Calibrate",
    "wall": "Wall",
    "obstacle": "Obstacle",
    "zone": "Zone",
    "ap_place": "AP Place",
    "measure": "Measure",
    "select": "Select",
    "erase": "Erase",
    "survey_stamp": "Survey",
}

#: Hover help for the tool palette (what the tool does + how to use it).
TOOL_TIPS: dict[str, str] = {
    "pan": "Pan — drag to move the view; scroll to zoom. Arrow keys pan too.",
    "calibrate": "Calibrate — click two points a known distance apart to set "
                 "the floor-plan scale.",
    "wall": "Wall — click to start, click to add corners; Enter or double-click "
            "to finish, Esc to cancel.",
    "obstacle": "Obstacle — drag a rectangle (racks, elevators, stairs…).",
    "zone": "Zone — click the corners of a ceiling-height zone; Enter to finish.",
    "ap_place": "AP Place — click to place an access point; drag an AP to move "
                "it, R rotates the selected AP.",
    "measure": "Measure — drag (or click twice) to measure a distance.",
    "select": "Select — click to select; drag to move; arrow keys nudge, +/- "
              "lengthen or shorten a wall; right-click for properties.",
    "erase": "Erase — click a wall, obstacle, zone or AP to delete it.",
    "survey_stamp": "Survey Stamp — record a walk-survey reading where you click "
                    "(used by the RF Calibration tab).",
}

#: Separator goes AFTER these tools (groups: navigate | scale | draw |
#: inspect/edit | survey), keeping the pinned enum order.
_TOOL_GROUP_ENDS = frozenset({"pan", "calibrate", "ap_place", "erase"})

_TOOLBAR_QSS = """
QToolBar {
    background: #ffffff; border: none; border-bottom: 1px solid #e2e8f0;
    spacing: 2px; padding: 3px 6px;
}
QToolBar::separator { background: #e2e8f0; width: 1px; margin: 6px 4px; }
QToolButton {
    color: #334155; background: transparent;
    border: 1px solid transparent; border-radius: 6px;
    padding: 2px 3px;
}
QToolButton:hover { background: #f1f5f9; border-color: #e2e8f0; }
QToolButton:pressed { background: #e2e8f0; }
QToolButton:checked {
    background: #ccfbf1; color: #0f766e; border-color: #5eead4; font-weight: 600;
}
QToolButton:disabled { color: #cbd5e1; }
QLabel[role="caption"] {
    color: #64748b; font-weight: 700; font-size: 7pt; letter-spacing: 1px;
}
QComboBox { min-height: 22px; }
"""


# ------------------------------------------------------------- file pickers
# Module-level helpers: tests monkeypatch these instead of fighting
# QFileDialog. Each returns "" when the user cancels.


def _pick_open_bundle(parent=None) -> str:
    """QFileDialog open filter pinned by the M5 contract."""
    path, _ = QFileDialog.getOpenFileName(
        parent, "Open Bundle", "", "Wireless survey (*.wsurvey)"
    )
    return path or ""


def _pick_save_bundle(parent=None, suggested: str = "survey.wsurvey") -> str:
    path, _ = QFileDialog.getSaveFileName(
        parent, "Save Bundle", suggested, "Wireless survey (*.wsurvey)"
    )
    return path or ""


def _pick_image_file(parent=None) -> str:
    path, _ = QFileDialog.getOpenFileName(
        parent,
        "Import Floor-Plan Image",
        "",
        "Floor plans (*.png *.jpg *.jpeg *.bmp)",
    )
    return path or ""


class MainWindow(QMainWindow):
    """Top-level application window (goal spec §7/§8, M5 shell).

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
        self._bundle_path: Optional[str] = None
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
        # v1.5: canvas AP selection highlights the matching table row.
        self.canvas.selection_changed.connect(self._on_canvas_selection)
        # v1.5: placed-AP radio defaults from config.yaml defaults.ap.
        self.canvas.ap_defaults = self._load_ap_defaults()
        # Keep the tool-palette check state tracking canvas.tool even when
        # something calls canvas.set_tool directly (wrap, don't subclass).
        _base_set_tool = self.canvas.set_tool

        def _set_tool_synced(tool) -> None:
            _base_set_tool(tool)
            self._sync_tool_actions()

        self.canvas.set_tool = _set_tool_synced

        # ---- toolbar: floor switcher, scope, undo/redo ----
        toolbar = self.addToolBar("Main")
        toolbar.setObjectName("main_toolbar")
        self._style_toolbar(toolbar)
        self.floor_combo = QComboBox(toolbar)
        self.floor_combo.setObjectName("floor_switcher")
        self.floor_combo.setMinimumWidth(120)
        self.floor_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.floor_combo.setToolTip("Floor being edited")
        self.floor_combo.currentIndexChanged.connect(self._switch_floor)
        toolbar.addWidget(self._captioned("Floor", self.floor_combo, toolbar))
        self.scope_combo = QComboBox(toolbar)
        self.scope_combo.setObjectName("scope")
        self.scope_combo.addItems(list(SCOPES))
        self.scope_combo.setToolTip("Floor scope — not used yet; Export… has its own "
                                    "Current Floor / All Floors choice")
        toolbar.addWidget(self._captioned("Scope", self.scope_combo, toolbar))
        toolbar.addSeparator()

        self.undo_action = toolbar.addAction(toolbar_icon("undo"), "Undo",
                                             self.undo_stack.undo)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.redo_action = toolbar.addAction(toolbar_icon("redo"), "Redo",
                                             self.undo_stack.redo)
        self.redo_action.setShortcut(QKeySequence("Ctrl+Y"))
        # Only enabled when there is something to undo/redo; the tooltip
        # names the edit (e.g. "Undo Move AP ap-1  (Ctrl+Z)").
        self.undo_stack.canUndoChanged.connect(self.undo_action.setEnabled)
        self.undo_stack.canRedoChanged.connect(self.redo_action.setEnabled)
        self.undo_stack.undoTextChanged.connect(
            lambda t: self.undo_action.setToolTip(
                f"Undo {t}  (Ctrl+Z)" if t else "Undo  (Ctrl+Z)"))
        self.undo_stack.redoTextChanged.connect(
            lambda t: self.redo_action.setToolTip(
                f"Redo {t}  (Ctrl+Y)" if t else "Redo  (Ctrl+Y)"))
        self.undo_action.setEnabled(self.undo_stack.canUndo())
        self.redo_action.setEnabled(self.undo_stack.canRedo())
        self.undo_action.setToolTip("Undo  (Ctrl+Z)")
        self.redo_action.setToolTip("Redo  (Ctrl+Y)")

        # ---- layer checkboxes (spec §7): visibility ONLY, never dirty ----
        layer_dock = QDockWidget("Layers", self)
        layer_dock.setObjectName("layers_dock")
        # heatmap (Signal) and cci checkboxes live on the Signal Strength tab,
        # not here — see _build_signal_dock. Cards keep objectName layer_<key>.
        self.layer_panel = LayerPanel(
            {k: LAYER_LABELS[k] for k in LAYERS if k not in ("heatmap", "cci")},
            on_toggle=lambda name, visible: self.canvas.set_layer_visible(name, visible),
            parent=layer_dock)
        self.layer_checks: dict[str, QCheckBox] = dict(self.layer_panel.checks)
        layer_dock.setWidget(self.layer_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, layer_dock)

        # ---- AP dock (non-modal; QTableView + APTableModel). v1.5: LEFT
        # dock area — tabified into the one left sidebar (goal §6). ----
        self.ap_model = APTableModel(self.undo_stack, self.dispatcher)
        self.ap_table = QTableView(self)
        self.ap_table.setObjectName("ap_table")
        self.ap_table.setModel(self.ap_model)
        self.ap_table.resizeColumnsToContents()
        self.ap_dock = QDockWidget("APs", self)
        self.ap_dock.setObjectName("ap_dock")
        self.ap_panel = APPanel(self.ap_table, self.ap_model, parent=self.ap_dock)
        self.ap_dock.setWidget(self.ap_panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.ap_dock)

        # ---- M5: tool palette toolbar (9 exclusive canvas tools + Fit +
        # Unlock Floor) ----
        self._build_tool_palette()

        # ---- M5: &File menu ----
        self._build_file_menu()

        # ---- v1.6+: Antenna + Wall/Obstacle manager panels + Signal Strength
        # tab, all in the LEFT sidebar, tabified as one group:
        # Layers / APs / Antennas / Walls & Obstacles / Signal Strength.
        # (The algorithmic optimization tab was removed per user request.) ----
        self.antenna_panel = AntennaManagerPanel(parent=self)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.antenna_panel)
        self.wall_obstacle_panel = WallObstacleManagerPanel(parent=self)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.wall_obstacle_panel)
        self.signal_dock = self._build_signal_dock()
        # ---- v1.7: RF Calibration (measured survey -> material deltas) ----
        self.survey_panel = SurveyPanel(
            parent=self, canvas=self.canvas, dispatcher=self.dispatcher,
            project_getter=lambda: self._project, config_path=DEFAULT_CONFIG_PATH,
            bundle_dir_getter=lambda: (os.path.dirname(self._bundle_path)
                                       if self._bundle_path else None))
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.survey_panel)
        self.survey_panel.status_message.connect(self._set_status)
        # Apply/Clear: show the re-predicted heatmap immediately.
        self.survey_panel.calibration_changed.connect(lambda _cal: self.flush_dirty())
        # Tab order: Layers, APs, Antennas, Walls & Obstacles, Signal Strength.
        self.tabifyDockWidget(layer_dock, self.ap_dock)
        self.tabifyDockWidget(self.ap_dock, self.antenna_panel)
        self.tabifyDockWidget(self.antenna_panel, self.wall_obstacle_panel)
        self.tabifyDockWidget(self.wall_obstacle_panel, self.signal_dock)
        self.tabifyDockWidget(self.signal_dock, self.survey_panel)
        # Qt selects the LAST tabified dock; open on Signal Strength instead.
        self.signal_dock.raise_()

        # ---- M5: modeless export dialog (not docked) ----
        self.export_dialog = ExportDialog(parent=self)
        self.export_dialog.setModal(False)
        self.export_dialog.hide()
        # run_export() is connected first (inside ExportDialog.__init__), so
        # this slot runs AFTER it and can mirror the outcome to the status bar.
        self.export_dialog.export_button.clicked.connect(
            self._mirror_export_status
        )

        self._sync_unlock_action()
        self.statusBar().showMessage("ready")

        if project is not None:
            self.set_project(project)

    # ------------------------------------------------------------------ file menu

    def _build_file_menu(self) -> None:
        menu = self.menuBar().addMenu("&File")
        menu.setObjectName("file_menu")
        self.file_menu = menu
        self.new_project_action = menu.addAction("&New Project")
        self.open_bundle_action = menu.addAction("&Open Bundle…")
        self.save_bundle_action = menu.addAction("&Save Bundle")
        self.save_bundle_as_action = menu.addAction("&Save Bundle As…")
        self.import_image_action = menu.addAction("&Import Floor-Plan Image…")
        self.export_action = menu.addAction("&Export…")
        menu.addSeparator()
        self.about_action = menu.addAction("&About RFBench…")
        menu.addSeparator()
        self.quit_action = menu.addAction("E&xit")
        self.new_project_action.setObjectName("new_project_action")
        self.open_bundle_action.setObjectName("open_bundle_action")
        self.save_bundle_action.setObjectName("save_bundle_action")
        self.save_bundle_as_action.setObjectName("save_bundle_as_action")
        self.import_image_action.setObjectName("import_image_action")
        self.export_action.setObjectName("export_action")
        self.about_action.setObjectName("about_action")
        self.quit_action.setObjectName("quit_action")

        self.new_project_action.triggered.connect(self._new_project)
        self.open_bundle_action.triggered.connect(self._open_bundle)
        self.save_bundle_action.triggered.connect(self._save_bundle)
        self.save_bundle_as_action.triggered.connect(self._save_bundle_as)
        self.import_image_action.triggered.connect(self._import_image)
        self.export_action.triggered.connect(self._open_export_dialog)
        self.about_action.triggered.connect(self._show_about)
        self.quit_action.triggered.connect(self.close)

    def _show_about(self) -> None:
        """File ▸ About RFBench…: version, copyright, MIT license."""
        from rfbui.about_dialog import AboutDialog

        AboutDialog(self).exec()

    def _new_project(self) -> None:
        """Empty ProjectDesign via floor.py's real dataclass API (1 floor)."""
        self._bundle_path = None
        self.set_project(self._blank_project())
        self._set_status("new project: 1 floor")

    @staticmethod
    def _blank_project(
        site_name: str = "Untitled Site",
        floor_id: str = "floor_1",
        floor_name: str = "Floor 1",
        image_sha256: str = "",
        width_px: int = 1,
        height_px: int = 1,
    ) -> ProjectDesign:
        floor = FloorDesign(
            floor_id=floor_id,
            name=floor_name,
            calibration=Calibration(
                width_px=width_px,
                height_px=height_px,
                feet_per_pixel=1.0,
                image_sha256=image_sha256,
            ),
            view_state=ViewState(),
            default_ceiling_height_ft=10.0,
        )
        return ProjectDesign(
            schema_version="1.3",
            site_name=site_name,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            floors=[floor],
        )

    def _open_bundle(self) -> None:
        path = _pick_open_bundle(self)
        if not path:
            self._set_status("open bundle cancelled")
            return
        try:
            project = load_bundle(path)
        except BundleError as exc:
            self._set_status(f"open bundle failed: {exc}")
            return
        self._bundle_path = path
        self.set_project(project)
        self._set_status(f"opened bundle: {path}")

    def _save_bundle(self) -> None:
        """Save to the current bundle path if known, else prompt Save As."""
        if self.project is None:
            self._set_status("nothing to save: no project loaded")
            return
        path = self._bundle_path
        if not path:
            path = _pick_save_bundle(self, self._suggested_bundle_name())
            if not path:
                self._set_status("save bundle cancelled")
                return
        self._write_bundle(path)

    def _save_bundle_as(self) -> None:
        """Always prompts for the destination path."""
        if self.project is None:
            self._set_status("nothing to save: no project loaded")
            return
        path = _pick_save_bundle(self, self._suggested_bundle_name())
        if not path:
            self._set_status("save bundle cancelled")
            return
        self._write_bundle(path)

    def _write_bundle(self, path: str) -> None:
        try:
            save_bundle(self.project, path)
        except (BundleError, OSError) as exc:
            self._set_status(f"save bundle failed: {exc}")
            return
        self._bundle_path = path
        self._set_status(f"saved bundle: {path}")

    def _suggested_bundle_name(self) -> str:
        site = (self.project.site_name if self.project else "") or "survey"
        return f"{site}.wsurvey"

    def _import_image(self) -> None:
        """Floor-plan image import: display ONLY, never dirty (spec §7/§9)."""
        path = _pick_image_file(self)
        if not path:
            self._set_status("image import cancelled")
            return
        image = QImage(path)
        if image.isNull():
            self._set_status(f"image import failed: cannot read {path}")
            return
        if self.project is None or self.current_floor is None:
            stem = os.path.splitext(os.path.basename(path))[0] or "floor_1"
            with open(path, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            self._bundle_path = None
            self.set_project(
                self._blank_project(
                    site_name=stem,
                    floor_id=stem,
                    floor_name=stem,
                    image_sha256=digest,
                    width_px=max(image.width(), 1),
                    height_px=max(image.height(), 1),
                )
            )
        self.canvas.set_floor_image(image)
        # Register the imported bytes in the bundle asset store so the floor
        # plan survives save → open (spec §3 copy-on-import). Relative path
        # only — the absolute source path is never stored.
        import_floor_plan(self.project, self.current_floor.floor_id, path)
        self._set_status(f"floor-plan image: {path}")

    def _open_export_dialog(self) -> None:
        """Modeless export dialog; project refreshed on EVERY open."""
        dlg = self.export_dialog
        dlg.set_project(self.project)
        dlg.setModal(False)
        dlg.show()
        dlg.raise_()

    def _mirror_export_status(self) -> None:
        """ExportDialog.run_export() already ran (connection order); mirror
        its outcome to the main status bar."""
        message = self.export_dialog.status_label.text()
        if message:
            self._set_status(message)

    # ------------------------------------------------------------------ tools

    def _build_tool_palette(self) -> None:
        palette = self.addToolBar("Tools")
        palette.setObjectName("tool_palette")
        self._style_toolbar(palette)
        group = QActionGroup(self)
        group.setExclusive(True)
        self.tool_actions: dict[str, QAction] = {}
        for tool in Tool:  # enum definition order = contract order
            value = str(tool.value)
            action = QAction(toolbar_icon(value), TOOL_LABELS.get(value, value), self)
            action.setToolTip(TOOL_TIPS.get(value, TOOL_LABELS.get(value, value)))
            action.setCheckable(True)
            action.setObjectName(f"tool_{value}")
            action.setData(value)
            group.addAction(action)
            action.triggered.connect(
                lambda _checked=False, v=value: self._set_tool(v)
            )
            palette.addAction(action)
            self.tool_actions[value] = action
            if value in _TOOL_GROUP_ENDS:
                palette.addSeparator()
        if Tool.PAN.value in self.tool_actions:
            self.tool_actions[str(Tool.PAN.value)].setChecked(True)

        palette.addSeparator()
        self.fit_action = QAction(toolbar_icon("fit"), "Fit", self)
        self.fit_action.setToolTip("Fit — zoom to show the whole floor plan")
        self.fit_action.setObjectName("fit_action")
        self.fit_action.setCheckable(False)
        self.fit_action.triggered.connect(self.canvas.fit_to_floor)
        palette.addAction(self.fit_action)

        self.unlock_action = QAction("Floor Unlocked", self)
        self.unlock_action.setObjectName("unlock_floor_action")
        self.unlock_action.setCheckable(True)
        self.unlock_action.setChecked(False)
        self.unlock_action.triggered.connect(self._on_unlock_toggled)
        palette.addAction(self.unlock_action)
        self._sync_unlock_action()

    def _style_toolbar(self, bar: QToolBar) -> None:
        bar.setStyleSheet(_TOOLBAR_QSS)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        bar.setIconSize(QSize(20, 20))

    @staticmethod
    def _captioned(caption: str, widget: QWidget, parent: QWidget) -> QWidget:
        """Small caps caption above a toolbar combo (keeps the bar one row)."""
        box = QWidget(parent)
        v = QVBoxLayout(box)
        v.setContentsMargins(4, 0, 4, 0)
        v.setSpacing(1)
        lab = QLabel(caption.upper(), box)
        lab.setProperty("role", "caption")
        v.addWidget(lab)
        v.addWidget(widget)
        return box

    def _set_tool(self, value: str) -> None:
        self.canvas.set_tool(value)

    def _sync_tool_actions(self) -> None:
        """Mirror canvas.tool into the exclusive group's check state."""
        current = str(self.canvas.tool.value) if self.canvas.tool else None
        for value, action in self.tool_actions.items():
            action.setChecked(value == current)

    def _on_unlock_toggled(self, _checked: bool = False) -> None:
        """Toggle floor lock state: lock when unlocked, unlock when locked."""
        if self.canvas.floor_locked:
            self.canvas.unlock_floor()
        else:
            self.canvas.lock_floor()
        self._sync_unlock_action()

    def _sync_unlock_action(self) -> None:
        """Sync the floor lock action's text/checked state with the floor lock."""
        locked = self.canvas.floor_locked
        self.unlock_action.blockSignals(True)
        self.unlock_action.setText("Floor Locked" if locked else "Floor Unlocked")
        self.unlock_action.setIcon(toolbar_icon("lock_closed" if locked else "lock_open"))
        self.unlock_action.setToolTip(
            "Floor plan and scale are locked — click to unlock and re-calibrate"
            if locked else
            "Floor plan and scale can be re-calibrated — click to lock them")
        self.unlock_action.setChecked(locked)
        self.unlock_action.blockSignals(False)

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
        self._sync_unlock_action()

    @property
    def project(self) -> Optional[ProjectDesign]:
        return self._project

    @property
    def bundle_path(self) -> Optional[str]:
        """Path of the bundle this project was opened from / saved to."""
        return self._bundle_path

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
        # Restore the bundle-stored floor-plan PNG (if any) so an imported
        # layout round-trips through open bundle instead of requiring a
        # fresh import (spec §3 copy-on-import restore path).
        self._restore_floor_image(floor)
        self.ap_model.set_floor(floor)
        if hasattr(self, "survey_panel"):
            self.survey_panel.set_floor(floor)
        self._sync_layer_checks()
        self._sync_unlock_action()
        self._set_status(
            f"floor: {floor.name if floor else '(none)'}"
        )

    def _restore_floor_image(self, floor: Optional[FloorDesign]) -> None:
        """Restore the bundle-stored floor-plan PNG onto the canvas for one
        floor (spec §3 restore path of copy-on-import).

        Called from :meth:`_switch_floor` so opening a bundle re-shows the
        imported floor plan instead of leaving the canvas image-less until the
        user reimports it. No-op when the floor has no stored plan.
        """
        if floor is None or self._project is None:
            return
        data = get_floor_plan_bytes(self._project, floor.floor_id)
        if data is None:
            return
        image = QImage.fromData(data)
        if image.isNull():
            return
        self.canvas.set_floor_image(image)

    # ------------------------------------------------------------------ layers

    def _sync_layer_checks(self) -> None:
        """Mirror the floor's stored layer_visibility into the checkboxes.

        Signal (heatmap) is on by default; CCI is off by default. When a layer
        has no stored visibility yet, apply its desired default and store it so
        the state persists across floor switches.
        """
        floor = self.canvas.floor
        # Desired defaults for layers whose checkboxes live on the Signal tab.
        defaults = {"heatmap": True, "cci": False}
        for layer, box in self.layer_checks.items():
            box.blockSignals(True)
            if floor is None:
                checked = defaults.get(layer, True)
            else:
                stored = floor.view_state.layer_visibility.get(layer)
                if stored is None:
                    checked = defaults.get(layer, True)
                    self.canvas.set_layer_visible(layer, checked)
                else:
                    checked = bool(stored)
            box.setChecked(checked)
            box.blockSignals(False)
        self.layer_panel.sync_styles()  # dim hidden layers after a silent sync
        if hasattr(self, "signal_panel"):
            self.signal_panel.sync_styles()
        # Band filters: the canvas already loaded them from view_state.
        for band, box in getattr(self, "band_checks", {}).items():
            box.blockSignals(True)
            box.setChecked(self.canvas.band_visible(band))
            box.blockSignals(False)

    # ------------------------------------------------- v1.5 signal strength tab

    def _build_signal_dock(self) -> QDockWidget:
        """Signal Strength tab (rfbui.signal_panel.SignalPanel).

        Layer cards, band chips and the mask sliders are DISPLAY-ONLY: the
        sliders call ``canvas.set_signal_mask``, which re-renders the last
        computed tensor and never touches the RF dispatcher (goal §8: hiding
        cells triggers no recompute). Only Re-calculate forces a recompute.
        """
        dock = QDockWidget("Signal Strength", self)
        dock.setObjectName("signal_dock")
        panel = SignalPanel(
            band_visible=self.canvas.band_visible,
            mask_min_dbm=self.canvas.mask_min_dbm,
            mask_max_dbm=self.canvas.mask_max_dbm,
            bands=tuple(VALID_BANDS),
            parent=dock,
        )
        self.signal_panel = panel

        for layer, box in panel.layer_checks.items():
            box.toggled.connect(
                lambda checked, name=layer: self.canvas.set_layer_visible(
                    name, bool(checked)))
            self.layer_checks[layer] = box

        self.band_checks: dict[str, QCheckBox] = dict(panel.band_checks)
        for band, box in self.band_checks.items():
            box.toggled.connect(
                lambda checked, b=band: self.canvas.set_band_visible(b, bool(checked)))

        self.signal_min_slider = panel.min_slider
        self.signal_max_slider = panel.max_slider
        self.signal_min_label = panel.min_label
        self.signal_max_label = panel.max_label
        self.signal_min_slider.valueChanged.connect(self._on_signal_mask_changed)
        self.signal_max_slider.valueChanged.connect(self._on_signal_mask_changed)

        self.recalculate_button = panel.recalculate_button
        self.recalculate_button.clicked.connect(self._on_recalculate)

        dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        return dock

    @staticmethod
    def _fmt_dbm(value: float) -> str:
        return SignalPanel.fmt_dbm(value)

    def _on_signal_mask_changed(self) -> None:
        """Slider change -> display-only mask window (no RF recompute)."""
        lo = int(self.signal_min_slider.value())
        hi = int(self.signal_max_slider.value())
        if lo > hi:
            lo, hi = hi, lo
        self.canvas.set_signal_mask(lo, hi)
        self.signal_min_label.setText(self._fmt_dbm(self.canvas.mask_min_dbm))
        self.signal_max_label.setText(self._fmt_dbm(self.canvas.mask_max_dbm))

    def _on_recalculate(self) -> None:
        """Explicit Re-calculate (v1.5): force a tensor recompute NOW.

        Marks the dispatcher tensor-dirty and flushes immediately — unlike the
        coalesced auto path, this always invokes the recompute hook once.
        """
        self.dispatcher.mark_tensor_dirty(region=None)
        self.dispatcher.flush()
        self._set_status("re-calculated")

    def _load_ap_defaults(self) -> dict:
        """config.yaml ``defaults.ap`` -> canvas.ap_defaults (v1.5).

        Missing file/keys degrade to {} (canvas built-in v1.4 defaults apply).
        """
        try:
            from rfbengine.config import load_config

            cfg = load_config(DEFAULT_CONFIG_PATH)
            ap = (cfg.get("defaults") or {}).get("ap") or {}
            return dict(ap) if isinstance(ap, dict) else {}
        except (OSError, ValueError, AttributeError):
            return {}

    def _on_canvas_selection(self, sel) -> None:
        """v1.5: canvas AP selection highlights the matching AP-table row."""
        if sel is None or sel[0] != "ap":
            return
        model = self.ap_table.model()
        if model is None:
            return
        # Column 0 is "id" (apmodel.COLUMNS[0]); match on the raw id text.
        for row in range(model.rowCount()):
            item = model.index(row, 0)
            if str(item.data(Qt.ItemDataRole.DisplayRole) or "") == sel[1]:
                self.ap_table.clearSelection()
                self.ap_table.selectRow(row)
                # PyQt6 QTableView.scrollTo requires a QModelIndex, not int.
                self.ap_table.scrollTo(item)
                break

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
        """Default tensor hook: full signal + CCI compute, render both layers.

        ``region`` is accepted for contract completeness; the M1 propagation
        model is ray-crossing based, so a partial-grid recompute would drop
        cells — full recompute is the only always-correct choice (see
        rfbui/canvas.py module docstring). v1.5 additionally renders the
        co-channel interference view (``compute_cci``) alongside the heatmap.
        """
        floor = self.canvas.floor
        if floor is None:
            return
        # v1.7: an applied RF calibration overrides the catalog losses for
        # the Signal/CCI layers only (metrics/export/optimizer stay raw).
        losses = self.material_losses()
        kw = {"material_losses": losses} if losses is not None else {}
        tensor = compute_signal(floor, **kw)
        self.canvas.render_heatmap(tensor, radio_bands=radio_bands_of(floor))
        # Per-band CCI from the one signal pass, so the band filter can
        # recombine visible bands without another propagation run.
        self.canvas.render_cci({
            band: compute_cci(floor, min_rssi_dbm=self.canvas.min_rssi_dbm,
                              bands=(band,), rssi=tensor, **kw)
            for band in VALID_BANDS
        })
        # Residual colouring follows the new prediction.
        self.survey_panel.refresh_measured()

    def material_losses(self) -> Optional[dict]:
        """Catalog + applied ``rf_calibration`` deltas, or None if uncalibrated."""
        cal = self._project.rf_calibration if self._project is not None else None
        if not cal:
            return None
        if getattr(self, "_catalog_losses", None) is None:
            self._catalog_losses = load_material_losses()
        return calibrated_material_losses(self._catalog_losses, cal)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        """Stop survey workers before teardown (goal R16)."""
        self.survey_panel.stop_workers()
        super().closeEvent(event)

    # ------------------------------------------------------------------ sync

    def _sync_ap_rows(self) -> None:
        """Canvas entity mutations change floor.aps; refresh the AP view."""
        if self.ap_model.floor is not None:
            # Same FloorDesign object: begin/endResetModel refreshes the view.
            self.ap_model.set_floor(self.ap_model.floor)

    def _set_status(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def event(self, event) -> None:  # noqa: N802 (Qt naming)
        """Intercept arrow keys at the window level before any child widget
        (dock, toolbar, table view) can consume them.

        - Entity selected: canvas moves the object (undoable nudge).
        - Nothing selected: canvas pans the layout view.
        Other events fall through to the default handler.
        """
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key in (
                Qt.Key.Key_Left,
                Qt.Key.Key_Right,
                Qt.Key.Key_Up,
                Qt.Key.Key_Down,
            ):
                self.canvas.keyPressEvent(event)
                return True
        return super().event(event)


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
