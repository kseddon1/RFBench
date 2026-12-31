# SPDX-License-Identifier: MIT
"""RFBench wall / obstacle manager dock (replaces the removed Optimization tab).

Two sub-tabs:

* **Wall Materials** — full CRUD on the material catalog
  (``data/materials.json``): id, name, per-band loss (2.4 / 5 / 6 GHz).
  New materials are immediately usable by the wall property editor and are
  validated by :func:`rfbengine.floor.validate_floor`.
* **Obstacle Types** — the valid obstacle type list
  (``rfbengine.floor.VALID_OBSTACLE_TYPES``). New types can be registered at
  runtime and are accepted by floor validation right away.

Headless-friendly: the catalog data layer (:mod:`rfbui.catalog`) is Qt-free;
only the panel widget imports PyQt6.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from rfbengine.floor import VALID_OBSTACLE_TYPES, add_obstacle_type
from rfbui.ui_style import (
    PANEL_QSS,
    button,
    card,
    empty_state,
    hint,
    label,
    repolish,
    style_table,
)
from rfbui.catalog import (
    MATERIALS_PATH,
    load_materials,
    material_by_id,
    next_id,
    save_materials,
)

__all__ = ["WallObstacleManagerPanel"]

#: Columns for the wall-materials table. Per-band losses sit right after the
#: name so they stay visible at sidebar width; the id is last (rarely needed).
_MATERIAL_COLUMNS: tuple[str, ...] = (
    "name",
    "loss_2_4",
    "loss_5",
    "loss_6",
    "id",
)
_MATERIAL_HEADERS: tuple[str, ...] = ("Material", "2.4 GHz dB", "5 GHz dB", "6 GHz dB", "ID")

#: Default path to the material catalog (overridable for tests).
DEFAULT_CATALOG_PATH = MATERIALS_PATH


# --------------------------------------------------------------------------- add/edit dialog (wall material)


class _MaterialDialog(QDialog):
    """Modal create/edit dialog for one wall-material record."""

    def __init__(self, parent=None, material: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Wall Material" if material is None else f"Edit {material.get('id', '?')}")
        self.setModal(True)
        self._material = dict(material) if material else {}

        form = QFormLayout(self)

        self.id_edit = QLineEdit(str(self._material.get("id", "")))
        self.id_edit.setObjectName("mat_id")
        form.addRow("Material ID:", self.id_edit)

        self.name_edit = QLineEdit(str(self._material.get("name", "")))
        self.name_edit.setObjectName("mat_name")
        form.addRow("Name:", self.name_edit)

        loss = self._material.get("loss_db", {}) or {}
        self.loss_2_4 = QDoubleSpinBox()
        self.loss_2_4.setRange(0.0, 200.0)
        self.loss_2_4.setDecimals(1)
        self.loss_2_4.setValue(float(loss.get("2.4", 0.0)))
        self.loss_2_4.setSuffix(" dB")
        form.addRow("Loss @ 2.4 GHz:", self.loss_2_4)

        self.loss_5 = QDoubleSpinBox()
        self.loss_5.setRange(0.0, 200.0)
        self.loss_5.setDecimals(1)
        self.loss_5.setValue(float(loss.get("5", 0.0)))
        self.loss_5.setSuffix(" dB")
        form.addRow("Loss @ 5 GHz:", self.loss_5)

        self.loss_6 = QDoubleSpinBox()
        self.loss_6.setRange(0.0, 200.0)
        self.loss_6.setDecimals(1)
        self.loss_6.setValue(float(loss.get("6", 0.0)))
        self.loss_6.setSuffix(" dB")
        form.addRow("Loss @ 6 GHz:", self.loss_6)

        self.notes_edit = QLineEdit(str(self._material.get("notes", "")))
        self.notes_edit.setObjectName("mat_notes")
        form.addRow("Notes:", self.notes_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def result(self) -> dict[str, Any] | None:
        """Return the material dict, or None if cancelled."""
        if self.exec() != QDialog.DialogCode.Accepted:
            return None
        mid = self.id_edit.text().strip()
        if not mid:
            QMessageBox.warning(self, "Invalid", "Material ID is required.")
            return None
        return {
            "id": mid,
            "name": self.name_edit.text().strip() or mid,
            "loss_db": {
                "2.4": self.loss_2_4.value(),
                "5": self.loss_5.value(),
                "6": self.loss_6.value(),
            },
            "notes": self.notes_edit.text().strip(),
        }


# --------------------------------------------------------------------------- obstacle-type dialog


class _ObstacleTypeDialog(QDialog):
    """Modal dialog to register a new obstacle type."""

    def __init__(self, parent=None, existing: set[str] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Obstacle Type")
        self.setModal(True)
        self._existing = existing or set()

        form = QFormLayout(self)

        self.type_edit = QLineEdit()
        self.type_edit.setObjectName("obstacle_type")
        form.addRow("Obstacle type id:", self.type_edit)

        self.desc_edit = QLineEdit()
        self.desc_edit.setObjectName("obstacle_desc")
        form.addRow("Description (notes):", self.desc_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def result(self) -> tuple[str, str] | None:
        """Return (type_id, description) or None if cancelled."""
        if self.exec() != QDialog.DialogCode.Accepted:
            return None
        tid = self.type_edit.text().strip()
        if not tid:
            QMessageBox.warning(self, "Invalid", "Obstacle type id is required.")
            return None
        if tid in self._existing:
            QMessageBox.warning(self, "Duplicate", f"Obstacle type {tid!r} already exists.")
            return None
        return tid, self.desc_edit.text().strip()


# --------------------------------------------------------------------------- panel


class WallObstacleManagerPanel(QDockWidget):
    """Wall / obstacle catalog manager used as a dock tab.

    Emits ``catalog_changed`` whenever the in-memory catalog is mutated so the
    host window can refresh dependent editors (wall material combo, etc.).
    """

    catalog_changed = pyqtSignal()

    def __init__(self, parent=None, catalog_path: Any = DEFAULT_CATALOG_PATH) -> None:
        # "&&": a single "&" is a Qt mnemonic marker and rendered the tab as
        # "Walls _Obstacles".
        super().__init__("Walls && Obstacles", parent)
        self._catalog_path = catalog_path
        self._materials: list[dict[str, Any]] = load_materials(catalog_path)

        #: Unsaved in-memory catalog edits (cleared by Save Catalog).
        self._dirty = False
        #: Descriptions typed for runtime-added obstacle types (built-ins have none).
        self._obstacle_desc: dict[str, str] = {}

        # QDockWidget already owns an internal layout; controls live in a
        # content widget, docked via setWidget.
        content = QWidget()
        content.setObjectName("wall_obstacle_content")
        content.setStyleSheet(PANEL_QSS)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        # ---- sub-tabs: Wall Materials | Obstacle Types ----
        self.tabs = QTabWidget(content)
        self.tabs.setDocumentMode(True)
        layout.addWidget(self.tabs, stretch=1)

        self._build_materials_tab()
        self._build_obstacle_tab()

        # ---- toolbar ----
        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.add_button = button("+ New material", "secondary", content)
        self.add_button.setObjectName("wo_add_button")
        self.edit_button = button("Edit…", "secondary", content)
        self.edit_button.setObjectName("wo_edit_button")
        self.edit_button.setEnabled(False)
        self.delete_button = button("Delete", "danger", content)
        self.delete_button.setObjectName("wo_delete_button")
        self.delete_button.setEnabled(False)
        self.save_button = button("Save catalog", "secondary", content)
        self.save_button.setObjectName("wo_save_button")
        toolbar.addWidget(self.add_button)
        toolbar.addWidget(self.edit_button)
        toolbar.addWidget(self.delete_button)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)
        save_row = QHBoxLayout()
        save_row.setSpacing(6)
        self.unsaved_label = label("Unsaved — applies now, lost on restart "
                                   "unless saved.", "warning", content)
        self.unsaved_label.setObjectName("wo_unsaved_label")
        self.unsaved_label.setVisible(False)
        save_row.addWidget(self.unsaved_label, 1)
        save_row.addStretch(0)
        save_row.addWidget(self.save_button, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(save_row)

        self._refresh_table()
        self._update_button_states()

        # ---- wiring ----
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.add_button.clicked.connect(self._add)
        self.edit_button.clicked.connect(self._edit)
        self.delete_button.clicked.connect(self._delete)
        self.save_button.clicked.connect(self._save)
        self.mat_table.doubleClicked.connect(lambda _i: self._edit_material())

        self.setWidget(content)

    # ---------------------------------------------------------------- sub-tabs

    def _build_materials_tab(self) -> None:
        widget = QWidget()
        v = QVBoxLayout(widget)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(6)
        page = card(widget)
        pv = QVBoxLayout(page)
        pv.setContentsMargins(12, 10, 12, 10)
        pv.setSpacing(6)
        pv.addWidget(hint(
            "Signal lost (dB) each time a ray passes through a wall of this "
            "material, per band. Double-click a row to edit; hover for its "
            "source notes.", page))

        self.mat_table = QTableWidget(0, len(_MATERIAL_COLUMNS), page)
        self.mat_table.setObjectName("wo_material_table")
        self.mat_table.setHorizontalHeaderLabels(list(_MATERIAL_HEADERS))
        hdr = self.mat_table.horizontalHeader()
        hdr.setStretchLastSection(False)
        # Name takes the slack; dB columns size to their (short) contents so
        # they never scroll off-screen; ID is user-resizable.
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        self.mat_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.mat_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.mat_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.mat_table.itemSelectionChanged.connect(self._on_material_selection_changed)
        style_table(self.mat_table)
        # The id is in every row's tooltip; hiding its column gives the
        # material name the room (the column stays in the model).
        self.mat_table.setColumnHidden(4, True)
        # Loss headers wrap ("2.4 GHz" / "dB") so the numeric columns can be
        # sized to their values and the material name keeps the width.
        hdr.setStyleSheet("QHeaderView::section { padding: 3px 3px; }")
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter
                                | Qt.AlignmentFlag.AlignVCenter
                                | Qt.TextFlag.TextWordWrap)
        for col in (1, 2, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            # Wide enough for "2.4 GHz" on one line (+ padding) at any font.
            self.mat_table.setColumnWidth(col, hdr.fontMetrics().horizontalAdvance("2.4 GHz") + 12)
        hdr.setMinimumHeight(2 * hdr.fontMetrics().height() + 10)
        self.mat_empty = empty_state("No wall materials. Add one to give walls a "
                                     "penetration loss.", page)
        pv.addWidget(self.mat_empty)
        pv.addWidget(self.mat_table, stretch=1)
        v.addWidget(page, stretch=1)

        self.tabs.addTab(widget, "Wall materials")

    def _build_obstacle_tab(self) -> None:
        widget = QWidget()
        v = QVBoxLayout(widget)
        v.setContentsMargins(0, 8, 0, 0)
        v.setSpacing(6)
        page = card(widget)
        pv = QVBoxLayout(page)
        pv.setContentsMargins(12, 10, 12, 10)
        pv.setSpacing(6)
        pv.addWidget(hint(
            "Types you can pick when placing an obstacle on the canvas. New "
            "types pass floor validation immediately. Built-in types can't be "
            "edited or removed.", page))

        self.ob_table = QTableWidget(0, 2, page)
        self.ob_table.setObjectName("wo_obstacle_table")
        self.ob_table.setHorizontalHeaderLabels(["Type", "Description"])
        self.ob_table.horizontalHeader().setStretchLastSection(True)
        self.ob_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.ob_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.ob_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ob_table.itemSelectionChanged.connect(self._on_obstacle_selection_changed)
        style_table(self.ob_table)
        pv.addWidget(self.ob_table, stretch=1)
        v.addWidget(page, stretch=1)

        self.tabs.addTab(widget, "Obstacle types")

    # ---------------------------------------------------------------- refresh

    def _refresh_table(self) -> None:
        idx = self.tabs.currentIndex()
        if idx == 0:
            self._refresh_materials()
        else:
            self._refresh_obstacles()
        self._update_button_states()

    def _refresh_materials(self) -> None:
        self.mat_table.setRowCount(len(self._materials))
        for row, mat in enumerate(self._materials):
            loss = mat.get("loss_db", {}) or {}
            values = [
                str(mat.get("name", "")),
                f"{float(loss.get('2.4', 0.0)):g}",
                f"{float(loss.get('5', 0.0)):g}",
                f"{float(loss.get('6', 0.0)):g}",
                str(mat.get("id", "")),
            ]
            tip = (f"{mat.get('name', '')}\nid: {mat.get('id', '')}\n"
                   f"{mat.get('notes', '') or ''}").strip()
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if 1 <= col <= 3:
                    item.setTextAlignment(int(Qt.AlignmentFlag.AlignRight
                                              | Qt.AlignmentFlag.AlignVCenter))
                if tip:
                    item.setToolTip(tip)  # hover a row for the source/basis
                self.mat_table.setItem(row, col, item)
        # ID last at a modest width (drag to widen; full id in the tooltip).
        self.mat_table.setColumnWidth(4, 90)
        has = bool(self._materials)
        self.mat_table.setVisible(has)
        self.mat_empty.setVisible(not has)

    def _refresh_obstacles(self) -> None:
        self.ob_table.setRowCount(len(VALID_OBSTACLE_TYPES))
        for row, tid in enumerate(VALID_OBSTACLE_TYPES):
            self.ob_table.setItem(row, 0, QTableWidgetItem(str(tid)))
            desc = self._obstacle_desc.get(str(tid))
            item = QTableWidgetItem(desc if desc is not None else "Built-in")
            if desc is None:
                item.setForeground(QColor(148, 163, 184))
            self.ob_table.setItem(row, 1, item)
        self.ob_table.resizeColumnToContents(0)

    def _on_tab_changed(self, _index: int) -> None:
        self._refresh_table()

    def _selected_material(self) -> dict[str, Any] | None:
        rows = {idx.row() for idx in self.mat_table.selectionModel().selectedRows()}
        if not rows:
            return None
        return self._materials[rows.pop()]

    def _selected_obstacle(self) -> str | None:
        rows = {idx.row() for idx in self.ob_table.selectionModel().selectedRows()}
        if not rows:
            return None
        return str(VALID_OBSTACLE_TYPES[rows.pop()])

    def _update_button_states(self) -> None:
        idx = self.tabs.currentIndex()
        materials = idx == 0
        # Obstacle types can only be added (no edit/delete, nothing to save),
        # so those buttons are hidden there rather than shown permanently grey.
        for w in (self.edit_button, self.delete_button, self.save_button):
            w.setVisible(materials)
        self.add_button.setText("+ New material" if materials else "+ New type")
        self.add_button.setEnabled(True)
        if materials:
            has = self._selected_material() is not None
            self.delete_button.setEnabled(has)
            self.edit_button.setEnabled(has)
        else:
            self.delete_button.setEnabled(False)  # built-in types cannot be deleted
            self.edit_button.setEnabled(False)
        self.unsaved_label.setVisible(materials and self._dirty)
        self.save_button.setProperty("variant", "primary" if self._dirty else "secondary")
        repolish(self.save_button)

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        self._update_button_states()

    def _on_material_selection_changed(self) -> None:
        self._update_button_states()

    def _on_obstacle_selection_changed(self) -> None:
        self._update_button_states()

    # ---------------------------------------------------------------- CRUD

    def _add(self) -> None:
        idx = self.tabs.currentIndex()
        if idx == 0:
            self._add_material()
        else:
            self._add_obstacle_type()

    def _add_material(self) -> None:
        dlg = _MaterialDialog(self)
        new_mat = dlg.result()
        if new_mat is None:
            return
        if material_by_id(self._materials, new_mat["id"]):
            QMessageBox.warning(self, "Duplicate", f"Material id {new_mat['id']!r} already exists.")
            return
        self._materials.append(new_mat)
        self._refresh_materials()
        self._set_dirty(True)
        self.catalog_changed.emit()

    def _edit(self) -> None:
        idx = self.tabs.currentIndex()
        if idx == 0:
            self._edit_material()
        # obstacle types are not editable (fixed labels)

    def _edit_material(self) -> None:
        mat = self._selected_material()
        if mat is None:
            return
        dlg = _MaterialDialog(self, mat)
        updated = dlg.result()
        if updated is None:
            return
        for other in self._materials:
            if other is not mat and other.get("id") == updated["id"]:
                QMessageBox.warning(self, "Duplicate", f"Material id {updated['id']!r} already exists.")
                return
        i = self._materials.index(mat)
        self._materials[i] = updated
        self._refresh_materials()
        self._set_dirty(True)
        self.catalog_changed.emit()

    def _delete(self) -> None:
        idx = self.tabs.currentIndex()
        if idx == 0:
            self._delete_material()

    def _delete_material(self) -> None:
        mat = self._selected_material()
        if mat is None:
            return
        mid = str(mat.get("id", ""))
        reply = QMessageBox.question(
            self, "Delete material",
            f"Delete wall material {mid!r}? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._materials.remove(mat)
        self._refresh_materials()
        self._set_dirty(True)
        self.catalog_changed.emit()

    def _add_obstacle_type(self) -> None:
        existing = set(str(t) for t in VALID_OBSTACLE_TYPES)
        dlg = _ObstacleTypeDialog(self, existing)
        res = dlg.result()
        if res is None:
            return
        tid, desc = res
        add_obstacle_type(tid)
        self._obstacle_desc[str(tid)] = desc or ""
        self._refresh_obstacles()
        self.catalog_changed.emit()

    def _save(self) -> None:
        idx = self.tabs.currentIndex()
        if idx == 0:
            try:
                save_materials(self._materials, self._catalog_path)
            except OSError as exc:
                QMessageBox.critical(self, "Save failed", f"Could not write catalog:\n{exc}")
                return
            self._set_dirty(False)
            QMessageBox.information(self, "Saved", f"Wall-material catalog written to {self._catalog_path}")
        else:
            QMessageBox.information(
                self, "Obstacle types",
                "Obstacle types are registered live in memory and pass validation "
                "immediately; there is no separate file to save.",
            )
