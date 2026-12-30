# SPDX-License-Identifier: MIT
"""RFBench antenna manager dock (replaces the removed Optimization tab).

Headless-friendly: the catalog data layer (:mod:`rfbui.catalog`) is Qt-free;
only the panel widget itself imports PyQt6. The panel is constructed lazily
by :mod:`rfbui.main` and bound into the left dock sidebar.

Features
--------
* Table of every antenna in ``data/antennas.json``: id, name, type
  (omnidirectional / directional), gain, azimuth beamwidth, sidelobe level.
* Detail pane showing the full record plus an azimuth / elevation radiation
  pattern sketch (drawn with QPainter; omnidirectional = full circle,
  directional = beamwidth wedge).
* "New Antenna…" / "Edit…" / "Delete" / "Save Catalog" buttons for full
  CRUD on the antenna catalog. New entries are usable immediately by the AP
  property editor and placement defaults.
"""

from __future__ import annotations

import math
from typing import Any

from PyQt6.QtCore import Qt, QPointF, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rfbengine.floor import VALID_BANDS
from rfbui.catalog import (
    ANTENNAS_PATH,
    antenna_by_id,
    load_antennas,
    next_id,
    save_antennas,
)

__all__ = ["AntennaManagerPanel"]

_COLUMNS: tuple[str, ...] = (
    "id",
    "band",
    "name",
    "type",
    "gain_dbi",
    "beamwidth_deg",
    "sidelobe_db",
)

#: Band options for the antenna editor: "" = band-agnostic (works on any band).
_ANTENNA_BANDS: tuple[str, ...] = ("",) + VALID_BANDS
_ANTENNA_BAND_LABELS = {"": "Any band (agnostic)"}

#: Default path to the antenna catalog (overridable for tests).
DEFAULT_CATALOG_PATH = ANTENNAS_PATH


# --------------------------------------------------------------------------- pattern sketch


class _PatternWidget(QWidget):
    """Tiny azimuth/elevation radiation pattern sketch.

    Paints two small polar diagrams side by side:

    * Azimuth (left): full circle for omnidirectional antennas
      (``beamwidth_deg`` is None); a beamwidth wedge for directional ones.
    * Elevation (right): a simple main-lobe sketch keyed off gain — higher
      gain -> narrower elevation lobe. Elevation patterns are conceptual in
      v1.4 (excluded from the 2-D math), so this is an illustrative rendering.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 220)
        self._beamwidth: float | None = None  # degrees, None = omnidirectional
        self._gain: float = 0.0

    def set_pattern(self, beamwidth_deg: float | None, gain_dbi: float) -> None:
        self._beamwidth = beamwidth_deg
        self._gain = float(gain_dbi or 0.0)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        cx = rect.width() / 2.0
        cy = rect.height() / 2.0

        # Equal azimuth/elevation circles side by side. Size from available
        # width (6 px margin each side) but also constrained by height so the
        # label above + circle + margin below all fit without clipping.
        avail_w = rect.width() - 12
        avail_h = rect.height() - 40  # label above (~20 px) + margin below (~10 px)
        gap = 0.3  # gap between circle edges, as a fraction of one radius
        r = min(avail_w / (4.0 + gap), avail_h / 2.0)
        sep = 2.0 * r + gap * r  # center-to-center

        ax = cx - sep / 2.0
        ex = cx + sep / 2.0

        # ---- azimuth (left) ----
        self._draw_polar(
            painter, ax, cy, r,
            label="Azimuth",
            beamwidth=self._beamwidth,
            omnidirectional=self._beamwidth is None,
        )

        # ---- elevation (right) ----
        self._draw_polar(
            painter, ex, cy, r,
            label="Elevation",
            beamwidth=self._elevation_beamwidth(),
            omnidirectional=False,
        )

    @staticmethod
    def _elevation_beamwidth(gain_dbi: float = 0.0) -> float:
        """Conceptual elevation beamwidth: higher gain -> narrower lobe."""
        return max(10.0, 90.0 - gain_dbi * 6.0)

    def _draw_polar(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        radius: float,
        label: str,
        beamwidth: float | None,
        omnidirectional: bool,
    ) -> None:
        # reference circle
        painter.setPen(QPen(QColor(120, 120, 120), 1))
        painter.drawEllipse(int(cx - radius), int(cy - radius), int(2 * radius), int(2 * radius))

        # main lobe fill
        if omnidirectional:
            # full disc (faint)
            painter.setBrush(QColor(100, 160, 255, 35))
            painter.setPen(QPen(QColor(40, 100, 200), 2))
            painter.drawEllipse(int(cx - radius * 0.95), int(cy - radius * 0.95),
                                int(radius * 1.9), int(radius * 1.9))
        else:
            bw = math.radians(max(5.0, min(beamwidth or 60.0, 360.0)))
            # wedge centered pointing right (0 deg = +x)
            start_angle = -bw / 2.0
            poly = QPolygonF()
            poly.append(QPointF(cx, cy))
            steps = 24
            for i in range(steps + 1):
                a = start_angle + bw * i / steps
                poly.append(QPointF(cx + radius * 0.95 * math.cos(a),
                                    cy - radius * 0.95 * math.sin(a)))
            painter.setBrush(QColor(100, 160, 255, 60))
            painter.setPen(QPen(QColor(40, 100, 200), 2))
            painter.drawPolygon(poly)

        # gain radius marker (elevation only)
        if not omnidirectional and beamwidth is not None:
            gain_r = radius * 0.5 + (self._gain / 20.0) * radius * 0.4
            painter.setPen(QPen(QColor(200, 60, 60), 1, Qt.PenStyle.DashLine))
            painter.drawEllipse(int(cx - gain_r), int(cy - gain_r), int(2 * gain_r), int(2 * gain_r))

        painter.setPen(QPen(QColor(60, 60, 60), 1))
        painter.drawText(int(cx - 28), int(cy - radius - 4), label)


# --------------------------------------------------------------------------- add/edit dialog


class _AntennaDialog(QDialog):
    """Modal create/edit dialog for one antenna record."""

    def __init__(self, parent=None, antenna: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New Antenna" if antenna is None else f"Edit {antenna.get('id', '?')}")
        self.setModal(True)
        self._antenna = dict(antenna) if antenna else {}

        form = QFormLayout(self)

        self.id_edit = QLineEdit(str(self._antenna.get("id", "")))
        self.id_edit.setObjectName("ant_id")
        form.addRow("Antenna ID:", self.id_edit)

        self.band_combo = QComboBox()
        self.band_combo.setObjectName("ant_band")
        for b in _ANTENNA_BANDS:
            self.band_combo.addItem(_ANTENNA_BAND_LABELS.get(b, b), b)
        self.band_combo.setCurrentText(str(self._antenna.get("band", "") or ""))
        form.addRow("Band:", self.band_combo)

        self.name_edit = QLineEdit(str(self._antenna.get("name", "")))
        self.name_edit.setObjectName("ant_name")
        form.addRow("Name:", self.name_edit)

        self.type_combo = QComboBox()
        self.type_combo.addItem("Omnidirectional", None)
        self.type_combo.addItem("Directional", "directional")
        is_dir = self._antenna.get("beamwidth_deg") is not None
        self.type_combo.setCurrentIndex(1 if is_dir else 0)
        form.addRow("Type:", self.type_combo)

        self.gain_spin = QDoubleSpinBox()
        self.gain_spin.setRange(-50.0, 100.0)
        self.gain_spin.setDecimals(1)
        self.gain_spin.setValue(float(self._antenna.get("gain_dbi", 0.0) or 0.0))
        self.gain_spin.setSuffix(" dBi")
        form.addRow("Gain:", self.gain_spin)

        self.beam_spin = QDoubleSpinBox()
        self.beam_spin.setRange(1.0, 360.0)
        self.beam_spin.setDecimals(1)
        self.beam_spin.setValue(float(self._antenna.get("beamwidth_deg", 60.0) or 60.0))
        self.beam_spin.setSuffix(" deg")
        self.beam_spin.setEnabled(is_dir)
        form.addRow("Azimuth beamwidth:", self.beam_spin)

        self.side_spin = QDoubleSpinBox()
        self.side_spin.setRange(-60.0, 0.0)
        self.side_spin.setDecimals(1)
        self.side_spin.setValue(float(self._antenna.get("sidelobe_db", -12.0) or -12.0))
        self.side_spin.setSuffix(" dB")
        form.addRow("First sidelobe:", self.side_spin)

        self.notes_edit = QLineEdit(str(self._antenna.get("notes", "")))
        self.notes_edit.setObjectName("ant_notes")
        form.addRow("Notes:", self.notes_edit)

        self.type_combo.currentIndexChanged.connect(self._on_type_changed)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _on_type_changed(self, index: int) -> None:
        self.beam_spin.setEnabled(index == 1)

    def result(self) -> dict[str, Any] | None:
        """Return the antenna dict, or None if cancelled."""
        if self.exec() != QDialog.DialogCode.Accepted:
            return None
        aid = self.id_edit.text().strip()
        if not aid:
            QMessageBox.warning(self, "Invalid", "Antenna ID is required.")
            return None
        beam = None if self.type_combo.currentIndex() == 0 else self.beam_spin.value()
        return {
            "id": aid,
            "band": self.band_combo.currentData() or "",
            "name": self.name_edit.text().strip() or aid,
            "gain_dbi": self.gain_spin.value(),
            "beamwidth_deg": beam,
            "sidelobe_db": self.side_spin.value() if beam is not None else None,
            "notes": self.notes_edit.text().strip(),
        }


# --------------------------------------------------------------------------- panel


class AntennaManagerPanel(QDockWidget):
    """Antenna catalog manager used as a dock tab.

    Emits ``catalog_changed`` whenever the in-memory catalog is mutated so the
    host window can refresh dependent editors (AP antenna combo, etc.).
    """

    catalog_changed = pyqtSignal()

    def __init__(self, parent=None, catalog_path: Path = DEFAULT_CATALOG_PATH) -> None:
        super().__init__("Antennas", parent)
        self._catalog_path = catalog_path
        self._antennas: list[dict[str, Any]] = load_antennas(catalog_path)

        # QDockWidget already owns an internal layout; controls live in a
        # content widget, docked via setWidget (same pattern as
        # AlgorithmOptimizationPanel).
        content = QWidget()
        content.setObjectName("antenna_content")

        layout = QVBoxLayout(content)

        # ---- toolbar ----
        toolbar = QHBoxLayout()
        self.add_button = QPushButton("New Antenna", self)
        self.add_button.setObjectName("ant_add_button")
        self.edit_button = QPushButton("Edit…", self)
        self.edit_button.setObjectName("ant_edit_button")
        self.edit_button.setEnabled(False)
        self.delete_button = QPushButton("Delete", self)
        self.delete_button.setObjectName("ant_delete_button")
        self.delete_button.setEnabled(False)
        self.save_button = QPushButton("Save Catalog", self)
        self.save_button.setObjectName("ant_save_button")
        toolbar.addWidget(self.add_button)
        toolbar.addWidget(self.edit_button)
        toolbar.addWidget(self.delete_button)
        toolbar.addStretch(1)
        toolbar.addWidget(self.save_button)
        layout.addLayout(toolbar)

        # ---- table ----
        self.table = QTableWidget(0, len(_COLUMNS), self)
        self.table.setObjectName("ant_table")
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.table, stretch=1)

        # ---- detail / pattern ----
        detail = QGridLayout()
        self.detail_labels: dict[str, QLabel] = {}

        def _row(label_text: str, key: str, r: int) -> None:
            detail.addWidget(QLabel(label_text), r, 0)
            lab = QLabel("")
            lab.setObjectName(f"ant_detail_{key}")
            lab.setWordWrap(True)
            detail.addWidget(lab, r, 1)
            self.detail_labels[key] = lab

        _row("ID:", "id", 0)
        _row("Band:", "band", 1)
        _row("Name:", "name", 2)
        _row("Type:", "type", 3)
        _row("Gain (dBi):", "gain_dbi", 4)
        _row("Azimuth beamwidth:", "beamwidth_deg", 5)
        _row("First sidelobe:", "sidelobe_db", 6)

        self.pattern = _PatternWidget(self)
        self.pattern.setObjectName("ant_pattern")
        detail.addWidget(QLabel("Radiation pattern:"), 7, 0)
        detail.addWidget(self.pattern, 7, 1)
        detail.setColumnStretch(1, 1)
        # detail gets more vertical share than the table (stretch=1) so the
        # pattern circles + label above have room to render fully.
        layout.addLayout(detail, stretch=2)

        self._refresh_table()
        self._clear_detail()

        # ---- wiring ----
        self.add_button.clicked.connect(self._add)
        self.edit_button.clicked.connect(self._edit)
        self.delete_button.clicked.connect(self._delete)
        self.save_button.clicked.connect(self._save)
        self.table.itemDoubleClicked.connect(lambda _item: self._edit())

        self.setWidget(content)

    # ---------------------------------------------------------------- table

    def _refresh_table(self) -> None:
        self.table.setRowCount(len(self._antennas))
        for row, ant in enumerate(self._antennas):
            values = [
                str(ant.get("id", "")),
                str(ant.get("band", "") or "Any"),
                str(ant.get("name", "")),
                "Omnidirectional" if ant.get("beamwidth_deg") is None else "Directional",
                f"{float(ant.get('gain_dbi') or 0.0):.1f}",
                "— (omni)" if ant.get("beamwidth_deg") is None else f"{float(ant.get('beamwidth_deg')):.1f}°",
                "—" if ant.get("sidelobe_db") is None else f"{float(ant.get('sidelobe_db')):.1f} dB",
            ]
            for col, text in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def _selected_index(self) -> int | None:
        rows = {idx.row() for idx in self.table.selectionModel().selectedRows()}
        return rows.pop() if rows else None

    def _selected_antenna(self) -> dict[str, Any] | None:
        idx = self._selected_index()
        if idx is None:
            return None
        return self._antennas[idx]

    def _on_selection_changed(self) -> None:
        ant = self._selected_antenna()
        has = ant is not None
        self.edit_button.setEnabled(has)
        self.delete_button.setEnabled(has)
        self._show_detail(ant)

    def _show_detail(self, ant: dict[str, Any] | None) -> None:
        if ant is None:
            self._clear_detail()
            return
        beam = ant.get("beamwidth_deg")
        self.detail_labels["id"].setText(str(ant.get("id", "")))
        band = ant.get("band", "") or ""
        self.detail_labels["band"].setText(_ANTENNA_BAND_LABELS.get(band, band) if band else "Any (agnostic)")
        self.detail_labels["name"].setText(str(ant.get("name", "")))
        self.detail_labels["type"].setText(
            "Omnidirectional" if beam is None else "Directional"
        )
        self.detail_labels["gain_dbi"].setText(f"{float(ant.get('gain_dbi') or 0.0):.1f} dBi")
        self.detail_labels["beamwidth_deg"].setText(
            "360° uniform (omnidirectional)" if beam is None else f"{float(beam):.1f}°"
        )
        self.detail_labels["sidelobe_db"].setText(
            "—" if ant.get("sidelobe_db") is None else f"{float(ant.get('sidelobe_db')):.1f} dB"
        )
        self.pattern.set_pattern(beam, float(ant.get("gain_dbi") or 0.0))

    def _clear_detail(self) -> None:
        for lab in self.detail_labels.values():
            lab.setText("")
        self.pattern.set_pattern(None, 0.0)

    # ---------------------------------------------------------------- CRUD

    def _add(self) -> None:
        dlg = _AntennaDialog(self)
        new_ant = dlg.result()
        if new_ant is None:
            return
        if antenna_by_id(self._antennas, new_ant["id"]):
            QMessageBox.warning(self, "Duplicate", f"Antenna id {new_ant['id']!r} already exists.")
            return
        self._antennas.append(new_ant)
        self._refresh_table()
        self.catalog_changed.emit()

    def _edit(self) -> None:
        ant = self._selected_antenna()
        if ant is None:
            return
        dlg = _AntennaDialog(self, ant)
        updated = dlg.result()
        if updated is None:
            return
        # id may have changed; check for duplicates against other entries.
        for other in self._antennas:
            if other is not ant and other.get("id") == updated["id"]:
                QMessageBox.warning(self, "Duplicate", f"Antenna id {updated['id']!r} already exists.")
                return
        idx = self._antennas.index(ant)
        self._antennas[idx] = updated
        self._refresh_table()
        self.catalog_changed.emit()

    def _delete(self) -> None:
        ant = self._selected_antenna()
        if ant is None:
            return
        aid = str(ant.get("id", ""))
        reply = QMessageBox.question(
            self, "Delete antenna",
            f"Delete antenna {aid!r}? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._antennas.remove(ant)
        self._refresh_table()
        self._clear_detail()
        self.catalog_changed.emit()

    def _save(self) -> None:
        try:
            save_antennas(self._antennas, self._catalog_path)
        except OSError as exc:
            QMessageBox.critical(self, "Save failed", f"Could not write catalog:\n{exc}")
            return
        QMessageBox.information(self, "Saved", f"Antenna catalog written to {self._catalog_path}")
