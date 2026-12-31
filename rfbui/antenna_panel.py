# SPDX-License-Identifier: MIT
"""RFBench antenna manager dock.

Headless-friendly: the catalog data layer (:mod:`rfbui.catalog`) is Qt-free;
only the panel widget itself imports PyQt6. The panel is constructed by
:mod:`rfbui.main` and bound into the left dock sidebar.

Features
--------
* Searchable table of every antenna in ``data/antennas.json`` (name, band,
  type, gain; id and notes in the row tooltip).
* Detail card: name, id, band / type / gain pills, spec rows, and azimuth /
  elevation radiation-pattern sketches (QPainter; omnidirectional = full
  circle, directional = beamwidth wedge plus a sidelobe disc at its relative
  level). Elevation is illustrative only — the RF model is 2-D.
* "+ New antenna" / "Edit…" / "Delete" / "Save catalog" for full CRUD on the
  catalog, with an unsaved-changes warning. New entries are usable
  immediately by the AP property editor and placement defaults.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QScrollArea,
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
from rfbui.ui_style import (
    PANEL_QSS,
    button,
    card,
    empty_state,
    hint,
    label,
    repolish,
    section_header,
    style_table,
    title,
)
from rfbui.ui_style import divider as divider_line

__all__ = ["AntennaManagerPanel"]

#: Table columns (display order). The id lives in the row tooltip.
_COLUMNS: tuple[str, ...] = ("Name", "Band", "Beam", "Gain")

#: Band options for the antenna editor: "" = band-agnostic (works on any band).
_ANTENNA_BANDS: tuple[str, ...] = ("",) + VALID_BANDS
_ANTENNA_BAND_LABELS = {"": "Any band (agnostic)"}

#: Default path to the antenna catalog (overridable for tests).
DEFAULT_CATALOG_PATH = ANTENNAS_PATH

_TEAL = QColor(15, 118, 110)
_TEAL_FILL = QColor(45, 212, 191, 70)
_GRID = QColor(226, 232, 240)
_TEXT = QColor(71, 85, 105)


def _band_text(band: str) -> str:
    return f"{band} GHz" if band else "Any band"


def _type_text(ant: dict[str, Any]) -> str:
    beam = ant.get("beamwidth_deg")
    return "Omni" if beam is None else f"Directional {float(beam):g}°"


def _beam_text(ant: dict[str, Any]) -> str:
    beam = ant.get("beamwidth_deg")
    return "Omni" if beam is None else f"{float(beam):g}°"


# --------------------------------------------------------------------------- pattern sketch


class _PatternWidget(QWidget):
    """Azimuth / elevation radiation-pattern sketches, side by side.

    * Azimuth: full disc for omnidirectional antennas (``beamwidth_deg`` is
      None); otherwise a main-lobe wedge of the beamwidth plus a faint disc
      at the sidelobe level (``10 ** (sidelobe_db / 20)`` of full radius), the
      same two-level model the propagation engine uses.
    * Elevation: a main-lobe wedge that narrows with gain. Elevation patterns
      are NOT in the 2-D RF math, so this panel is illustrative.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(240)
        self.setFixedHeight(150)
        self._beamwidth: float | None = None  # degrees, None = omnidirectional
        self._gain: float = 0.0
        self._sidelobe: float | None = None
        self._empty = True

    def set_pattern(self, beamwidth_deg: float | None, gain_dbi: float,
                    sidelobe_db: float | None = None) -> None:
        self._beamwidth = beamwidth_deg
        self._gain = float(gain_dbi or 0.0)
        self._sidelobe = None if sidelobe_db is None else float(sidelobe_db)
        self._empty = False
        self.update()

    def clear(self) -> None:
        self._empty = True
        self.update()

    @staticmethod
    def _elevation_beamwidth(gain_dbi: float = 0.0) -> float:
        """Conceptual elevation beamwidth: higher gain -> narrower lobe."""
        return max(10.0, 90.0 - gain_dbi * 6.0)

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect()
        label_h = 18
        avail_w = rect.width() - 12
        avail_h = rect.height() - label_h - 8
        gap = 0.35
        r = max(10.0, min(avail_w / (4.0 + gap), avail_h / 2.0))
        cy = label_h + 4 + r
        sep = 2.0 * r + gap * r
        cx = rect.width() / 2.0
        if self._empty:
            painter.end()
            return
        self._draw_polar(painter, cx - sep / 2.0, cy, r, "Azimuth (top view)",
                         self._beamwidth, self._sidelobe)
        self._draw_polar(painter, cx + sep / 2.0, cy, r, "Elevation (illustrative)",
                         self._elevation_beamwidth(self._gain), None)
        painter.end()

    def _draw_polar(self, painter: QPainter, cx: float, cy: float, radius: float,
                    caption: str, beamwidth: float | None,
                    sidelobe_db: float | None) -> None:
        # Polar grid: 3 rings + crosshair.
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_GRID, 1))
        for f in (1.0, 0.66, 0.33):
            painter.drawEllipse(QPointF(cx, cy), radius * f, radius * f)
        painter.drawLine(QPointF(cx - radius, cy), QPointF(cx + radius, cy))
        painter.drawLine(QPointF(cx, cy - radius), QPointF(cx, cy + radius))

        lobe = QPen(_TEAL, 2)
        lobe.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        if beamwidth is None:
            painter.setBrush(_TEAL_FILL)
            painter.setPen(lobe)
            painter.drawEllipse(QPointF(cx, cy), radius * 0.92, radius * 0.92)
        else:
            if sidelobe_db is not None:
                side_r = radius * 0.92 * max(0.06, min(1.0, 10 ** (sidelobe_db / 20.0)))
                painter.setBrush(QColor(45, 212, 191, 40))
                painter.setPen(QPen(QColor(94, 234, 212), 1, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(cx, cy), side_r, side_r)
            bw = math.radians(max(5.0, min(float(beamwidth), 360.0)))
            poly = QPolygonF([QPointF(cx, cy)])
            steps = 32
            for i in range(steps + 1):
                a = -bw / 2.0 + bw * i / steps
                poly.append(QPointF(cx + radius * 0.92 * math.cos(a),
                                    cy - radius * 0.92 * math.sin(a)))
            painter.setBrush(_TEAL_FILL)
            painter.setPen(lobe)
            painter.drawPolygon(poly)
        # AP at the centre.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(29, 78, 216))
        painter.drawEllipse(QPointF(cx, cy), 2.5, 2.5)

        font = QFont(painter.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1.0))
        painter.setFont(font)
        painter.setPen(_TEXT)
        painter.drawText(QRectF(cx - radius - 20, cy - radius - 20, 2 * radius + 40, 16),
                         Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                         caption)


# --------------------------------------------------------------------------- add/edit dialog


class _AntennaDialog(QDialog):
    """Modal create/edit dialog for one antenna record."""

    def __init__(self, parent=None, antenna: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("New antenna" if antenna is None
                            else f"Edit antenna — {antenna.get('id', '?')}")
        self.setModal(True)
        self.setObjectName("antenna_dialog")
        self.setStyleSheet(PANEL_QSS + "QDialog#antenna_dialog { background: #f8fafc; }")
        self._antenna = dict(antenna) if antenna else {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(8)
        head = QLabel("New antenna" if antenna is None else "Edit antenna", self)
        head.setStyleSheet("color: #0f172a; font-size: 13pt; font-weight: 700;")
        outer.addWidget(head)

        ident = self._section(outer, "Identity")
        self.name_edit = QLineEdit(str(self._antenna.get("name", "")))
        self.name_edit.setObjectName("ant_name")
        self.name_edit.setPlaceholderText("e.g. Patch panel, 60° 8 dBi")
        ident.addRow("Name", self.name_edit)
        self.id_edit = QLineEdit(str(self._antenna.get("id", "")))
        self.id_edit.setObjectName("ant_id")
        self.id_edit.setPlaceholderText("unique id, e.g. patch_60deg")
        ident.addRow("Antenna ID", self.id_edit)
        self.band_combo = QComboBox()
        self.band_combo.setObjectName("ant_band")
        for b in _ANTENNA_BANDS:
            self.band_combo.addItem(_ANTENNA_BAND_LABELS.get(b, f"{b} GHz"), b)
        self.band_combo.setCurrentIndex(
            max(0, self.band_combo.findData(str(self._antenna.get("band", "") or ""))))
        ident.addRow("Band", self.band_combo)
        self.notes_edit = QLineEdit(str(self._antenna.get("notes", "")))
        self.notes_edit.setObjectName("ant_notes")
        self.notes_edit.setPlaceholderText("source / datasheet (optional)")
        ident.addRow("Notes", self.notes_edit)

        pat = self._section(outer, "Pattern", "Directional antennas aim along the "
                                              "AP's rotation.")
        self.type_combo = QComboBox()
        self.type_combo.addItem("Omnidirectional", None)
        self.type_combo.addItem("Directional", "directional")
        is_dir = self._antenna.get("beamwidth_deg") is not None
        self.type_combo.setCurrentIndex(1 if is_dir else 0)
        pat.addRow("Type", self.type_combo)
        self.gain_spin = self._spin(-50.0, 100.0, self._antenna.get("gain_dbi", 0.0), " dBi")
        pat.addRow("Gain", self.gain_spin)
        self.beam_spin = self._spin(1.0, 360.0, self._antenna.get("beamwidth_deg", 60.0) or 60.0, "°")
        pat.addRow("Beamwidth", self.beam_spin)
        self.side_spin = self._spin(-60.0, 0.0, self._antenna.get("sidelobe_db", -12.0) or -12.0, " dB")
        self.side_spin.setToolTip("Gain outside the main lobe, relative to the main lobe")
        pat.addRow("First sidelobe", self.side_spin)
        self.type_combo.currentIndexChanged.connect(self._on_type_changed)
        self._on_type_changed(self.type_combo.currentIndex())

        footer = QHBoxLayout()
        footer.addStretch(1)
        cancel = button("Cancel", "secondary", self)
        save = button("Save", "primary", self)
        save.setDefault(True)
        cancel.clicked.connect(self.reject)
        save.clicked.connect(self.accept)
        footer.addWidget(cancel)
        footer.addWidget(save)
        outer.addLayout(footer)
        self.resize(420, self.sizeHint().height())

    @staticmethod
    def _spin(lo: float, hi: float, value: Any, suffix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(lo, hi)
        spin.setDecimals(1)
        spin.setValue(float(value or 0.0))
        spin.setSuffix(suffix)
        return spin

    def _section(self, outer: QVBoxLayout, heading: str, hint_text: str = "") -> QFormLayout:
        c = card(self)
        v = QVBoxLayout(c)
        v.setContentsMargins(12, 10, 12, 12)
        v.setSpacing(6)
        v.addWidget(title(heading, c))
        if hint_text:
            v.addWidget(hint(hint_text, c))
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        v.addLayout(form)
        outer.addWidget(c)
        return form

    def _on_type_changed(self, index: int) -> None:
        directional = index == 1
        self.beam_spin.setEnabled(directional)
        self.side_spin.setEnabled(directional)  # omni antennas have no sidelobe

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
        #: Unsaved in-memory catalog edits (cleared by Save catalog).
        self._dirty = False

        content = QWidget()
        content.setObjectName("antenna_content")
        content.setStyleSheet(PANEL_QSS)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)

        layout.addWidget(hint("Antenna patterns AP radios can use. Select one to "
                              "see its pattern; double-click to edit.", body))

        # ---- catalog ----
        layout.addWidget(section_header("Catalog", body))
        self.search_edit = QLineEdit(body)
        self.search_edit.setObjectName("ant_search")
        self.search_edit.setPlaceholderText("Search antennas (name, id, band)…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search_edit)

        self.table = QTableWidget(0, len(_COLUMNS), body)
        self.table.setObjectName("ant_table")
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, len(_COLUMNS)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        style_table(self.table)
        # Fixed height (~8 rows): selecting an antenna must not squeeze the
        # list; the whole tab scrolls instead.
        self.table.setFixedHeight(270)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.table)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        self.add_button = button("+ New antenna", "secondary", body)
        self.add_button.setObjectName("ant_add_button")
        self.edit_button = button("Edit…", "secondary", body)
        self.edit_button.setObjectName("ant_edit_button")
        self.edit_button.setEnabled(False)
        self.delete_button = button("Delete", "danger", body)
        self.delete_button.setObjectName("ant_delete_button")
        self.delete_button.setEnabled(False)
        toolbar.addWidget(self.add_button)
        toolbar.addWidget(self.edit_button)
        toolbar.addWidget(self.delete_button)
        toolbar.addStretch(1)
        layout.addLayout(toolbar)

        save_row = QHBoxLayout()
        self.unsaved_label = label("Unsaved — applies now, lost on restart "
                                   "unless saved.", "warning", body)
        self.unsaved_label.setObjectName("ant_unsaved_label")
        self.unsaved_label.setVisible(False)
        save_row.addWidget(self.unsaved_label, 1)
        self.save_button = button("Save catalog", "secondary", body)
        self.save_button.setObjectName("ant_save_button")
        save_row.addWidget(self.save_button, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(save_row)

        # ---- details ----
        layout.addWidget(section_header("Details", body))
        self.detail_card = card(body)
        self.detail_card.setObjectName("panelCard")
        dv = QVBoxLayout(self.detail_card)
        dv.setContentsMargins(12, 10, 12, 12)
        dv.setSpacing(6)
        self.detail_empty = empty_state("Select an antenna to see its pattern "
                                        "and specs.", self.detail_card)
        dv.addWidget(self.detail_empty)
        self.detail_title = title("", self.detail_card)
        self.detail_title.setWordWrap(True)
        dv.addWidget(self.detail_title)
        self.detail_id = hint("", self.detail_card)
        dv.addWidget(self.detail_id)
        pills = QHBoxLayout()
        pills.setSpacing(6)
        self._pills: list[QLabel] = []
        for _ in range(3):
            pill = QLabel("", self.detail_card)
            pill.setProperty("pill", "true")
            pills.addWidget(pill)
            self._pills.append(pill)
        pills.addStretch(1)
        dv.addLayout(pills)

        self.pattern = _PatternWidget(self.detail_card)
        self.pattern.setObjectName("ant_pattern")
        dv.addWidget(self.pattern)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        self.detail_labels: dict[str, QLabel] = {}
        for r, (text, key) in enumerate((
                ("Type", "type"), ("Beamwidth", "beamwidth_deg"),
                ("Sidelobe", "sidelobe_db"))):
            grid.addWidget(label(text, "field", self.detail_card, wrap=False), r, 0,
                           Qt.AlignmentFlag.AlignTop)
            lab = QLabel("", self.detail_card)
            lab.setObjectName(f"ant_detail_{key}")
            lab.setWordWrap(True)
            grid.addWidget(lab, r, 1)
            self.detail_labels[key] = lab
        grid.setColumnStretch(1, 1)
        self._detail_grid_box = QWidget(self.detail_card)
        self._detail_grid_box.setLayout(grid)
        dv.addWidget(self._detail_grid_box)

        self.pattern_note = hint("Elevation is a sketch only: RFBench's RF model "
                                 "is 2-D and uses the azimuth pattern.", self.detail_card)
        dv.addWidget(self.pattern_note)
        dv.addWidget(divider_line(self.detail_card))
        notes = hint("", self.detail_card)
        notes.setObjectName("ant_detail_notes")
        notes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        dv.addWidget(notes)
        self.detail_labels["notes"] = notes
        # Band and gain are shown as pills; id and name in the card header.
        for key, w in (("id", self.detail_id), ("name", self.detail_title),
                       ("band", self._pills[0]), ("gain_dbi", self._pills[2])):
            w.setObjectName(f"ant_detail_{key}")
            self.detail_labels[key] = w
        layout.addWidget(self.detail_card)
        layout.addStretch(1)

        scroll.setWidget(body)
        outer = QVBoxLayout(content)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        self._refresh_table()
        self._clear_detail()
        self._update_save_state()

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
        right = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for row, ant in enumerate(self._antennas):
            values = [
                str(ant.get("name", "") or ant.get("id", "")),
                _band_text(str(ant.get("band", "") or "")),
                _beam_text(ant),
                f"{float(ant.get('gain_dbi') or 0.0):.1f} dBi",
            ]
            tip = f"{ant.get('name', '')}\nid: {ant.get('id', '')} · {_type_text(ant)}"
            if ant.get("notes"):
                tip += f"\n{ant['notes']}"
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(tip)
                if col >= 2:
                    item.setTextAlignment(right)
                self.table.setItem(row, col, item)
        self._apply_filter(self.search_edit.text())

    def _apply_filter(self, text: str) -> None:
        needle = (text or "").strip().lower()
        for row, ant in enumerate(self._antennas):
            hay = " ".join(str(ant.get(k, "") or "") for k in ("name", "id", "notes", "band"))
            hay += " " + _band_text(str(ant.get("band", "") or "")) + " " + _type_text(ant)
            self.table.setRowHidden(row, bool(needle) and needle not in hay.lower())

    def _selected_index(self) -> int | None:
        rows = {idx.row() for idx in self.table.selectionModel().selectedRows()}
        return rows.pop() if rows else None

    def _selected_antenna(self) -> dict[str, Any] | None:
        idx = self._selected_index()
        if idx is None or idx >= len(self._antennas):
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
        for w in (self.detail_title, self.detail_id, self._detail_grid_box,
                  self.pattern, self.pattern_note, self.detail_labels["notes"],
                  *self._pills):
            w.setVisible(True)
        self.detail_empty.setVisible(False)
        beam = ant.get("beamwidth_deg")
        band = str(ant.get("band", "") or "")
        gain = float(ant.get("gain_dbi") or 0.0)
        side = ant.get("sidelobe_db")
        self.detail_title.setText(str(ant.get("name", "") or ant.get("id", "")))
        self.detail_id.setText(f"id: {ant.get('id', '')}")
        for pill, text in zip(self._pills, (_band_text(band), _type_text(ant),
                                            f"{gain:.1f} dBi")):
            pill.setText(text)
            repolish(pill)
        self.detail_labels["type"].setText(
            "Omnidirectional — rotation has no effect" if beam is None
            else "Directional — rotate the AP to aim it")
        self.detail_labels["beamwidth_deg"].setText(
            "360° (uniform)" if beam is None else f"{float(beam):.1f}°")
        self.detail_labels["sidelobe_db"].setText(
            "—" if side is None else f"{float(side):.1f} dB (relative to main lobe)")
        notes = str(ant.get("notes", "") or "")
        self.detail_labels["notes"].setText(notes)
        self.detail_labels["notes"].setVisible(bool(notes))
        self.pattern.set_pattern(beam, gain, None if side is None else float(side))

    def _clear_detail(self) -> None:
        for lab in self.detail_labels.values():
            lab.setText("")
        self.pattern.clear()
        for w in (self.detail_title, self.detail_id, self._detail_grid_box,
                  self.pattern, self.pattern_note, self.detail_labels["notes"],
                  *self._pills):
            w.setVisible(False)
        self.detail_empty.setVisible(True)

    # ---------------------------------------------------------------- state

    def _set_dirty(self, dirty: bool) -> None:
        self._dirty = dirty
        self._update_save_state()

    def _update_save_state(self) -> None:
        self.unsaved_label.setVisible(self._dirty)
        self.save_button.setProperty("variant", "primary" if self._dirty else "secondary")
        repolish(self.save_button)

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
        self._set_dirty(True)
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
        self.table.selectRow(idx)
        self._set_dirty(True)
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
        self._set_dirty(True)
        self.catalog_changed.emit()

    def _save(self) -> None:
        try:
            save_antennas(self._antennas, self._catalog_path)
        except OSError as exc:
            QMessageBox.critical(self, "Save failed", f"Could not write catalog:\n{exc}")
            return
        self._set_dirty(False)
        QMessageBox.information(self, "Saved", f"Antenna catalog written to {self._catalog_path}")
