# SPDX-License-Identifier: MIT
"""APs tab content: a floor summary (AP / enabled / radio counts, radios per
band), a how-to hint, an empty state, and the AP table.

The table itself is MainWindow's ``ap_table`` (``QTableView`` over
:class:`rfbui.apmodel.APTableModel`); this panel only frames and styles it and
listens to the model to keep the summary current. No editing logic lives here.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QHBoxLayout, QLabel, QTableView, QVBoxLayout, QWidget

from rfbengine.floor import VALID_BANDS
from rfbui.canvas import BAND_LABELS
from rfbui.ui_style import (
    PANEL_QSS,
    Tile,
    empty_state,
    hint,
    repolish,
    section_header,
    style_table,
)

__all__ = ["APPanel"]


class APPanel(QWidget):
    """Frame for the AP table. ``model`` must expose ``floor`` (or None)."""

    def __init__(self, table: QTableView, model, parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet(PANEL_QSS)
        self._table = table
        self._model = model

        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(6)

        v.addWidget(section_header("This floor", self))
        tiles = QHBoxLayout()
        tiles.setSpacing(6)
        self.tile_aps = Tile("APs", self)
        self.tile_enabled = Tile("Enabled", self)
        self.tile_radios = Tile("Radios", self)
        for t in (self.tile_aps, self.tile_enabled, self.tile_radios):
            tiles.addWidget(t, 1)
        v.addLayout(tiles)

        chips = QHBoxLayout()
        chips.setSpacing(6)
        self.band_pills: dict[str, QLabel] = {}
        for band in VALID_BANDS:
            pill = QLabel("", self)
            pill.setProperty("pill", "true")
            pill.setToolTip(f"Enabled {BAND_LABELS[band]} radios on enabled APs")
            chips.addWidget(pill)
            self.band_pills[band] = pill
        chips.addStretch(1)
        v.addLayout(chips)

        v.addWidget(section_header("Access points", self))
        v.addWidget(hint("Double-click a cell to edit. For channels, widths and "
                         "antennas, right-click the AP on the canvas → "
                         "Properties…", self))
        self.empty = empty_state("No APs on this floor yet. Choose AP Place in "
                                 "the toolbar, then click the canvas.", self)
        v.addWidget(self.empty)
        style_table(table)
        table.setParent(self)
        v.addWidget(table, 1)
        # Trailing spacer: grows only when the table is hidden (empty floor).
        self._layout = v
        self._spacer_index = v.count()
        v.addStretch(0)

        for sig in (model.modelReset, model.rowsInserted, model.rowsRemoved,
                    model.layoutChanged):
            sig.connect(self._on_structure_changed)
        model.dataChanged.connect(lambda *_: self.refresh())
        self._on_structure_changed()

    def _on_structure_changed(self, *_args) -> None:
        # Size columns to the real data (the table is built before any floor
        # is loaded, so construction-time sizing only saw the headers).
        self._table.resizeColumnsToContents()
        self.refresh()

    def refresh(self) -> None:
        floor = getattr(self._model, "floor", None)
        aps = list(floor.aps) if floor is not None else []
        enabled = [ap for ap in aps if ap.enabled]
        per_band = {b: sum(1 for ap in enabled if ap.bands[b].enabled)
                    for b in VALID_BANDS}
        radios = sum(per_band.values())

        self.tile_aps.set(str(len(aps)), "" if aps else "muted")
        off = len(aps) - len(enabled)
        self.tile_enabled.set(str(len(enabled)),
                              "bad" if off and not enabled else ("" if aps else "muted"))
        self.tile_enabled.setToolTip(f"{off} disabled" if off else "")
        self.tile_radios.set(str(radios), "" if radios else "muted")
        for band, pill in self.band_pills.items():
            n = per_band[band]
            pill.setText(f"{BAND_LABELS[band]} · {n}")
            pill.setStyleSheet("" if n else "color: #94a3b8;")
            repolish(pill)

        has = bool(aps)
        self._table.setVisible(has)
        self.empty.setVisible(not has)
        self._layout.setStretch(self._spacer_index, 0 if has else 1)
