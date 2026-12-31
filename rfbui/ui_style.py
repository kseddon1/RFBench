# SPDX-License-Identifier: MIT
"""Shared sidebar look for the dock tabs (Layers, APs, Walls & Obstacles,
Signal Strength, RF Calibration).

One stylesheet (:data:`PANEL_QSS`) plus small widget helpers so every tab
uses the same cards, section headers, hint text, buttons, tables, tiles and
empty states. Styling is keyed on objectName ``panelCard`` / ``layerCard``
and on dynamic properties (``role``, ``variant``, ``tone``, ``pill``) — never
on the objectNames the tests and MainWindow rely on.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QLabel,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from rfbui.layers_panel import CARD_QSS

__all__ = [
    "PANEL_QSS", "section_header", "repolish", "label", "hint", "title", "field",
    "empty_state", "card", "divider", "button", "Tile", "style_table", "fit_table",
]

PANEL_QSS = CARD_QSS + """
QFrame#panelCard {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
}
QLabel[role="hint"] { color: #64748b; }
QLabel[role="title"] { color: #0f172a; font-weight: 600; }
QLabel[role="field"] { color: #334155; font-weight: 600; }
QLabel[role="empty"] {
    color: #64748b; background: #f8fafc;
    border: 1px dashed #cbd5e1; border-radius: 6px; padding: 10px;
}
QLabel[role="warning"] {
    color: #92400e; background: #fffbeb; border: 1px solid #fcd34d;
    border-radius: 6px; padding: 4px 8px;
}
QFrame[role="divider"] { background: #e2e8f0; max-height: 1px; min-height: 1px; }
QFrame[role="tile"] {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px;
}
QLabel[role="tileValue"] { color: #0f172a; font-weight: 700; font-size: 13pt; }
QLabel[role="tileValue"][tone="good"] { color: #047857; }
QLabel[role="tileValue"][tone="bad"] { color: #b91c1c; }
QLabel[role="tileValue"][tone="muted"] { color: #94a3b8; }
QLabel[role="tileCaption"] { color: #64748b; }
QLabel[pill="true"] {
    background: #f1f5f9; color: #0f172a; font-weight: 600;
    border: 1px solid #e2e8f0; border-radius: 9px; padding: 1px 8px;
}
QSlider::groove:horizontal {
    height: 6px; background: #e2e8f0; border-radius: 3px;
}
/* Teal fill = the VISIBLE part of the range (set per slider). */
QSlider[keep="right"]::add-page:horizontal,
QSlider[keep="left"]::sub-page:horizontal { background: #5eead4; border-radius: 3px; }
QSlider::handle:horizontal {
    background: #ffffff; border: 2px solid #0f766e;
    width: 14px; height: 14px; margin: -6px 0; border-radius: 9px;
}
QSlider::handle:horizontal:hover { background: #f0fdfa; }
QPushButton[variant="primary"] {
    background: #0f766e; color: #ffffff; font-weight: 600;
    border: none; border-radius: 6px; padding: 6px 12px;
}
QPushButton[variant="primary"]:hover { background: #115e59; }
QPushButton[variant="primary"]:pressed { background: #134e4a; }
QPushButton[variant="primary"]:disabled { background: #cbd5e1; color: #f8fafc; }
QPushButton[variant="secondary"] {
    background: #ffffff; color: #0f172a;
    border: 1px solid #cbd5e1; border-radius: 6px; padding: 5px 12px;
}
QPushButton[variant="secondary"]:hover { border-color: #94a3b8; background: #f8fafc; }
QPushButton[variant="secondary"]:disabled { color: #cbd5e1; border-color: #e2e8f0; }
QPushButton[variant="danger"] {
    background: transparent; color: #b91c1c; border: none; padding: 4px 6px;
}
QPushButton[variant="danger"]:hover { color: #7f1d1d; text-decoration: underline; }
QPushButton[variant="danger"]:disabled { color: #e2e8f0; }
QTableView, QTableWidget {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px;
    gridline-color: #f1f5f9; alternate-background-color: #f8fafc;
    selection-background-color: #ccfbf1; selection-color: #0f172a;
}
QHeaderView::section {
    background: #f8fafc; color: #475569; font-weight: 600;
    border: none; border-bottom: 1px solid #e2e8f0; padding: 4px 6px;
}
QTabWidget::pane { border: none; }
QTabBar::tab {
    background: transparent; color: #64748b; border: none;
    border-bottom: 2px solid transparent; padding: 6px 10px; margin-right: 4px;
}
QTabBar::tab:hover { color: #0f172a; }
QTabBar::tab:selected { color: #0f766e; border-bottom-color: #0f766e; font-weight: 600; }
QDoubleSpinBox, QComboBox { min-height: 22px; }
"""


def section_header(text: str, parent: QWidget) -> QLabel:
    """Small caps section header (same style as the Layers tab)."""
    head = QLabel(text.upper(), parent)
    head.setObjectName("layerSection")
    return head


def repolish(w: QWidget) -> None:
    """Re-evaluate the stylesheet after a dynamic property change."""
    w.style().unpolish(w)
    w.style().polish(w)


def label(text: str, role: str, parent: QWidget, wrap: bool = True) -> QLabel:
    lab = QLabel(text, parent)
    lab.setProperty("role", role)
    lab.setWordWrap(wrap)
    return lab


def hint(text: str, parent: QWidget) -> QLabel:
    return label(text, "hint", parent)


def title(text: str, parent: QWidget) -> QLabel:
    return label(text, "title", parent)


def field(text: str, parent: QWidget) -> QLabel:
    return label(text, "field", parent, wrap=False)


def empty_state(text: str, parent: QWidget) -> QLabel:
    lab = label(text, "empty", parent)
    lab.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return lab


def card(parent: QWidget) -> QFrame:
    c = QFrame(parent)
    c.setObjectName("panelCard")
    return c


def divider(parent: QWidget) -> QFrame:
    line = QFrame(parent)
    line.setProperty("role", "divider")
    return line


def button(text: str, variant: str, parent: QWidget) -> QPushButton:
    """``variant``: ``primary`` | ``secondary`` | ``danger`` (or a tab-specific one)."""
    b = QPushButton(text, parent)
    b.setProperty("variant", variant)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    return b


class Tile(QFrame):
    """Small metric tile: big value over a caption."""

    def __init__(self, caption: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setProperty("role", "tile")
        v = QVBoxLayout(self)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(0)
        self.value = label("—", "tileValue", self, wrap=False)
        self.caption = label(caption, "tileCaption", self, wrap=False)
        v.addWidget(self.value)
        v.addWidget(self.caption)

    def set(self, text: str, tone: str = "") -> None:
        self.value.setText(text)
        self.value.setProperty("tone", tone)
        repolish(self.value)


def style_table(table: QTableView) -> None:
    """Common table chrome: no row numbers, zebra rows, no cell wrapping."""
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)


def fit_table(table: QTableView, empty: QLabel, max_rows: int = 6) -> None:
    """Show ``empty`` instead of a blank table, and size the table to its rows
    (up to ``max_rows``) instead of a fixed tall box."""
    n = table.model().rowCount() if table.model() is not None else 0
    table.setVisible(n > 0)
    empty.setVisible(n == 0)
    if n == 0:
        return
    style_table(table)
    rows = sum(table.rowHeight(r) for r in range(min(n, max_rows)))
    h = (table.horizontalHeader().sizeHint().height() + rows
         + 2 * table.frameWidth() + table.horizontalScrollBar().sizeHint().height())
    table.setFixedHeight(h)
