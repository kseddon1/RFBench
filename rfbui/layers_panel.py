# SPDX-License-Identifier: MIT
"""Layers tab content: grouped, card-style layer toggles.

Each layer is a card with a swatch drawn in the colours the canvas uses for
that layer, a name, a one-line description and a checkbox. The checkboxes
are the contract (objectName ``layer_<key>``, kept in :attr:`checks`), so
MainWindow's per-floor visibility sync keeps working unchanged. Clicking
anywhere on a card toggles it. Visibility only: nothing here touches the RF
dispatcher.

Signal and CCI live on the Signal Strength tab, not here.
"""

from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

__all__ = ["LayerPanel", "LayerCard", "LAYER_GROUPS", "LAYER_DESCRIPTIONS",
           "CARD_QSS"]

#: Section -> layer keys, top to bottom. Every non-Signal LAYERS key appears.
LAYER_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Floor plan", ("floor_image", "ceiling_zones")),
    ("Design", ("walls", "ap_labels")),
    ("Survey", ("measured", "validation_pins")),
)

LAYER_DESCRIPTIONS: dict[str, str] = {
    "floor_image": "Imported floor-plan drawing",
    "ceiling_zones": "Areas with a fixed ceiling height",
    "walls": "Walls and obstacles with their materials",
    "ap_labels": "AP markers, names and antenna direction",
    "measured": "Survey points (RSSI or residual colour)",
    "validation_pins": "Reserved — nothing is drawn on this layer yet",
    # Signal-tab cards (rfbui.signal_panel) reuse the same card + swatch.
    "heatmap": "Predicted signal strength from every enabled radio",
    "cci": "Where same-channel APs overlap and compete for airtime",
}

_SWATCH_PX = 30

_CARD_QSS = """
QFrame#layerCard {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
}
QFrame#layerCard:hover { border-color: #94a3b8; }
QFrame#layerCard[off="true"] { background: #f8fafc; }
QLabel#layerName { font-weight: 600; color: #0f172a; }
QLabel#layerName[off="true"] { color: #94a3b8; }
QLabel#layerDesc { color: #64748b; }
QLabel#layerDesc[off="true"] { color: #cbd5e1; }
QLabel#layerSection {
    color: #475569; font-weight: 700; letter-spacing: 1px;
    padding: 6px 2px 0 2px;
}
QCheckBox::indicator { width: 18px; height: 18px; }
"""


def _swatch(layer: str) -> QPixmap:
    """Small icon in the canvas's own colours for ``layer``."""
    s = _SWATCH_PX
    pm = QPixmap(s, s)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    r = QRectF(3, 3, s - 6, s - 6)
    if layer == "floor_image":
        # A sheet with a tiny plan sketch on it.
        p.setPen(QPen(QColor(148, 163, 184), 1.2))
        p.setBrush(QBrush(QColor(241, 245, 249)))
        p.drawRoundedRect(r, 3, 3)
        p.setPen(QPen(QColor(100, 116, 139), 1.4))
        p.drawPolyline([QPointF(8, 20), QPointF(8, 9), QPointF(22, 9), QPointF(22, 20)])
        p.drawLine(QPointF(15, 9), QPointF(15, 16))
    elif layer == "ceiling_zones":
        p.setPen(QPen(QColor(51, 65, 85), 1.4))  # canvas zone stroke + fill
        p.setBrush(QBrush(QColor(100, 116, 139, 90)))
        path = QPainterPath()
        path.moveTo(5, 24); path.lineTo(9, 6); path.lineTo(25, 8); path.lineTo(23, 25)
        path.closeSubpath()
        p.drawPath(path)
    elif layer == "walls":
        pen = QPen(QColor(15, 118, 110), 3.2)  # canvas wall teal #0F766E
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawPolyline([QPointF(5, 8), QPointF(5, 24), QPointF(25, 24)])
        p.setPen(QPen(QColor(51, 65, 85), 1.4))
        p.setBrush(QBrush(QColor(148, 163, 184, 110)))
        p.drawRect(QRectF(13, 8, 11, 9))  # obstacle
    elif layer == "ap_labels":
        p.setPen(QPen(QColor(30, 58, 138), 1.2))
        p.setBrush(QBrush(QColor(37, 99, 235, 220)))  # canvas AP marker blue
        p.drawEllipse(QPointF(12, 18), 6, 6)
        pen = QPen(QColor(30, 58, 138), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(QPointF(12, 18), QPointF(21, 14))  # boresight
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(241, 245, 249)))
        p.drawRoundedRect(QRectF(15, 3, 12, 7), 2, 2)  # label halo
    elif layer == "measured":
        for (x, y), rgb in (((9, 10), (94, 60, 153)), ((20, 9), (236, 236, 236)),
                            ((14, 21), (230, 97, 1)), ((23, 21), (94, 60, 153))):
            p.setPen(QPen(QColor(30, 41, 59), 1))
            p.setBrush(QBrush(QColor(*rgb)))  # canvas residual ramp (PuOr)
            p.drawEllipse(QPointF(x, y), 3.6, 3.6)
    elif layer == "validation_pins":
        p.setPen(QPen(QColor(180, 83, 9), 1.2))
        p.setBrush(QBrush(QColor(245, 158, 11)))
        path = QPainterPath()
        path.addEllipse(QPointF(15, 11), 6, 6)
        path.moveTo(10, 14); path.lineTo(15, 26); path.lineTo(20, 14)
        p.drawPath(path.simplified())
        p.setBrush(QBrush(QColor(255, 255, 255)))
        p.drawEllipse(QPointF(15, 11), 2.2, 2.2)
    elif layer == "heatmap":
        # Concentric coverage rings in the canvas step colours: red (weak)
        # outside, orange, green (strong) around a blue AP dot.
        p.setPen(Qt.PenStyle.NoPen)
        c = QPointF(s / 2.0, s / 2.0)
        for radius, rgb in ((12.5, (220, 38, 38)), (9.5, (234, 88, 12)),
                            (6.5, (34, 197, 94)), (3.8, (134, 239, 172))):
            p.setBrush(QBrush(QColor(*rgb)))
            p.drawEllipse(c, radius, radius)
        p.setBrush(QBrush(QColor(37, 99, 235)))
        p.drawEllipse(c, 1.8, 1.8)
    elif layer == "cci":
        # Two overlapping AP footprints; the overlap is the deep CCI violet.
        left, right = QPointF(11, 15), QPointF(19, 15)
        p.setPen(QPen(QColor(76, 29, 149), 1))
        p.setBrush(QBrush(QColor(147, 197, 253, 200)))  # canvas CCI low
        p.drawEllipse(left, 8.5, 8.5)
        p.drawEllipse(right, 8.5, 8.5)
        lens = QPainterPath()
        lens.addEllipse(left, 8.5, 8.5)
        other = QPainterPath()
        other.addEllipse(right, 8.5, 8.5)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(QColor(76, 29, 149, 230)))  # canvas CCI high
        p.drawPath(lens.intersected(other))
    p.end()
    return pm


class _LayerCard(QFrame):
    """One layer row; clicking anywhere toggles the checkbox."""

    def __init__(self, key: str, label: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("layerCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(10)
        icon = QLabel(self)
        icon.setPixmap(_swatch(key))
        icon.setFixedSize(_SWATCH_PX, _SWATCH_PX)
        lay.addWidget(icon)
        text = QVBoxLayout()
        text.setSpacing(1)
        self.name = QLabel(label, self)
        self.name.setObjectName("layerName")
        self.desc = QLabel(LAYER_DESCRIPTIONS.get(key, ""), self)
        self.desc.setObjectName("layerDesc")
        self.desc.setWordWrap(True)
        text.addWidget(self.name)
        text.addWidget(self.desc)
        lay.addLayout(text, 1)
        self.check = QCheckBox(self)
        self.check.setObjectName(f"layer_{key}")
        self.check.setAccessibleName(label)
        self.check.setChecked(True)
        lay.addWidget(self.check, 0, Qt.AlignmentFlag.AlignVCenter)
        self.check.toggled.connect(self._restyle)
        self.setToolTip(f"Show or hide {label}")

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if event.button() == Qt.MouseButton.LeftButton:
            self.check.toggle()
        super().mouseReleaseEvent(event)

    def _restyle(self, on: bool) -> None:
        off = "false" if on else "true"
        for w in (self, self.name, self.desc):
            w.setProperty("off", off)
            w.style().unpolish(w)
            w.style().polish(w)


#: Public aliases for reuse by other tabs (the Signal Strength panel).
LayerCard = _LayerCard
CARD_QSS = _CARD_QSS


class LayerPanel(QWidget):
    """Grouped layer cards + Show all / Hide all.

    ``on_toggle(layer, visible)`` is called for user toggles (wire it to
    ``canvas.set_layer_visible``). :attr:`checks` maps layer key ->
    QCheckBox for MainWindow's sync code.
    """

    def __init__(self, labels: dict[str, str],
                 on_toggle: Optional[Callable[[str, bool], None]] = None,
                 parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet(_CARD_QSS)
        self.checks: dict[str, QCheckBox] = {}
        self.cards: dict[str, _LayerCard] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        v = QVBoxLayout(body)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(6)

        bar = QHBoxLayout()
        bar.addStretch(1)
        self.show_all_button = QPushButton("Show all", body)
        self.show_all_button.setObjectName("layers_show_all")
        self.hide_all_button = QPushButton("Hide all", body)
        self.hide_all_button.setObjectName("layers_hide_all")
        self.show_all_button.clicked.connect(lambda: self.set_all(True))
        self.hide_all_button.clicked.connect(lambda: self.set_all(False))
        bar.addWidget(self.show_all_button)
        bar.addWidget(self.hide_all_button)
        v.addLayout(bar)

        for section, keys in LAYER_GROUPS:
            head = QLabel(section.upper(), body)
            head.setObjectName("layerSection")
            v.addWidget(head)
            for key in keys:
                if key not in labels:
                    continue
                card = _LayerCard(key, labels[key], body)
                if on_toggle is not None:
                    card.check.toggled.connect(
                        lambda checked, k=key: on_toggle(k, bool(checked)))
                v.addWidget(card)
                self.cards[key] = card
                self.checks[key] = card.check

        grouped = {k for _s, ks in LAYER_GROUPS for k in ks}
        extra = [k for k in labels if k not in grouped]
        if extra:  # a layer added later without a group still gets a card
            head = QLabel("OTHER", body)
            head.setObjectName("layerSection")
            v.addWidget(head)
            for key in extra:
                card = _LayerCard(key, labels[key], body)
                if on_toggle is not None:
                    card.check.toggled.connect(
                        lambda checked, k=key: on_toggle(k, bool(checked)))
                v.addWidget(card)
                self.cards[key] = card
                self.checks[key] = card.check

        hint = QLabel("Signal and CCI heatmaps are on the Signal Strength tab.", body)
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #94a3b8; padding-top: 8px;")
        v.addWidget(hint)
        v.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll)

    def set_all(self, visible: bool) -> None:
        for box in self.checks.values():
            box.setChecked(visible)

    def sync_styles(self) -> None:
        """Re-apply dimming after checkboxes were set with signals blocked."""
        for card in self.cards.values():
            card._restyle(card.check.isChecked())
