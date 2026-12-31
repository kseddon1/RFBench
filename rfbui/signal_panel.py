# SPDX-License-Identifier: MIT
"""Signal Strength tab content: heatmap layer cards, band filter, display
range sliders, Re-calculate, and a legend drawn from the canvas colormaps.

Layout (top to bottom, scrollable)::

    HEATMAP LAYERS   Signal / CCI cards (same LayerCard as the Layers tab)
    BANDS            2.4 / 5 / 6 GHz toggle chips
    VISIBLE RANGE    "hide weaker" / "hide stronger" sliders with value pills
                     [ Re-calculate ]
    LEGEND           stepped signal bar + CCI gradient bar

The widgets keep the objectNames MainWindow and the tests rely on
(``layer_heatmap``, ``layer_cci``, ``band_filter_group``,
``band_filter_<band>``, ``signal_min_slider`` / ``signal_max_slider`` /
``signal_min_label`` / ``signal_max_label``, ``recalculate_button``).
Behaviour is wired by MainWindow; this module only builds and styles. Every
control here is display-only except Re-calculate.
"""

from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from rfbui.canvas import _CCI_HIGH, _CCI_LOW, _STEP_COLORS, BAND_LABELS, LAYER_LABELS
from rfbui.layers_panel import LayerCard
from rfbui.ui_style import PANEL_QSS, section_header

__all__ = ["SignalPanel", "PANEL_QSS", "section_header"]

#: Lower edge (dBm) of colour step 0; each step is 10 dB (canvas.render_heatmap).
_WEAK_FLOOR_DBM = -90

_SIGNAL_QSS = PANEL_QSS + """
QPushButton#recalculate_button {
    background: #0f766e; color: #ffffff; font-weight: 600;
    border: none; border-radius: 6px; padding: 8px 12px;
}
QPushButton#recalculate_button:hover { background: #115e59; }
QPushButton#recalculate_button:pressed { background: #134e4a; }
"""

#: Band toggle "chips": applied to the band group only, so the plain
#: ``QCheckBox`` selector cannot leak onto the layer-card checkboxes.
_CHIP_QSS = """
QCheckBox {
    background: #ffffff; color: #475569;
    border: 1px solid #cbd5e1; border-radius: 11px;
    padding: 3px 12px; spacing: 0px; min-height: 16px;
}
QCheckBox:hover { border-color: #94a3b8; }
QCheckBox:checked {
    background: #ccfbf1; color: #0f766e; border-color: #0f766e; font-weight: 600;
}
QCheckBox::indicator { width: 0px; height: 0px; }
"""


class _SignalLegendBar(QWidget):
    """Stepped colour bar matching ``canvas._STEP_COLORS`` with dBm ticks."""

    _BAR_H = 14

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(self._BAR_H + 34)
        self.setToolTip("Each band is 10 dB — ten times more or less signal.\n"
                        "Weaker than -80 dBm is drawn dark red.")

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        n = len(_STEP_COLORS)
        w = self.width() - 2.0
        seg = w / n
        bar = QRectF(1.0, 1.0, w, self._BAR_H)
        clip = QPainterPath()
        clip.addRoundedRect(bar, 4, 4)
        p.save()
        p.setClipPath(clip)
        for i, rgb in enumerate(_STEP_COLORS):
            p.fillRect(QRectF(bar.x() + i * seg, bar.y(), seg + 0.5, bar.height()),
                       QColor(*rgb))
        p.restore()
        p.setPen(QPen(QColor(203, 213, 225), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(bar, 4, 4)

        font = QFont(self.font())
        font.setPointSizeF(max(6.5, font.pointSizeF() - 1.5))
        p.setFont(font)
        tick_y = bar.bottom() + 2
        for i in range(1, n):  # internal boundaries: -80 ... -20
            x = bar.x() + i * seg
            p.setPen(QPen(QColor(148, 163, 184), 1))
            p.drawLine(int(x), int(tick_y), int(x), int(tick_y + 3))
            p.setPen(QColor(71, 85, 105))
            p.drawText(QRectF(x - 16, tick_y + 3, 32, 14),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                       str(_WEAK_FLOOR_DBM + i * 10))
        p.setPen(QColor(148, 163, 184))
        words = QRectF(bar.x(), tick_y + 17, bar.width(), 14)
        p.drawText(words, Qt.AlignmentFlag.AlignLeft, "weak")
        p.drawText(words, Qt.AlignmentFlag.AlignRight, "strong")
        p.end()


class _CciLegendBar(QWidget):
    """Gradient bar matching the canvas CCI ramp (``_CCI_LOW`` -> ``_CCI_HIGH``)."""

    _BAR_H = 14

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(self._BAR_H + 18)

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        bar = QRectF(1.0, 1.0, self.width() - 2.0, self._BAR_H)
        grad = QLinearGradient(bar.left(), 0, bar.right(), 0)
        grad.setColorAt(0.0, QColor(*(int(c) for c in _CCI_LOW)))
        grad.setColorAt(1.0, QColor(*(int(c) for c in _CCI_HIGH)))
        p.setPen(QPen(QColor(203, 213, 225), 1))
        p.setBrush(grad)
        p.drawRoundedRect(bar, 4, 4)
        font = QFont(self.font())
        font.setPointSizeF(max(6.5, font.pointSizeF() - 1.5))
        p.setFont(font)
        p.setPen(QColor(148, 163, 184))
        words = QRectF(bar.x(), bar.bottom() + 2, bar.width(), 14)
        p.drawText(words, Qt.AlignmentFlag.AlignLeft, "low contention")
        p.drawText(words, Qt.AlignmentFlag.AlignRight, "high")
        p.end()


class SignalPanel(QWidget):
    """Signal Strength tab body.

    Attributes MainWindow wires up: :attr:`layer_checks` / :attr:`layer_cards`
    (``"heatmap"``, ``"cci"``), :attr:`band_checks`, :attr:`min_slider`,
    :attr:`max_slider`, :attr:`min_label`, :attr:`max_label`,
    :attr:`recalculate_button`.
    """

    def __init__(self, *, band_visible: Callable[[str], bool],
                 mask_min_dbm: float, mask_max_dbm: float,
                 bands: tuple[str, ...], parent=None) -> None:
        super().__init__(parent)
        self.setStyleSheet(_SIGNAL_QSS)
        self.layer_checks: dict[str, QCheckBox] = {}
        self.layer_cards: dict[str, LayerCard] = {}
        self.band_checks: dict[str, QCheckBox] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        v = QVBoxLayout(body)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(6)

        # --- heatmap layers: same cards as the Layers tab ---------------
        v.addWidget(section_header("Heatmap layers", body))
        for layer, default_on in (("heatmap", True), ("cci", False)):
            card = LayerCard(layer, LAYER_LABELS[layer], body)
            card.check.setChecked(default_on)
            v.addWidget(card)
            self.layer_cards[layer] = card
            self.layer_checks[layer] = card.check

        # --- band filter chips -------------------------------------------
        v.addWidget(section_header("Bands", body))
        group = QFrame(body)
        group.setObjectName("band_filter_group")
        chips = QHBoxLayout(group)
        chips.setContentsMargins(0, 2, 0, 2)
        chips.setSpacing(6)
        for band in bands:
            chip = QCheckBox(BAND_LABELS[band], group)
            chip.setObjectName(f"band_filter_{band}")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setChecked(band_visible(band))
            chip.setToolTip(f"Include {BAND_LABELS[band]} radios in the Signal "
                            "and CCI heatmaps")
            chips.addWidget(chip)
            self.band_checks[band] = chip
        chips.addStretch(1)
        group.setStyleSheet(_CHIP_QSS)
        v.addWidget(group)

        # --- visible range -------------------------------------------------
        v.addWidget(section_header("Visible range", body))
        card = QFrame(body)
        card.setObjectName("panelCard")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(12, 10, 12, 10)
        cv.setSpacing(4)
        self.min_slider, self.min_label = self._slider_row(
            cv, card, "Hide weaker than", "signal_min", (-100, -30), mask_min_dbm,
            keep="right")
        cv.addSpacing(6)
        self.max_slider, self.max_label = self._slider_row(
            cv, card, "Hide stronger than", "signal_max", (-100, 0), mask_max_dbm,
            keep="left")
        hint = QLabel("Display only — moving these never recalculates.", card)
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        cv.addSpacing(4)
        cv.addWidget(hint)
        v.addWidget(card)

        self.recalculate_button = QPushButton("Re-calculate", body)
        self.recalculate_button.setObjectName("recalculate_button")
        self.recalculate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.recalculate_button.setToolTip(
            "Recompute the RF prediction now (normally automatic after edits)")
        v.addSpacing(4)
        v.addWidget(self.recalculate_button)

        # --- legend -------------------------------------------------------
        v.addWidget(section_header("Legend", body))
        legend = QFrame(body)
        legend.setObjectName("panelCard")
        lv = QVBoxLayout(legend)
        lv.setContentsMargins(12, 10, 12, 10)
        lv.setSpacing(4)
        sig_title = QLabel("Signal (dBm)", legend)
        sig_title.setProperty("role", "field")
        lv.addWidget(sig_title)
        lv.addWidget(_SignalLegendBar(legend))
        lv.addSpacing(4)
        cci_title = QLabel("Co-channel interference", legend)
        cci_title.setProperty("role", "field")
        lv.addWidget(cci_title)
        lv.addWidget(_CciLegendBar(legend))
        v.addWidget(legend)

        v.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll)

    @staticmethod
    def fmt_dbm(value: float) -> str:
        return f"{int(round(value))} dBm"

    def _slider_row(self, layout: QVBoxLayout, parent: QWidget, text: str,
                    name: str, rng: tuple[int, int],
                    value: float, keep: str) -> tuple[QSlider, QLabel]:
        row = QHBoxLayout()
        label = QLabel(text, parent)
        label.setProperty("role", "field")
        pill = QLabel(self.fmt_dbm(value), parent)
        pill.setObjectName(f"{name}_label")
        pill.setProperty("pill", "true")
        row.addWidget(label, 1)
        row.addWidget(pill, 0, Qt.AlignmentFlag.AlignRight)
        layout.addLayout(row)
        slider = QSlider(Qt.Orientation.Horizontal, parent)
        slider.setObjectName(f"{name}_slider")
        slider.setProperty("keep", keep)  # which side of the handle stays visible
        slider.setRange(*rng)
        slider.setValue(int(value))
        slider.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(slider)
        return slider, pill

    def sync_styles(self) -> None:
        """Re-apply card dimming after checkboxes were set with signals blocked."""
        for card in self.layer_cards.values():
            card._restyle(card.check.isChecked())
