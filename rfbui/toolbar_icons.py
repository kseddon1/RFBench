# SPDX-License-Identifier: MIT
"""Toolbar icons, drawn with QPainter (no image assets to ship or theme).

Each icon is a monochrome line drawing on a 24x24 grid, rendered at 2x for
HiDPI. :func:`toolbar_icon` returns a QIcon whose "off" state is slate and
whose "on" (checked) state is the app's teal, so the active tool reads at a
glance; Qt derives the disabled look automatically.
"""

from __future__ import annotations

import math
from typing import Callable

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap, QPolygonF

__all__ = ["toolbar_icon", "ICON_NAMES"]

_SLATE = QColor(51, 65, 85)
_TEAL = QColor(15, 118, 110)
_PX = 24
_SCALE = 2


def _pen(p: QPainter, color: QColor, width: float = 1.8,
         style: Qt.PenStyle = Qt.PenStyle.SolidLine) -> None:
    pen = QPen(color, width, style)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)


def _arrow_head(p: QPainter, tip: QPointF, angle_deg: float, size: float = 3.2) -> None:
    a = math.radians(angle_deg)
    for off in (150, -150):
        b = a + math.radians(off)
        p.drawLine(tip, QPointF(tip.x() + size * math.cos(b), tip.y() + size * math.sin(b)))


def _pan(p, c):
    _pen(p, c)
    p.drawLine(QPointF(12, 3.5), QPointF(12, 20.5))
    p.drawLine(QPointF(3.5, 12), QPointF(20.5, 12))
    for tip, ang in ((QPointF(12, 3.5), -90), (QPointF(12, 20.5), 90),
                     (QPointF(3.5, 12), 180), (QPointF(20.5, 12), 0)):
        _arrow_head(p, tip, ang)


def _calibrate(p, c):
    # Diagonal ruler with ticks.
    _pen(p, c, 1.6)
    p.save()
    p.translate(12, 12)
    p.rotate(-35)
    p.drawRoundedRect(QRectF(-10, -3.5, 20, 7), 1.5, 1.5)
    for i, x in enumerate(range(-7, 9, 3)):
        p.drawLine(QPointF(x, -3.5), QPointF(x, -3.5 + (3.2 if i % 2 == 0 else 2)))
    p.restore()


def _wall(p, c):
    _pen(p, c, 3.0)
    p.drawPolyline(QPolygonF([QPointF(5, 4), QPointF(5, 19), QPointF(20, 19)]))


def _obstacle(p, c):
    _pen(p, c, 1.6)
    r = QRectF(5, 6, 14, 12)
    p.drawRect(r)
    p.save()
    p.setClipRect(r)
    _pen(p, c, 1.0)
    for k in range(-12, 16, 4):
        p.drawLine(QPointF(5 + k, 18), QPointF(5 + k + 12, 6))
    p.restore()


def _zone(p, c):
    _pen(p, c, 1.6, Qt.PenStyle.DashLine)
    p.drawPolygon(QPolygonF([QPointF(4, 18), QPointF(6, 5), QPointF(19, 7),
                             QPointF(20, 19)]))


def _ap_place(p, c):
    _pen(p, c, 1.7)
    p.setBrush(c)
    p.drawEllipse(QPointF(9, 15), 2.2, 2.2)
    p.setBrush(Qt.BrushStyle.NoBrush)
    for r in (5.0, 8.5):
        p.drawArc(QRectF(9 - r, 15 - r, 2 * r, 2 * r), 30 * 16, 120 * 16)
    p.drawLine(QPointF(18.5, 14), QPointF(18.5, 21))  # plus = "add AP"
    p.drawLine(QPointF(15, 17.5), QPointF(22, 17.5))


def _measure(p, c):
    _pen(p, c, 1.6)
    p.drawLine(QPointF(4, 12), QPointF(20, 12))
    p.drawLine(QPointF(4, 7.5), QPointF(4, 16.5))
    p.drawLine(QPointF(20, 7.5), QPointF(20, 16.5))
    _arrow_head(p, QPointF(4.5, 12), 180, 2.8)
    _arrow_head(p, QPointF(19.5, 12), 0, 2.8)


def _select(p, c):
    _pen(p, c, 1.5)
    p.drawPolygon(QPolygonF([QPointF(6, 3.5), QPointF(6, 18.5), QPointF(10, 14.8),
                             QPointF(13, 20.5), QPointF(15.5, 19.3),
                             QPointF(12.6, 13.6), QPointF(17.5, 13.6)]))


def _erase(p, c):
    _pen(p, c, 1.6)
    p.save()
    p.translate(12, 11)
    p.rotate(-40)
    p.drawRoundedRect(QRectF(-8, -4, 16, 8), 1.5, 1.5)
    p.drawLine(QPointF(-1.5, -4), QPointF(-1.5, 4))
    p.restore()
    p.drawLine(QPointF(5, 20), QPointF(19, 20))


def _survey_stamp(p, c):
    _pen(p, c, 1.6)
    path = QPainterPath()
    path.moveTo(9, 21)
    path.cubicTo(3.5, 14.5, 3.5, 12.5, 3.5, 10.5)
    path.arcTo(QRectF(3.5, 5, 11, 11), 180, -180)
    path.cubicTo(14.5, 12.5, 14.5, 14.5, 9, 21)
    p.drawPath(path)
    p.drawEllipse(QPointF(9, 10.5), 1.8, 1.8)
    for r in (3.5, 6.5):  # signal arcs = "take a reading"
        p.drawArc(QRectF(14 - r, 8 - r, 2 * r, 2 * r), -40 * 16, 80 * 16)


def _fit(p, c):
    _pen(p, c, 1.8)
    for (x, y, dx, dy) in ((4, 4, 1, 1), (20, 4, -1, 1), (4, 20, 1, -1), (20, 20, -1, -1)):
        p.drawLine(QPointF(x, y), QPointF(x + 5 * dx, y))
        p.drawLine(QPointF(x, y), QPointF(x, y + 5 * dy))
    p.drawRect(QRectF(9, 9, 6, 6))


def _lock(p, c, closed: bool):
    _pen(p, c, 1.7)
    body = QRectF(5.5, 11, 13, 9.5)
    p.drawRoundedRect(body, 2, 2)
    shackle = QPainterPath()
    if closed:
        shackle.moveTo(8.5, 11)
        shackle.lineTo(8.5, 8)
        shackle.arcTo(QRectF(8.5, 4.5, 7, 7), 180, -180)
        shackle.lineTo(15.5, 11)
    else:
        shackle.moveTo(8.5, 11)
        shackle.lineTo(8.5, 7)
        shackle.arcTo(QRectF(8.5, 3.5, 7, 7), 180, -180)
        shackle.lineTo(15.5, 8)
    p.drawPath(shackle)
    p.drawLine(QPointF(12, 14.5), QPointF(12, 17))


def _undo(p, c, redo: bool = False):
    _pen(p, c, 1.8)
    if redo:
        p.translate(24, 0)
        p.scale(-1, 1)
    path = QPainterPath()
    path.moveTo(5, 9)
    path.lineTo(14, 9)
    path.cubicTo(22, 9, 22, 20, 14, 20)
    path.lineTo(9, 20)
    p.drawPath(path)
    _arrow_head(p, QPointF(5, 9), 180, 4)


_DRAW: dict[str, Callable[[QPainter, QColor], None]] = {
    "pan": _pan,
    "calibrate": _calibrate,
    "wall": _wall,
    "obstacle": _obstacle,
    "zone": _zone,
    "ap_place": _ap_place,
    "measure": _measure,
    "select": _select,
    "erase": _erase,
    "survey_stamp": _survey_stamp,
    "fit": _fit,
    "lock_closed": lambda p, c: _lock(p, c, True),
    "lock_open": lambda p, c: _lock(p, c, False),
    "undo": _undo,
    "redo": lambda p, c: _undo(p, c, redo=True),
}
ICON_NAMES = tuple(_DRAW)


def _pixmap(name: str, color: QColor) -> QPixmap:
    pm = QPixmap(_PX * _SCALE, _PX * _SCALE)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(_SCALE, _SCALE)
    _DRAW[name](p, color)
    p.end()
    pm.setDevicePixelRatio(_SCALE)
    return pm


def toolbar_icon(name: str) -> QIcon:
    """Slate icon, teal when the action is checked. Unknown names -> empty icon."""
    if name not in _DRAW:
        return QIcon()
    icon = QIcon()
    icon.addPixmap(_pixmap(name, _SLATE), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_pixmap(name, _TEAL), QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(_pixmap(name, _TEAL), QIcon.Mode.Active, QIcon.State.On)
    return icon
