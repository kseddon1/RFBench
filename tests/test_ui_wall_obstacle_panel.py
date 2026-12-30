# SPDX-License-Identifier: MIT
"""Walls & Obstacles panel: per-band dB loss visible in the materials table.

Lazy ``_qt`` fixture — no module-level PyQt6 (engine tests assert it is
absent from sys.modules).
"""

import json
import os
from pathlib import Path

import pytest

WallObstacleManagerPanel = None
_APP = None
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _qt():
    global WallObstacleManagerPanel, _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from rfbui.wall_obstacle_panel import WallObstacleManagerPanel as _P

    _APP = QApplication.instance() or QApplication([])
    WallObstacleManagerPanel = _P
    yield


def test_loss_columns_follow_name_with_readable_headers():
    p = WallObstacleManagerPanel()
    t = p.mat_table
    headers = [t.horizontalHeaderItem(c).text() for c in range(t.columnCount())]
    assert headers == ["Material", "2.4 GHz dB", "5 GHz dB", "6 GHz dB", "ID"]
    mats = json.loads((ROOT / "data" / "materials.json").read_text())["materials"]
    assert t.rowCount() == len(mats)
    first = mats[0]
    assert t.item(0, 0).text() == first["name"]
    assert [t.item(0, c).text() for c in (1, 2, 3)] == [
        f"{float(first['loss_db'][b]):g}" for b in ("2.4", "5", "6")]
    assert t.item(0, 4).text() == first["id"]
    assert first["id"] in t.item(0, 1).toolTip()  # hover shows id + basis


def test_loss_columns_fit_sidebar_width_without_scrolling():
    p = WallObstacleManagerPanel()
    p.resize(500, 600)
    p.show()
    _APP.processEvents()
    t = p.mat_table
    total = sum(t.columnWidth(c) for c in range(t.columnCount()))
    assert total <= t.viewport().width()
    assert t.columnWidth(0) > 100  # name keeps readable room
    p.close()


def test_dock_title_renders_ampersand():
    p = WallObstacleManagerPanel()
    assert p.windowTitle() == "Walls && Obstacles"  # "&&" displays as "&"
