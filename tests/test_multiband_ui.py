# SPDX-License-Identifier: MIT
"""Multi-band heatmap: band filter layers, per-AP band toggles, per-band CCI.

Covers the UI half of the multi-band refactor:

- ``compute_cci(bands=..., rssi=...)``: per-band split sums to the all-band
  score; a precomputed rssi tensor gives bit-identical results.
- Canvas band filter (Signal-tab checkboxes): display-only, persisted in
  ``view_state.layer_visibility``, drops a band's slices from the heatmap,
  CCI and coverage snapshot.
- AP properties dialog: per-band enable/antenna/channel/width edits are
  undoable and channel choices come from the catalog.
- AP table band columns: user-checkable, undoable, tensor-dirty.
"""

import os

import numpy as np
import pytest

from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    FloorDesign,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
)
from rfbengine.propagation import compute_cci, compute_signal, grid_dims

_CAL = Calibration(width_px=400, height_px=300, feet_per_pixel=0.25,
                   image_sha256="a" * 64)


def _ap(ap_id, x, y, enabled_bands=("2.4", "5", "6"), **kw):
    defaults = {"2.4": 1, "5": 36, "6": 5}
    bands = {b: BandConfig(enabled=b in enabled_bands, antenna_id="",
                           channel=defaults[b], width_mhz=20)
             for b in VALID_BANDS}
    fields = dict(id=ap_id, name=ap_id, enabled=True, x_ft=float(x),
                  y_ft=float(y), mounting_height_ft=10.0, rotation_deg=0.0,
                  pattern_plane="azimuth", tx_power_dbm=20.0,
                  spatial_streams=2, guard_interval_us=800, bands=bands)
    fields.update(kw)
    return APRecord(**fields)


def _floor(*aps):
    return FloorDesign(floor_id="floor_1", name="Main", calibration=_CAL,
                       walls=[], obstacles=[], ceiling_zones=[],
                       aps=list(aps), view_state=ViewState(),
                       default_ceiling_height_ft=10.0)


# ------------------------------------------------------------------ engine


def test_cci_band_split_sums_to_all_bands():
    floor = _floor(_ap("a", 10, 10), _ap("b", 40, 30), _ap("c", 80, 60))
    total = compute_cci(floor)
    parts = sum(compute_cci(floor, bands=(b,)) for b in VALID_BANDS)
    assert total.any()
    assert np.allclose(total, parts)


def test_cci_reuses_precomputed_rssi_bitwise():
    floor = _floor(_ap("a", 10, 10), _ap("b", 40, 30))
    rssi = compute_signal(floor)
    for b in VALID_BANDS:
        assert np.array_equal(compute_cci(floor, bands=(b,)),
                              compute_cci(floor, bands=(b,), rssi=rssi))


def test_cci_rejects_unknown_band_and_stale_rssi():
    floor = _floor(_ap("a", 10, 10), _ap("b", 40, 30))
    with pytest.raises(ValueError):
        compute_cci(floor, bands=("7",))
    with pytest.raises(ValueError):
        compute_cci(floor, rssi=np.zeros((2, 2, 1), dtype=np.float32))


def test_cci_band_filter_ignores_other_band_radios():
    # Only 5 GHz is shared; filtering to 2.4 leaves a single radio -> zeros.
    floor = _floor(_ap("a", 10, 10, enabled_bands=("5",)),
                   _ap("b", 40, 30, enabled_bands=("5", "2.4")))
    assert compute_cci(floor, bands=("5",)).any()
    assert not compute_cci(floor, bands=("2.4",)).any()


# ---------------------------------------------------------------------- UI

Qt = QApplication = QUndoStack = CanvasView = DirtyDispatcher = None
MainWindow = APTableModel = None
_APP = None


@pytest.fixture(autouse=True)
def _qt():
    global Qt, QApplication, QUndoStack, CanvasView, DirtyDispatcher
    global MainWindow, APTableModel, _APP
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import Qt as _Qt
    from PyQt6.QtGui import QUndoStack as _QS
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.apmodel import APTableModel as _M
    from rfbui.canvas import CanvasView as _CV
    from rfbui.dispatcher import DirtyDispatcher as _DD
    from rfbui.main import MainWindow as _MW

    _APP = _QA.instance() or _QA([])  # keep a reference: GC'd app => abort
    Qt, QApplication, QUndoStack = _Qt, _QA, _QS
    CanvasView, DirtyDispatcher, MainWindow, APTableModel = _CV, _DD, _MW, _M
    yield


def _canvas(floor):
    cv = CanvasView(dispatcher=DirtyDispatcher(), undo_stack=QUndoStack())
    cv.set_floor(floor)
    return cv


def _heatmap_alpha(cv):
    """Rendered heatmap BGRA bytes -> (gy, gx, 4) array, or None if empty."""
    if cv._heatmap_bytes is None:
        return None
    gy, gx = cv._heatmap_tensor.shape[:2]
    return np.frombuffer(cv._heatmap_bytes, dtype=np.uint8).reshape(gy, gx, 4)


def _two_band_tensor(floor):
    """One AP on 2.4 (strong at [5,5]) and 5 GHz (weak there)."""
    gy, gx = grid_dims(floor)
    t = np.full((gy, gx, 2), -95.0, dtype=np.float32)
    t[5, 5, 0] = -40.0  # 2.4 slice
    t[5, 5, 1] = -85.0  # 5 slice
    return t


def test_band_filter_selects_heatmap_slices_without_dirtying():
    floor = _floor(_ap("a", 5, 5, enabled_bands=("2.4", "5")))
    cv = _canvas(floor)
    cv.dispatcher.flush()
    cv.render_heatmap(_two_band_tensor(floor))
    strong = _heatmap_alpha(cv)[5, 5].copy()
    cv.set_band_visible("2.4", False)
    weak = _heatmap_alpha(cv)[5, 5]
    assert not np.array_equal(strong, weak)  # colour now from the -85 slice
    assert cv.dispatcher.tensor_pending is False  # display-only
    assert floor.view_state.layer_visibility["band_2.4"] is False
    cv.set_band_visible("5", False)
    assert cv._layer_items["heatmap"] == []  # nothing visible to draw
    cv.set_band_visible("2.4", True)
    assert np.array_equal(_heatmap_alpha(cv)[5, 5], strong)


def test_band_filter_persists_across_floor_reload():
    floor = _floor(_ap("a", 5, 5))
    floor.view_state.layer_visibility["band_6"] = False
    cv = _canvas(floor)
    assert cv.band_visible("6") is False
    assert cv.visible_bands() == ("2.4", "5")


def test_cci_layer_sums_visible_bands_only():
    floor = _floor(_ap("a", 5, 5))
    cv = _canvas(floor)
    gy, gx = grid_dims(floor)
    per = {b: np.zeros((gy, gx), dtype=np.float32) for b in VALID_BANDS}
    per["2.4"][1, 1] = 1.0
    per["5"][1, 1] = 2.0
    cv.render_cci(per)
    assert cv._cci_tensor[1, 1] == 3.0
    cv.set_band_visible("5", False)
    assert cv._cci_tensor[1, 1] == 1.0
    cv.set_band_visible("2.4", False)
    assert cv._cci_tensor[1, 1] == 0.0


def test_snapshot_respects_band_filter(monkeypatch):
    floor = _floor(_ap("a", 5, 5, enabled_bands=("2.4", "5")))
    cv = _canvas(floor)
    from PyQt6.QtCore import QPointF
    cv.render_heatmap(_two_band_tensor(floor))
    pt = QPointF(5.5, 5.5)
    assert cv._snapshot_rows(pt)[0][2] == -40.0
    cv.set_band_visible("2.4", False)
    assert cv._snapshot_rows(pt)[0][2] == -85.0
    cv.set_band_visible("5", False)
    assert cv._snapshot_rows(pt) == []


def test_props_dialog_band_edits_undoable_and_catalog_backed():
    ap = _ap("a", 5, 5)
    cv = _canvas(_floor(ap))
    cv.dispatcher.flush()
    cv.show_entity_properties("ap", "a")
    dlg = cv._property_dialogs[-1]
    ctrl = dlg._band_controls["5"]
    chans = [ctrl.channel_combo.itemData(i) for i in range(ctrl.channel_combo.count())]
    assert 36 in chans and 7 not in chans  # 5 GHz catalog channels only
    ctrl.enabled_check.setChecked(False)
    assert not ctrl.channel_combo.isEnabled()  # greyed out while off
    g = dlg._band_controls["2.4"]
    g.channel_combo.setCurrentIndex(g.channel_combo.findData(6))
    dlg.tx_spin.setValue(25.0)
    dlg._apply_and_accept()
    assert ap.bands["5"].enabled is False
    assert ap.bands["2.4"].channel == 6
    assert ap.tx_power_dbm == 25.0
    assert cv.dispatcher.tensor_pending is True
    cv.undo_stack.undo()  # one macro: AP-level + per-band together
    assert ap.bands["5"].enabled is True
    assert ap.bands["2.4"].channel == 1
    assert ap.tx_power_dbm == 20.0


def test_props_dialog_ok_without_edits_pushes_nothing():
    ap = _ap("a", 5, 5)
    cv = _canvas(_floor(ap))
    cv.show_entity_properties("ap", "a")
    cv._property_dialogs[-1]._apply_and_accept()
    assert cv.undo_stack.count() == 0


def test_ap_table_band_columns_toggle_undoable():
    from rfbui.apmodel import BAND_COLUMNS, COLUMNS
    ap = _ap("a", 5, 5)
    floor = _floor(ap)
    stack, disp = QUndoStack(), DirtyDispatcher()
    m = APTableModel(stack, disp)
    m.set_floor(floor)
    col = COLUMNS.index("band_6")
    idx = m.index(0, col)
    assert set(BAND_COLUMNS.values()) == set(VALID_BANDS)
    assert m.flags(idx) & Qt.ItemFlag.ItemIsUserCheckable
    assert m.data(idx, int(Qt.ItemDataRole.CheckStateRole)) == Qt.CheckState.Checked
    assert m.setData(idx, Qt.CheckState.Unchecked.value,
                     int(Qt.ItemDataRole.CheckStateRole))
    assert ap.bands["6"].enabled is False
    assert disp.tensor_pending is True
    assert m.data(idx, int(Qt.ItemDataRole.CheckStateRole)) == Qt.CheckState.Unchecked
    stack.undo()
    assert ap.bands["6"].enabled is True
    # Unchanged value: no command.
    assert not m.setData(idx, Qt.CheckState.Checked, int(Qt.ItemDataRole.CheckStateRole))
    assert stack.count() == 1


def test_main_window_band_filter_checkboxes_wired():
    project = ProjectDesign(schema_version="1.3", site_name="t",
                            created_at="2026-12-30T00:00:00",
                            floors=[_floor(_ap("a", 5, 5))])
    win = MainWindow(project=project)
    assert set(win.band_checks) == set(VALID_BANDS)
    pending = win.dispatcher.tensor_pending
    win.band_checks["2.4"].setChecked(False)
    assert win.canvas.band_visible("2.4") is False
    assert win.dispatcher.tensor_pending == pending  # no RF recompute queued
    # Full recompute renders per-band CCI and honours the filter.
    win.recalculate_button.click()
    assert set(win.canvas._cci_by_band) == set(VALID_BANDS)
