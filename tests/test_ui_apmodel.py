"""APTableModel tests (RFBench M2): spec §8 fields, §9 dirty routing, zone-lock
read-only mounting height, channel catalog authority, and bulk-edit-as-one-undo-step.

Runs headless (QT_QPA_PLATFORM=offscreen). NOTE ON IMPORTS: this module must
NOT import PyQt6 (or tests.ui_qapp / rfbui.apmodel) at module level. pytest
imports every test module during COLLECTION, and the engine wave-1/2 tests
assert ``"PyQt6" not in sys.modules`` in the same process; a collection-time
Qt import would fail those assertions. Qt symbols are therefore bound lazily
by the autouse ``_qt_symbols`` fixture at test RUN time (test_ui_* files sort
after all engine test files, so engine assertions still see a Qt-free
sys.modules). The ``qapp`` fixture below mirrors tests/ui_qapp.py for the
same reason (that module is orchestrator-owned and read-only).
"""

import copy
import os
from dataclasses import fields as dc_fields

import pytest

from rfbengine.floor import (
    APRecord,
    Calibration,
    CeilingZone,
    FloorDesign,
    ViewState,
)
from rfbui.dispatcher import DirtyDispatcher

# Qt-dependent names are bound at test RUN time by the autouse fixture below,
# never at import/collection time (see module docstring).
Qt = None
QUndoStack = None
COLUMNS = None
APTableModel = None


@pytest.fixture(autouse=True)
def _qt_symbols():
    """Bind Qt + apmodel names into this module's globals at runtime.

    Mirrors tests/ui_qapp.py's offscreen bootstrap without importing it at
    collection time (a module-level ``from tests.ui_qapp import qapp`` would
    pull PyQt6 into sys.modules during collection and fail the engine
    wave-1/2 "PyQt6 not in sys.modules" assertions in the same process).
    """
    global Qt, QUndoStack, COLUMNS, APTableModel
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import Qt as _Qt
    from PyQt6.QtGui import QUndoStack as _QS
    from PyQt6.QtWidgets import QApplication
    from rfbui.apmodel import COLUMNS as _C, APTableModel as _M

    QApplication.instance() or QApplication([])
    Qt, QUndoStack, COLUMNS, APTableModel = _Qt, _QS, _C, _M
    yield

OMNI = "omni_dipole_2dbi"  # real id from data/antennas.json


def make_ap(ap_id="ap-1", **overrides):
    fields = dict(
        id=ap_id,
        name=f"AP {ap_id}",
        enabled=True,
        x_ft=5.0,
        y_ft=5.0,
        mounting_height_ft=9.0,
        rotation_deg=0.0,
        pattern_plane="azimuth",
        antenna_id=OMNI,
        band="5",
        channel=36,
        width_mhz=20,
        tx_power_dbm=20.0,
        spatial_streams=2,
        guard_interval_us=800,
        est_phy_mbps=0.0,
        channel_source="manual",
    )
    fields.update(overrides)
    return APRecord(**fields)


ZONE = CeilingZone(id="cz-1", polygon_ft=[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
                   ceiling_height_ft=12.0, z_order=0)


def make_floor(aps, **overrides):
    fields = dict(
        floor_id="floor_1",
        name="Main floor",
        calibration=Calibration(width_px=400, height_px=300, feet_per_pixel=0.25,
                                image_sha256="a" * 64, origin_anchor_ft=None),
        walls=[],
        obstacles=[],
        ceiling_zones=[ZONE],
        aps=aps,
        view_state=ViewState(),
        default_ceiling_height_ft=10.0,
    )
    fields.update(overrides)
    return FloorDesign(**fields)


@pytest.fixture()
def harness():
    """(model, dispatcher, stack, recorded dispatch calls)."""
    d = DirtyDispatcher()
    calls = {"tensor": [], "phy": 0}
    d.set_callbacks(lambda r: calls["tensor"].append(r), lambda: calls.__setitem__("phy", calls["phy"] + 1))
    stack = QUndoStack()
    m = APTableModel(stack, d)
    return m, d, stack, calls


def snapshot_all(floor):
    """Full field-by-field snapshot of every AP record (for byte-identical undo)."""
    return {ap.id: {f.name: copy.deepcopy(getattr(ap, f.name)) for f in dc_fields(APRecord)}
            for ap in floor.aps}


def col(harness, name):
    return COLUMNS.index(name)


# ---------------------------------------------------------------- shape & display


def test_model_shape_and_headers(harness):
    m, d, stack, calls = harness
    floor = make_floor([make_ap("ap-1"), make_ap("ap-2")])
    m.set_floor(floor)
    assert m.rowCount() == 2
    assert m.columnCount() == len(COLUMNS)
    assert m.headerData(0, Qt.Orientation.Horizontal) == "AP ID"
    assert m.data(m.index(0, col(harness, "name"))) == "AP ap-1"
    assert m.data(m.index(0, col(harness, "est_phy_mbps"))) == "0.0"
    assert m.data(m.index(0, col(harness, "channel_source"))) == "manual"


def test_tx_power_display_modes(harness):
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap(tx_power_dbm=20.0)]))
    c = col(harness, "tx_power_dbm")
    m.tx_power_display = "w"
    assert m.data(m.index(0, c)) == "0.1 W"
    m.tx_power_display = "both"
    assert m.data(m.index(0, c)) == "20 dBm (0.1 W)"
    m.tx_power_display = "dbm"
    assert m.data(m.index(0, c)) == "20 dBm"
    with pytest.raises(ValueError):
        m.tx_power_display = "bogus"


# ---------------------------------------------------------------- §9 dirty routing


TENSOR_COLUMNS = ["x_ft", "y_ft", "mounting_height_ft", "rotation_deg", "pattern_plane",
                  "antenna_id", "band", "channel", "width_mhz", "tx_power_dbm", "enabled"]
PHY_COLUMNS = ["spatial_streams", "guard_interval_us"]


@pytest.mark.parametrize("cname", TENSOR_COLUMNS)
def test_tensor_trigger_columns_dispatch_one_coalesced_tensor_mark(harness, cname):
    """Each tensor-dirty trigger => exactly ONE coalesced tensor mark (region=None)
    per transaction, and zero phy marks."""
    m, d, stack, calls = harness
    # AP inside the zone for mounting_height edit test uses an unlocked AP.
    floor = make_floor([make_ap(x_ft=50.0, y_ft=50.0)])  # outside zone
    m.set_floor(floor)
    values = {
        "x_ft": 55.0, "y_ft": 55.0, "mounting_height_ft": 8.0, "rotation_deg": 90.0,
        "pattern_plane": "elevation", "antenna_id": "patch_90deg", "band": "5",
        "channel": 40, "width_mhz": 40, "tx_power_dbm": 25.0, "enabled": False,
    }
    ok = m.setData(m.index(0, col(harness, cname)), values[cname])
    assert ok, m.validation_errors
    assert d.tensor_pending and not d.phy_pending
    d.flush()
    assert len(calls["tensor"]) == 1
    assert calls["tensor"][0] is None  # AP edits => full floor recompute
    assert calls["phy"] == 0


@pytest.mark.parametrize("cname", PHY_COLUMNS)
def test_phy_only_trigger_columns_produce_phy_mark_no_tensor(harness, cname):
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap()]))
    values = {"spatial_streams": 4, "guard_interval_us": 1600}
    assert m.setData(m.index(0, col(harness, cname)), values[cname])
    assert d.phy_pending and not d.tensor_pending
    d.flush()
    assert calls["phy"] == 1
    assert calls["tensor"] == []


def test_name_edits_never_dirty(harness):
    """Name is a label field: zero marks, ever."""
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap()]))
    assert m.setData(m.index(0, col(harness, "name")), "Renamed")
    d.flush()
    assert calls["tensor"] == [] and calls["phy"] == 0
    assert m.data(m.index(0, col(harness, "name"))) == "Renamed"


def test_visibility_view_state_changes_produce_zero_marks(harness):
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap()]))
    for _ in range(5):
        d.mark_view_state_changed()
    d.flush()
    assert calls["tensor"] == [] and calls["phy"] == 0


def test_ap_add_remove_marks_full_recompute_region_none(harness):
    """AP add/remove changes the num_radios dimension => tensor mark region=None."""
    m, d, stack, calls = harness
    floor = make_floor([])
    m.set_floor(floor)
    assert m.rowCount() == 0
    m.add_ap(make_ap("new-1"))
    assert m.rowCount() == 1
    d.flush()
    assert calls["tensor"] == [None]
    assert m.remove_ap("new-1")
    assert m.rowCount() == 0
    d.flush()
    assert calls["tensor"] == [None, None]
    assert not m.remove_ap("missing")


# ---------------------------------------------------------------- zone lock


def test_zone_locked_mounting_height_is_read_only(harness):
    m, d, stack, calls = harness
    # AP at (5,5) is inside cz-1 => height locked to 12 ft, badge via data role.
    m.set_floor(make_floor([make_ap(x_ft=5.0, y_ft=5.0, mounting_height_ft=9.0)]))
    c = col(harness, "mounting_height_ft")
    idx = m.index(0, c)
    assert not (m.flags(idx) & Qt.ItemFlag.ItemIsEditable)
    assert m.data(idx, int(Qt.ItemDataRole.ToolTipRole)).startswith("Zone-locked")
    assert m.data(idx, int(Qt.ItemDataRole.UserRole) + 1) == "cz-1"  # badge role
    assert not m.setData(idx, 8.0)
    assert m.validation_errors and "zone-locked" in m.validation_errors[-1]
    assert d.tensor_pending is False
    # The effective height comes from the engine zone-lock rule.
    eff, zone_id = m.zone_lock(m.floor.aps[0])
    assert (eff, zone_id) == (12.0, "cz-1")


def test_unlocked_mounting_height_is_editable(harness):
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap(x_ft=50.0, y_ft=50.0)]))  # outside zone
    c = col(harness, "mounting_height_ft")
    idx = m.index(0, c)
    assert m.flags(idx) & Qt.ItemFlag.ItemIsEditable
    assert m.setData(idx, 8.5)
    assert m.floor.aps[0].mounting_height_ft == 8.5


# ---------------------------------------------------------------- channel authority


def test_invalid_width_for_band_is_rejected_with_message(harness):
    """2.4 GHz widths are catalog-limited to 20/40."""
    m, d, stack, calls = harness
    ap = make_ap(band="2.4", channel=1, width_mhz=20)
    m.set_floor(make_floor([ap]))
    assert m.setData(m.index(0, col(harness, "width_mhz")), 80) is False
    assert m.validation_errors and "not valid for band" in m.validation_errors[-1]
    assert ap.width_mhz == 20  # unchanged


def test_ambiguous_plain_channel_number_is_rejected(harness):
    """Plain-number channel id ambiguous across bands: catalog.resolve raises;
    the model surfaces that as a validation message and never guesses."""
    m, d, stack, calls = harness
    ap = make_ap(band="2.4")
    m.set_floor(make_floor([ap]))
    c = col(harness, "channel")
    assert m.setData(m.index(0, c), 1) is False  # 1 exists in bands 2.4 AND 6
    assert "ambiguous" in m.validation_errors[-1]
    assert ap.channel == 36  # unchanged (record kept its original channel)
    # Band-qualified id for the row's own band is accepted:
    ap_band_24 = make_ap(band="2.4", channel=6)
    m.set_floor(make_floor([ap_band_24]))
    assert m.setData(m.index(0, c), "2.4:6") is True
    assert ap_band_24.channel == 6
    # ...and a qualified id for a DIFFERENT band is rejected:
    assert m.setData(m.index(0, c), "5:36") is False
    assert "does not match" in m.validation_errors[-1]


def test_unknown_channel_number_is_rejected(harness):
    m, d, stack, calls = harness
    ap = make_ap(band="5")
    m.set_floor(make_floor([ap]))
    assert m.setData(m.index(0, col(harness, "channel")), 15) is False  # not a 5 GHz ch
    assert m.validation_errors
    assert ap.channel == 36


def test_band_edit_adapts_channel_to_new_band(harness):
    """Band toggle is band-aware: the channel/width are re-validated against
    the catalog for the new band (channel authority, spec §8)."""
    m, d, stack, calls = harness
    ap = make_ap(band="2.4", channel=1, width_mhz=20)
    m.set_floor(make_floor([ap]))
    # 2.4 ch 1 has no 5 GHz equivalent => channel adapts to the lowest 5 GHz ch.
    assert m.setData(m.index(0, col(harness, "band")), "5") is True
    assert ap.band == "5"
    assert ap.channel in {36, 40, 44, 48}  # catalog-adapter chose a valid 5 GHz ch
    assert m._catalog.is_valid(ap.band, ap.channel, ap.width_mhz)
    # And back to 2.4 adapts again.
    assert m.setData(m.index(0, col(harness, "band")), "2.4") is True
    assert ap.band == "2.4" and m._catalog.is_valid(ap.band, ap.channel, ap.width_mhz)
    # An invalid band name is still rejected.
    assert m.setData(m.index(0, col(harness, "band")), "9") is False
    assert m.validation_errors


def test_read_only_columns_reject_edits(harness):
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap()]))
    for cname in ("id", "est_phy_mbps", "channel_source"):
        c = col(harness, cname)
        assert not (m.flags(m.index(0, c)) & Qt.ItemFlag.ItemIsEditable)
        assert m.setData(m.index(0, c), "x") is False


# ---------------------------------------------------------------- bulk edit


def test_bulk_edit_of_10_aps_is_one_undo_step_and_restores_byte_identically(harness):
    m, d, stack, calls = harness
    aps = [make_ap(f"ap-{i}", x_ft=50.0 + i, y_ft=50.0, tx_power_dbm=20.0,
                   rotation_deg=0.0, spatial_streams=2, guard_interval_us=800)
           for i in range(10)]
    floor = make_floor(aps)
    m.set_floor(floor)
    before = snapshot_all(floor)

    ops = [
        {"op": "height", "value_ft": 11.0},
        {"op": "rotation", "value_deg": 45.0},
        {"op": "pattern_plane", "value": "elevation"},
        {"op": "antenna", "value": "yagi_30deg"},
        {"op": "tx_power", "delta_dbm": -3.0},
        {"op": "width", "value_mhz": 40},
        {"op": "nss", "value": 3},
        {"op": "gi", "value": 400},
        {"op": "channel", "value": 40},
    ]
    m.bulk_edit(ops)
    assert stack.count() == 1, "bulk_edit must push exactly ONE QUndoCommand"
    after = snapshot_all(floor)
    for ap_id, snap in before.items():
        now = after[ap_id]
        assert now["tx_power_dbm"] == pytest.approx(17.0)
        assert now["rotation_deg"] == 45.0
        assert now["pattern_plane"] == "elevation"
        assert now["antenna_id"] == "yagi_30deg"
        assert now["width_mhz"] == 40
        assert now["spatial_streams"] == 3
        assert now["guard_interval_us"] == 400
        assert now["channel"] == 40
        assert now["mounting_height_ft"] == 11.0
    # Ctrl+Z restores ALL fields byte-identically.
    stack.undo()
    assert snapshot_all(floor) == before
    # Redo re-applies exactly.
    stack.redo()
    assert snapshot_all(floor) == after
    # Dirty routing: tensor ops coalesced to one mark, phy ops to one mark.
    d.flush()
    assert len(calls["tensor"]) == 1 and calls["tensor"][0] is None
    assert calls["phy"] == 1


def test_bulk_height_respects_zone_locks_with_accurate_skip_count(harness):
    m, d, stack, calls = harness
    # 4 APs inside the zone (locked), 6 outside.
    aps = [make_ap(f"in-{i}", x_ft=5.0 + i, y_ft=5.0) for i in range(4)] + \
          [make_ap(f"out-{i}", x_ft=60.0 + i, y_ft=60.0) for i in range(6)]
    floor = make_floor(aps)
    m.set_floor(floor)
    m.bulk_edit([{"op": "height", "value_ft": 11.0}])
    report = m.last_bulk_report
    assert report["skipped"].get("height") == 4, report
    for ap in floor.aps:
        if ap.id.startswith("in-"):
            assert ap.mounting_height_ft == 9.0  # locked, untouched
        else:
            assert ap.mounting_height_ft == 11.0
    stack.undo()
    for ap in floor.aps:
        assert ap.mounting_height_ft == 9.0


def test_bulk_channel_edit_never_reassigns_locked_aps(harness):
    m, d, stack, calls = harness
    aps = [make_ap(f"free-{i}", x_ft=60.0, y_ft=60.0) for i in range(3)] + \
          [make_ap(f"locked-{i}", x_ft=61.0, y_ft=61.0, channel_source="locked") for i in range(2)]
    floor = make_floor(aps)
    m.set_floor(floor)
    before_locked = {ap.id: ap.channel for ap in floor.aps if ap.channel_source == "locked"}
    m.bulk_edit([{"op": "channel", "value": 44}])
    for ap in floor.aps:
        if ap.channel_source == "locked":
            assert ap.channel == before_locked[ap.id]
        else:
            assert ap.channel == 44
    assert m.last_bulk_report["skipped"].get("channel") == 2
    stack.undo()
    for ap in floor.aps:
        if ap.channel_source == "locked":
            assert ap.channel == before_locked[ap.id]
        else:
            assert ap.channel == 36


def test_bulk_invalid_ops_are_skipped_not_fatal(harness):
    m, d, stack, calls = harness
    aps = [make_ap(f"ap-{i}", x_ft=60.0, y_ft=60.0) for i in range(3)]
    floor = make_floor(aps)
    m.set_floor(floor)
    m.bulk_edit([
        {"op": "tx_power", "value_dbm": 999.0},   # out of sane bounds => skipped
        {"op": "width", "value_mhz": 80},          # invalid on band 5? 80 IS valid on 5 GHz
        {"op": "gi", "value": 1234},               # not in enum => skipped
        {"op": "rotation", "value_deg": 400.0},    # out of range => skipped
    ])
    skipped = m.last_bulk_report["skipped"]
    assert skipped.get("tx_power") == 3
    assert skipped.get("gi") == 3
    assert skipped.get("rotation") == 3
    assert "width" not in skipped  # 80 MHz is valid on band 5
    for ap in floor.aps:
        assert ap.width_mhz == 80
        assert ap.tx_power_dbm == 20.0
    stack.undo()
    for ap in floor.aps:
        assert ap.width_mhz == 20


def test_bulk_rejects_unknown_op(harness):
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap()]))
    with pytest.raises(ValueError):
        m.bulk_edit([{"op": "launch_missiles"}])


def test_bulk_phy_ops_refresh_est_phy_when_snr_provider_installed(harness):
    m, d, stack, calls = harness
    from rfbengine.metrics import estimate_phy_mbps
    m.set_snr_provider(lambda ap: 30.0)
    ap = make_ap(x_ft=60.0, y_ft=60.0)
    m.set_floor(make_floor([ap]))
    m.bulk_edit([{"op": "nss", "value": 4}, {"op": "gi", "value": 400}])
    expected = estimate_phy_mbps(ap.band, ap.width_mhz, 4, 400, 30.0)
    assert ap.est_phy_mbps == pytest.approx(expected)
    stack.undo()
    assert ap.est_phy_mbps == pytest.approx(estimate_phy_mbps(ap.band, ap.width_mhz, 2, 800, 30.0))


def test_set_floor_reset(harness):
    m, d, stack, calls = harness
    m.set_floor(make_floor([make_ap("a")]))
    assert m.rowCount() == 1
    m.set_floor(make_floor([]))
    assert m.rowCount() == 0
    m.set_floor(None)
    assert m.rowCount() == 0
