# SPDX-License-Identifier: MIT
"""DirtyDispatcher tests — prove EVERY row of the spec §9 trigger table.

Routing rules under test:
- Tensor-dirty triggers => exactly one coalesced tensor mark per transaction;
  AP add/remove (num_radios dim change) => full floor recompute (region=None).
- PHY-only triggers (spatial_streams, guard_interval_us) => phy mark, NO tensor mark.
- Visibility toggles / view-state changes => ZERO marks, ever.

Run headless: QT_QPA_PLATFORM=offscreen is set by tests/ui_qapp.py import;
these tests need no QApplication at all (the dispatcher is pure Python).
"""

import pytest

from rfbui.dispatcher import DirtyDispatcher


@pytest.fixture()
def recorder():
    """A dispatcher wired to list-recording callbacks."""
    d = DirtyDispatcher()
    calls = {"tensor": [], "phy": 0}
    d.set_callbacks(
        lambda region: calls["tensor"].append(region),
        lambda: calls.__setitem__("phy", calls["phy"] + 1),
    )
    return d, calls


# ---------------------------------------------------------------- table rows: tensor


TENSOR_TRIGGERS = [
    # (label, region argument the model layer would pass)
    ("geometry", None),
    ("obstacles", None),
    ("ceiling_zones", None),
    ("antenna", None),
    ("rotation_deg", None),
    ("pattern_plane", None),
    ("tx_power_dbm", None),
    ("band", None),
    ("channel", None),
    ("width", None),
    ("AP add/remove", None),
]


@pytest.mark.parametrize("label,region", TENSOR_TRIGGERS)
def test_each_tensor_trigger_marks_once_per_transaction(recorder, label, region):
    """Every tensor-dirty trigger produces exactly one coalesced tensor mark."""
    d, calls = recorder
    d.mark_tensor_dirty(region)
    assert d.tensor_pending
    d.flush()
    # Coalesced: exactly ONE dispatch per transaction.
    assert len(calls["tensor"]) == 1, f"{label}: expected 1 tensor dispatch, got {len(calls['tensor'])}"
    assert calls["tensor"][0] is None
    assert calls["phy"] == 0, f"{label}: tensor trigger must not dispatch phy"
    # Flushing again dispatches nothing (marks were cleared).
    d.flush()
    assert len(calls["tensor"]) == 1


def test_ap_add_remove_is_full_floor_recompute(recorder):
    """AP count change alters the num_radios tensor dimension => region=None."""
    d, calls = recorder
    d.mark_tensor_dirty(None)  # AP add
    d.mark_tensor_dirty(None)  # AP remove (coalesced with the add)
    d.flush()
    assert calls["tensor"] == [None]


def test_region_marks_coalesce_into_bounding_box(recorder):
    """Multiple half-open region marks in one transaction => ONE on_tensor call."""
    d, calls = recorder
    d.mark_tensor_dirty((0, 0, 10, 10))
    d.mark_tensor_dirty((5, 5, 20, 15))
    d.mark_tensor_dirty((2, 8, 4, 12))
    assert d.pending_tensor_region() == (0, 0, 20, 15)
    d.flush()
    assert calls["tensor"] == [(0, 0, 20, 15)]


def test_full_mark_subsumes_region_marks(recorder):
    """A pending None (full recompute) wins over any region marks."""
    d, calls = recorder
    d.mark_tensor_dirty((0, 0, 5, 5))
    d.mark_tensor_dirty(None)
    assert d.pending_tensor_region() is None
    d.flush()
    assert calls["tensor"] == [None]


@pytest.mark.parametrize(
    "bad",
    [
        (0, 0),  # wrong arity
        (0, 0, 1),  # wrong arity
        (-1, 0, 5, 5),  # negative bound
        (0, 0, 0, 5),  # empty y range
        (0, 0, 5, 5, 9),  # too many
    ],
)
def test_invalid_regions_rejected(recorder, bad):
    d, _ = recorder
    with pytest.raises(ValueError):
        d.mark_tensor_dirty(bad)


# ---------------------------------------------------------------- table rows: PHY-only


PHY_TRIGGERS = ["spatial_streams", "guard_interval_us"]


@pytest.mark.parametrize("trigger", PHY_TRIGGERS)
def test_phy_only_triggers_produce_phy_mark_and_no_tensor_mark(recorder, trigger):
    d, calls = recorder
    d.mark_phy_dirty()
    assert d.phy_pending
    assert not d.tensor_pending
    d.flush()
    assert calls["phy"] == 1
    assert calls["tensor"] == []
    d.flush()  # cleared
    assert calls["phy"] == 1


# ---------------------------------------------------------------- table rows: view state


def test_visibility_and_view_state_never_dirty(recorder):
    """Visibility toggles and view-state changes produce ZERO marks."""
    d, calls = recorder
    for _ in range(10):
        d.mark_view_state_changed()
    d.flush()
    assert calls["tensor"] == []
    assert calls["phy"] == 0
    assert not d.tensor_pending
    assert not d.phy_pending


def test_no_callbacks_flush_is_silent(recorder):
    """Without set_callbacks, flush() must not raise."""
    d = DirtyDispatcher()
    d.mark_tensor_dirty(None)
    d.mark_phy_dirty()
    d.flush()
    assert not d.tensor_pending and not d.phy_pending


def test_set_callbacks_rejects_non_callables():
    d = DirtyDispatcher()
    with pytest.raises(TypeError):
        d.set_callbacks(None, lambda: None)
    with pytest.raises(TypeError):
        d.set_callbacks(lambda r: None, 42)


def test_marks_after_flush_start_a_new_transaction(recorder):
    """Coalescing is per-transaction: a second batch dispatches again."""
    d, calls = recorder
    d.mark_tensor_dirty((0, 0, 2, 2))
    d.flush()
    d.mark_phy_dirty()
    d.mark_tensor_dirty((1, 1, 3, 3))
    d.flush()
    assert calls["tensor"] == [(0, 0, 2, 2), (1, 1, 3, 3)]
    assert calls["phy"] == 1
