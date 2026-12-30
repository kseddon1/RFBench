# SPDX-License-Identifier: MIT
"""AP management table model (RFBench M2, spec §8/§9).

``APTableModel`` is a ``QAbstractTableModel`` with one row per AP. Cell edits
route through the :class:`~rfbui.dispatcher.DirtyDispatcher` exactly per the
spec §9 trigger table:

- **Tensor-dirty** (full-floor recompute, ``region=None`` from the model, since
  an AP radio slice spans the whole grid): ``enabled`` (num_radios dimension
  change), ``x_ft``/``y_ft`` (geometry), ``mounting_height_ft`` (geometry, when
  not zone-locked), ``rotation_deg``, ``pattern_plane``, ``tx_power_dbm``.
- **PHY-only dirty**: ``spatial_streams``, ``guard_interval_us`` — no RF
  recompute; only ``est_phy_mbps`` estimates are refreshed (when an SNR
  provider is supplied).
- **Never dirty**: ``name`` (label only). Visibility/view-state changes are not
  model edits at all (see ``DirtyDispatcher.mark_view_state_changed``).

Per-band radio config (``antenna_id`` / band / ``channel`` / ``width_mhz``) is
NOT edited here: it lives in ``APRecord.bands[band]`` and is edited per-band in
the canvas AP properties dialog (rfbui.canvas._APPropsDialog / _BandRadio
Controls), which routes through the dispatcher itself.

``bulk_edit(ops)`` applies a batch as ONE ``QUndoCommand``: heights respect
zone locks (skips counted), and undo restores the prior state byte-identically.
Per-band radio ops (antenna / band / width / channel) are not bulk-editable in
this model.
"""

from __future__ import annotations

import copy
from dataclasses import fields as dc_fields
from typing import Any, Callable, Optional

from PyQt6.QtCore import QModelIndex, QAbstractTableModel, Qt, pyqtSignal
from PyQt6.QtGui import QUndoCommand, QUndoStack

from rfbengine.floor import (
    TX_POWER_DBM_MAX,
    TX_POWER_DBM_MIN,
    VALID_BANDS,
    VALID_GUARD_INTERVALS_US,
    APRecord,
    FloorDesign,
    effective_mounting_height,
)
from rfbengine.metrics import estimate_phy_mbps

from rfbui.dispatcher import DirtyDispatcher

__all__ = ["APTableModel", "BULK_OP_NAMES", "BAND_COLUMNS"]

#: Column order (spec §8 core fields). Index constants below refer to these.
#:
#: Per-band radio config (antenna_id / band / channel / width_mhz) lives in
#: ``APRecord.bands[band]`` and is edited per-band in the canvas AP properties
#: dialog (rfbui.canvas._APPropsDialog / _BandRadioControls), not as table
#: columns. This model exposes AP-level fields plus one user-checkable
#: on/off column per band (``band_2.4`` / ``band_5`` / ``band_6``) toggling
#: ``APRecord.bands[band].enabled`` — undoable, tensor-dirty.
BAND_COLUMNS: dict[str, str] = {f"band_{b}": b for b in VALID_BANDS}

COLUMNS: tuple[str, ...] = (
    "id",
    "name",
    "enabled",
    *BAND_COLUMNS,
    "x_ft",
    "y_ft",
    "mounting_height_ft",
    "rotation_deg",
    "pattern_plane",
    "tx_power_dbm",
    "spatial_streams",
    "guard_interval_us",
    "est_phy_mbps",
    "channel_source",
)

_COL = {name: i for i, name in enumerate(COLUMNS)}

_HEADERS: tuple[str, ...] = (
    "AP ID",
    "Name",
    "Enabled",
    *(f"{b} GHz" for b in VALID_BANDS),
    "X (ft)",
    "Y (ft)",
    "Mount H (ft)",
    "Rotation (deg)",
    "Pattern Plane",
    "Tx Power",
    "NSS",
    "GI (us)",
    "Est PHY (Mb/s)",
    "Channel Source",
)

#: Bulk op kinds accepted by :meth:`APTableModel.bulk_edit`.
#: Per-band radio ops (antenna / band / width / channel) are NOT bulk-editable
#: here — they live in the canvas AP properties dialog — so they are absent.
BULK_OP_NAMES: tuple[str, ...] = (
    "height",
    "rotation",
    "pattern_plane",
    "tx_power",
    "nss",
    "gi",
)

#: Columns whose edits are PHY-only dirty (spec §9 row 2).
_PHY_COLUMNS = frozenset({"spatial_streams", "guard_interval_us"})
#: Columns that never dirty anything (label-only).
_NEVER_DIRTY_COLUMNS = frozenset({"name"})
#: Read-only columns (no editor).
_READ_ONLY_COLUMNS = frozenset({"id", "est_phy_mbps", "channel_source"})

_PATTERN_PLANES = ("azimuth", "elevation")


def _as_float(value: Any) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _as_checked(value: Any) -> bool:
    """CheckStateRole values arrive as Qt.CheckState, its int value, or bool."""
    if isinstance(value, Qt.CheckState):
        return value == Qt.CheckState.Checked
    if isinstance(value, bool):
        return value
    try:
        return int(value) == Qt.CheckState.Checked.value
    except (TypeError, ValueError):
        return bool(value)


def _as_int(value: Any) -> Optional[int]:
    f = _as_float(value)
    if f is None or f != int(f):
        return None
    return int(f)


class APTableModel(QAbstractTableModel):
    """One row per AP; cell edits route through the dirty dispatcher (spec §9)."""

    #: Emitted with a human-readable message whenever an edit is rejected.
    validation_error = pyqtSignal(str)

    def __init__(self, stack: QUndoStack, dispatcher: DirtyDispatcher) -> None:
        super().__init__(parent=None)
        self._stack = stack
        self._dispatcher = dispatcher
        self._floor: Optional[FloorDesign] = None
        #: Validation messages from rejected edits (also emitted as a signal).
        self.validation_errors: list[str] = []
        #: Tx power display policy: "dbm" | "w" | "both" (spec §8 unit policy).
        self._tx_display = "dbm"
        #: Optional ``APRecord -> snr_db`` provider used to refresh
        #: ``est_phy_mbps`` on PHY-only edits. Without it, estimates are left
        #: untouched (we never fabricate an SNR).
        self._snr_provider: Optional[Callable[[APRecord], float]] = None
        #: Last bulk-edit report: {"ap_count": int, "skipped": {op: int}}.
        self.last_bulk_report: dict[str, Any] = {}

    # ------------------------------------------------------------------ floor

    def set_floor(self, floor: Optional[FloorDesign]) -> None:
        """Bind the model to a floor (resets all rows). Never dirty-triggers:
        loading a floor is not an edit."""
        self.beginResetModel()
        self._floor = floor
        self.endResetModel()

    @property
    def floor(self) -> Optional[FloorDesign]:
        return self._floor

    def set_snr_provider(self, provider: Optional[Callable[[APRecord], float]]) -> None:
        """Install/clear an ``APRecord -> snr_db`` provider for PHY estimates."""
        self._snr_provider = provider

    @property
    def tx_power_display(self) -> str:
        return self._tx_display

    @tx_power_display.setter
    def tx_power_display(self, mode: str) -> None:
        if mode not in ("dbm", "w", "both"):
            raise ValueError(f"tx_power_display must be 'dbm'|'w'|'both', got {mode!r}")
        self._tx_display = mode
        idx = _COL["tx_power_dbm"]
        if self._floor is not None and self._floor.aps:
            top = self.index(0, idx)
            bottom = self.index(self.rowCount() - 1, idx)
            self.dataChanged.emit(top, bottom, [int(Qt.ItemDataRole.DisplayRole)])

    # ------------------------------------------------------------------ Qt model API

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid() or self._floor is None:
            return 0
        return len(self._floor.aps)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = int(Qt.ItemDataRole.DisplayRole)):
        if orientation == Qt.Orientation.Horizontal and role == int(Qt.ItemDataRole.DisplayRole):
            return _HEADERS[section]
        return None

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)):
        if not index.isValid():
            return None
        col = COLUMNS[index.column()]
        ap = self._floor.aps[index.row()] if self._floor is not None else None
        if ap is None:
            return None

        if col in BAND_COLUMNS:
            bc = ap.bands[BAND_COLUMNS[col]]
            if role == int(Qt.ItemDataRole.CheckStateRole):
                return Qt.CheckState.Checked if bc.enabled else Qt.CheckState.Unchecked
            if role == int(Qt.ItemDataRole.EditRole):
                return bool(bc.enabled)
            if role == int(Qt.ItemDataRole.ToolTipRole):
                state = "on" if bc.enabled else "off"
                return (f"{BAND_COLUMNS[col]} GHz radio {state}: ch {bc.channel}, "
                        f"{bc.width_mhz} MHz, antenna {bc.antenna_id or 'isotropic'}")
            if role == int(Qt.ItemDataRole.DisplayRole):
                return f"ch {bc.channel}" if bc.enabled else ""
            return None

        if role in (int(Qt.ItemDataRole.DisplayRole), int(Qt.ItemDataRole.EditRole), int(Qt.ItemDataRole.ToolTipRole)):
            if col == "tx_power_dbm":
                if role == int(Qt.ItemDataRole.DisplayRole):
                    return self._format_tx_power(ap.tx_power_dbm)
                return ap.tx_power_dbm  # EditRole: canonical dBm
            if col == "enabled":
                if role == int(Qt.ItemDataRole.DisplayRole):
                    return "yes" if ap.enabled else "no"
                return bool(ap.enabled)
            if col == "mounting_height_ft":
                if role == int(Qt.ItemDataRole.DisplayRole):
                    eff, zone_id = self.zone_lock(ap)
                    if zone_id is not None:
                        return f"{ap.mounting_height_ft:g} (locked: {zone_id})"
                    return ap.mounting_height_ft
                if role == int(Qt.ItemDataRole.ToolTipRole):
                    eff, zone_id = self.zone_lock(ap)
                    if zone_id is not None:
                        return f"Zone-locked to ceiling zone {zone_id!r} ({eff:g} ft)"
                    return "Mounting height is editable (outside all ceiling zones)"
                return ap.mounting_height_ft
            if role == int(Qt.ItemDataRole.DisplayRole):
                value = getattr(ap, col)
                return value if isinstance(value, str) else str(value)
            return getattr(ap, col)

        if role == int(Qt.ItemDataRole.CheckStateRole) and col == "enabled":
            return Qt.CheckState.Checked if ap.enabled else Qt.CheckState.Unchecked
        if role == int(Qt.ItemDataRole.UserRole) + 1 and col == "mounting_height_ft":
            # Badge data role: zone id when zone-locked, else None.
            _, zone_id = self.zone_lock(ap)
            return zone_id
        return None

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        base = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        col = COLUMNS[index.column()]
        if col in _READ_ONLY_COLUMNS:
            return base
        if col in BAND_COLUMNS:
            return base | Qt.ItemFlag.ItemIsUserCheckable
        if col == "mounting_height_ft":
            ap = self._floor.aps[index.row()]
            _, zone_id = self.zone_lock(ap)
            if zone_id is not None:
                return base  # zone-locked => read-only
        return base | Qt.ItemFlag.ItemIsEditable

    def setData(self, index: QModelIndex, value: Any, role: int = int(Qt.ItemDataRole.EditRole)) -> bool:
        if not index.isValid() or self._floor is None:
            return False
        col = COLUMNS[index.column()]
        if col in BAND_COLUMNS and role in (int(Qt.ItemDataRole.CheckStateRole),
                                            int(Qt.ItemDataRole.EditRole)):
            ap = self._floor.aps[index.row()]
            return self.set_band_enabled(ap, BAND_COLUMNS[col], _as_checked(value))
        if role != int(Qt.ItemDataRole.EditRole):
            return False
        if col in _READ_ONLY_COLUMNS:
            self._reject(f"{col} is read-only")
            return False
        ap = self._floor.aps[index.row()]

        ok = self._apply_cell_edit(ap, col, value)
        if not ok:
            return False

        # ---- dirty routing (spec §9) ----
        if col in _NEVER_DIRTY_COLUMNS:
            pass  # name: never dirty
        elif col in _PHY_COLUMNS:
            self._dispatcher.mark_phy_dirty()
            self._refresh_phy_estimate(ap)
        else:
            # Tensor-dirty triggers. AP add/remove (and enabled toggles) change
            # the num_radios dimension => full floor recompute (region=None).
            self._dispatcher.mark_tensor_dirty(None)

        top = self.index(index.row(), 0)
        bottom = self.index(index.row(), len(COLUMNS) - 1)
        self.dataChanged.emit(top, bottom, [int(Qt.ItemDataRole.DisplayRole), int(Qt.ItemDataRole.EditRole)])
        return True

    # ------------------------------------------------------------------ per-band on/off

    def set_band_enabled(self, ap: APRecord, band: str, enabled: bool) -> bool:
        """Turn one band radio of ``ap`` on/off as an undoable command.

        Changes the num_radios dimension => tensor-dirty, full recompute.
        Returns False (no command pushed) when the value is unchanged.
        """
        if band not in VALID_BANDS:
            self._reject(f"unknown band {band!r}; expected one of {VALID_BANDS}")
            return False
        if bool(ap.bands[band].enabled) == bool(enabled):
            return False
        self._stack.push(_BandToggleCommand(self, ap, band, bool(enabled)))
        return True

    def _band_toggled(self, ap: APRecord) -> None:
        """Post-apply hook for :class:`_BandToggleCommand` (redo and undo)."""
        self._dispatcher.mark_tensor_dirty(None)
        self._refresh_phy_estimate(ap)  # primary band may have changed
        if self._floor is None or ap not in self._floor.aps:
            return
        row = self._floor.aps.index(ap)
        self.dataChanged.emit(
            self.index(row, 0), self.index(row, len(COLUMNS) - 1),
            [int(Qt.ItemDataRole.DisplayRole), int(Qt.ItemDataRole.CheckStateRole)])

    # ------------------------------------------------------------------ AP add/remove

    def add_ap(self, ap: APRecord) -> int:
        """Append an AP row. Changes num_radios => tensor-dirty region=None."""
        if self._floor is None:
            raise ValueError("no floor set")
        row = len(self._floor.aps)
        self.beginInsertRows(QModelIndex(), row, row)
        self._floor.aps.append(ap)
        self.endInsertRows()
        self._dispatcher.mark_tensor_dirty(None)
        return row

    def remove_ap(self, ap_id: str) -> bool:
        """Remove the AP with ``ap_id``. Changes num_radios => region=None."""
        if self._floor is None:
            return False
        for row, ap in enumerate(self._floor.aps):
            if ap.id == ap_id:
                self.beginRemoveRows(QModelIndex(), row, row)
                del self._floor.aps[row]
                self.endRemoveRows()
                self._dispatcher.mark_tensor_dirty(None)
                return True
        return False

    # ------------------------------------------------------------------ cell edit routing

    def _apply_cell_edit(self, ap: APRecord, col: str, value: Any) -> bool:
        """Validate + mutate one field. Rejections emit ``validation_error``."""
        if col == "name":
            if not isinstance(value, str) or not value.strip():
                self._reject("name must be a non-empty string")
                return False
            ap.name = value
            return True

        if col == "enabled":
            ap.enabled = bool(value)
            return True

        if col in ("x_ft", "y_ft"):
            f = _as_float(value)
            if f is None or f < 0:
                self._reject(f"{col} must be a non-negative number, got {value!r}")
                return False
            setattr(ap, col, f)
            return True

        if col == "mounting_height_ft":
            f = _as_float(value)
            if f is None or f <= 0:
                self._reject(f"mounting_height_ft must be a positive number, got {value!r}")
                return False
            _, zone_id = self.zone_lock(ap)
            if zone_id is not None:
                self._reject(
                    f"AP {ap.id!r} mounting height is zone-locked by ceiling zone "
                    f"{zone_id!r}; edit the zone or move the AP out of it"
                )
                return False
            ap.mounting_height_ft = f
            return True

        if col == "rotation_deg":
            f = _as_float(value)
            if f is None or not (0.0 <= f <= 359.0):
                self._reject(f"rotation_deg must be within 0..359, got {value!r}")
                return False
            ap.rotation_deg = f
            return True

        if col == "pattern_plane":
            v = str(value).strip().lower()
            if v not in _PATTERN_PLANES:
                self._reject(f"pattern_plane must be one of {_PATTERN_PLANES}, got {value!r}")
                return False
            ap.pattern_plane = v
            return True

        if col == "tx_power_dbm":
            f = _as_float(value)
            if f is None or not (TX_POWER_DBM_MIN <= f <= TX_POWER_DBM_MAX):
                self._reject(
                    f"tx_power_dbm must be within [{TX_POWER_DBM_MIN}, {TX_POWER_DBM_MAX}], got {value!r}"
                )
                return False
            ap.tx_power_dbm = f
            return True

        if col == "spatial_streams":
            n = _as_int(value)
            if n is None or not (1 <= n <= 8):
                self._reject(f"spatial_streams must be an integer within 1..8, got {value!r}")
                return False
            ap.spatial_streams = n
            return True

        if col == "guard_interval_us":
            n = _as_int(value)
            if n is None or n not in VALID_GUARD_INTERVALS_US:
                self._reject(f"guard_interval_us must be one of {VALID_GUARD_INTERVALS_US}, got {value!r}")
                return False
            ap.guard_interval_us = n
            return True

        self._reject(f"unknown column {col!r}")
        return False

    def _primary_band(self, ap: APRecord) -> Optional[str]:
        """First enabled band of ``ap``, else ``None`` when no radio is active.

        ``est_phy_mbps`` is a single AP-level number, so the PHY estimate is
        computed against the first enabled band's channel/width.
        """
        for b in VALID_BANDS:
            if ap.bands[b].enabled:
                return b
        return None

    def _refresh_phy_estimate(self, ap: APRecord) -> None:
        """Recompute ``est_phy_mbps`` after a PHY-only edit, IF an SNR provider
        is installed. We never fabricate an SNR, so without one the stored
        estimate is left untouched (the RF recompute owner refreshes it later).

        Uses the first enabled band's channel/width since ``est_phy_mbps`` is
        AP-level (shared across bands) rather than per-band.
        """
        if self._snr_provider is None:
            return
        band = self._primary_band(ap)
        if band is None:
            return
        bc = ap.bands[band]
        snr = float(self._snr_provider(ap))
        ap.est_phy_mbps = estimate_phy_mbps(
            band, bc.width_mhz, ap.spatial_streams, ap.guard_interval_us, snr
        )

    # ------------------------------------------------------------------ zone lock

    def zone_lock(self, ap: APRecord) -> tuple[float, Optional[str]]:
        """``(effective_height_ft, zone_id_or_None)`` via the engine zone-lock rule."""
        if self._floor is None:
            return (ap.mounting_height_ft, None)
        return effective_mounting_height(ap, self._floor.ceiling_zones, self._floor.default_ceiling_height_ft)

    def _format_tx_power(self, dbm: float) -> str:
        if self._tx_display == "dbm":
            return f"{dbm:g} dBm"
        if self._tx_display == "w":
            return f"{10 ** ((dbm - 30) / 10):g} W"
        return f"{dbm:g} dBm ({10 ** ((dbm - 30) / 10):g} W)"

    def _reject(self, message: str) -> None:
        self.validation_errors.append(message)
        self.validation_error.emit(message)

    # ------------------------------------------------------------------ bulk edit

    def bulk_edit(self, ops: list) -> None:
        """Apply a batch of edits as ONE undoable command (spec §8).

        Each op is a dict ``{"op": name, ...}`` optionally scoped with
        ``"ap_ids": [...]``. Supported ops: ``height`` (respects zone locks,
        skips counted), ``rotation``, ``pattern_plane``, ``antenna``,
        ``tx_power`` (``value_dbm`` absolute or ``delta_dbm``), ``band``,
        ``width``, ``nss``, ``gi``, ``channel`` (skips ``channel_source ==
        "locked"`` APs, counted). Invalid values for an individual AP are skipped
        and counted rather than aborting the batch.
        """
        if self._floor is None:
            raise ValueError("no floor set")
        command = _BulkEditCommand(self, ops)
        self._stack.push(command)

    # ------------------------------------------------------------------ internals for the command

    def _aps_for_op(self, op: dict) -> list[APRecord]:
        ids = op.get("ap_ids")
        if ids is None:
            return list(self._floor.aps)
        idset = set(ids)
        return [ap for ap in self._floor.aps if ap.id in idset]

    def _snapshot(self, aps: list[APRecord]) -> dict[str, APRecord]:
        return {ap.id: copy.deepcopy(ap) for ap in aps}

    def _restore(self, snapshot: dict[str, APRecord]) -> None:
        """Restore AP records byte-identically (field-for-field, in place)."""
        by_id = {ap.id: ap for ap in self._floor.aps}
        for ap_id, saved in snapshot.items():
            live = by_id.get(ap_id)
            if live is None:
                continue
            for f in dc_fields(APRecord):
                setattr(live, f.name, copy.deepcopy(getattr(saved, f.name)))

    def _record_dispatch(self, tensor: bool, phy: bool) -> None:
        if tensor:
            self._dispatcher.mark_tensor_dirty(None)
        if phy:
            self._dispatcher.mark_phy_dirty()

    def _refresh_all_phy(self) -> None:
        for ap in self._floor.aps:
            self._refresh_phy_estimate(ap)


class _BulkEditCommand(QUndoCommand):
    """One QUndoCommand for a whole bulk-edit batch (spec §8).

    Before/after snapshots are taken per affected AP, so undo restores the prior
    state byte-identically and redo re-applies the exact after-state (this also
    makes delta tx_power ops idempotent across undo/redo cycles).
    """

    _TENSOR_OPS = frozenset({"height", "rotation", "pattern_plane", "tx_power"})
    _PHY_OPS = frozenset({"nss", "gi"})

    def __init__(self, model: APTableModel, ops: list) -> None:
        super().__init__("Bulk edit")
        self._model = model
        self._ops = copy.deepcopy(ops)
        self._before: dict[str, APRecord] = {}
        self._after: dict[str, APRecord] = {}
        self._skipped: dict[str, int] = {}
        self._ap_count = 0
        self._validate_ops()
        self._apply_and_record()
        self._describe()

    # ---- validation & application ----

    def _validate_ops(self) -> None:
        for op in self._ops:
            if not isinstance(op, dict) or "op" not in op:
                raise ValueError(f"bulk op must be a dict with an 'op' key, got {op!r}")
            if op["op"] not in BULK_OP_NAMES:
                raise ValueError(f"unknown bulk op {op['op']!r}; expected one of {BULK_OP_NAMES}")

    def _apply_and_record(self) -> None:
        model = self._model
        floor = model.floor
        tensor = False
        phy = False

        for op in self._ops:
            kind = op["op"]
            targets = model._aps_for_op(op)
            for ap in targets:
                if ap.id not in self._before:
                    self._before[ap.id] = copy.deepcopy(ap)
                live = next(a for a in floor.aps if a.id == ap.id)
                changed = self._apply_one(live, kind, op)
                if changed and kind in self._TENSOR_OPS:
                    tensor = True
                if changed and kind in self._PHY_OPS:
                    phy = True

        self._after = {ap_id: copy.deepcopy(ap) for ap_id, ap in
                       ((ap_id, next(a for a in floor.aps if a.id == ap_id))
                        for ap_id in self._before)}

        model._record_dispatch(tensor, phy)
        if phy:
            model._refresh_all_phy()
        if self._before:
            top = model.index(0, 0)
            bottom = model.index(model.rowCount() - 1, len(COLUMNS) - 1)
            model.dataChanged.emit(top, bottom, [int(Qt.ItemDataRole.DisplayRole), int(Qt.ItemDataRole.EditRole)])

    def _apply_one(self, ap: APRecord, kind: str, op: dict) -> bool:
        """Apply one op to one AP. Returns True when the AP changed. Invalid
        values are skipped and counted per-op."""
        model = self._model
        try:
            if kind == "height":
                f = _as_float(op.get("value_ft"))
                if f is None or f <= 0:
                    self._skip("height")
                    return False
                _, zone_id = model.zone_lock(ap)
                if zone_id is not None:
                    self._skip("height")  # zone-locked heights are never edited
                    return False
                if ap.mounting_height_ft == f:
                    return False
                ap.mounting_height_ft = f
                return True

            if kind == "rotation":
                f = _as_float(op.get("value_deg"))
                if f is None or not (0.0 <= f <= 359.0):
                    self._skip("rotation")
                    return False
                if ap.rotation_deg == f:
                    return False
                ap.rotation_deg = f
                return True

            if kind == "pattern_plane":
                v = str(op.get("value", "")).strip().lower()
                if v not in _PATTERN_PLANES:
                    self._skip("pattern_plane")
                    return False
                if ap.pattern_plane == v:
                    return False
                ap.pattern_plane = v
                return True

            if kind == "tx_power":
                if "delta_dbm" in op:
                    delta = _as_float(op["delta_dbm"])
                    if delta is None:
                        self._skip("tx_power")
                        return False
                    final = ap.tx_power_dbm + delta
                else:
                    final = _as_float(op.get("value_dbm"))
                if final is None or not (TX_POWER_DBM_MIN <= final <= TX_POWER_DBM_MAX):
                    self._skip("tx_power")
                    return False
                if ap.tx_power_dbm == final:
                    return False
                ap.tx_power_dbm = final
                return True

            if kind == "nss":
                n = _as_int(op.get("value"))
                if n is None or not (1 <= n <= 8):
                    self._skip("nss")
                    return False
                if ap.spatial_streams == n:
                    return False
                ap.spatial_streams = n
                return True

            if kind == "gi":
                n = _as_int(op.get("value"))
                if n is None or n not in VALID_GUARD_INTERVALS_US:
                    self._skip("gi")
                    return False
                if ap.guard_interval_us == n:
                    return False
                ap.guard_interval_us = n
                return True
        except Exception:
            self._skip(kind)
            return False
        self._skip(kind)
        return False

    def _skip(self, kind: str) -> None:
        self._skipped[kind] = self._skipped.get(kind, 0) + 1

    def _describe(self) -> None:
        model = self._model
        skipped = dict(self._skipped)
        parts = [f"{k}: {v} skipped" for k, v in sorted(skipped.items())]
        text = f"Bulk edit: {len(self._before)} APs"
        if parts:
            text += " (" + "; ".join(parts) + ")"
        self.setText(text)
        model.last_bulk_report = {"ap_count": len(self._before), "skipped": skipped, "text": text}

    # ---- QUndoCommand protocol ----

    def redo(self) -> None:
        self._model._restore(self._after)
        self._model._refresh_all_phy()
        self._emit_changed()

    def undo(self) -> None:
        self._model._restore(self._before)
        self._model._refresh_all_phy()
        self._emit_changed()

    def _emit_changed(self) -> None:
        model = self._model
        if model.rowCount():
            top = model.index(0, 0)
            bottom = model.index(model.rowCount() - 1, len(COLUMNS) - 1)
            model.dataChanged.emit(top, bottom, [int(Qt.ItemDataRole.DisplayRole), int(Qt.ItemDataRole.EditRole)])


class _BandToggleCommand(QUndoCommand):
    """Undoable per-AP band on/off from the AP table checkbox columns."""

    def __init__(self, model: APTableModel, ap: APRecord, band: str, enabled: bool) -> None:
        state = "on" if enabled else "off"
        super().__init__(f"Turn {band} GHz {state} on AP {ap.id}")
        self._model = model
        self._ap = ap
        self._band = band
        self._new = enabled
        self._old = bool(ap.bands[band].enabled)

    def redo(self) -> None:
        self._ap.bands[self._band].enabled = self._new
        self._model._band_toggled(self._ap)

    def undo(self) -> None:
        self._ap.bands[self._band].enabled = self._old
        self._model._band_toggled(self._ap)
