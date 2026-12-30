# SPDX-License-Identifier: MIT
"""Spec §9 dirty-flag dispatcher (RFBench M2).

Coalesces dirty marks from one edit transaction and dispatches them ONCE on
``flush()``:

======================  ==========================================  ==========================
Dirty class             Triggers                                      Action
======================  ==========================================  ==========================
Tensor-dirty            geometry, obstacles, ceiling zones, antenna,   recompute affected
                       rotation_deg, pattern_plane, tx_power_dbm,      (grid_y, grid_x,
                       band/channel/width, AP add/remove                num_radios) slices
======================  ==========================================  ==========================
PHY-only dirty          spatial_streams, guard_interval_us             skip RF recompute;
                                                                        update PHY estimates
======================  ==========================================  ==========================

Visibility toggles and view-state changes NEVER dirty anything
(``mark_view_state_changed`` is an intentional, documented no-op so callers
have an explicit place to route them and tests can assert zero dispatch).

AP add/remove changes the ``num_radios`` tensor dimension, so those marks are
always full-floor recompute (``region=None``).

The dispatcher is pure Python (no Qt types) so it is trivially unit-testable;
callbacks are injectable via :meth:`set_callbacks`.
"""

from __future__ import annotations

from typing import Callable, Optional

__all__ = ["DirtyDispatcher", "Region"]

#: Half-open grid bounds ``(y0, x0, y1, x1)`` or ``None`` for a full-floor
#: recompute (num_radios dimension change / geometry-wide edit).
Region = Optional[tuple[int, int, int, int]]


class DirtyDispatcher:
    """Coalescing dirty-flag dispatcher (spec §9).

    Marks accumulate per edit transaction; :meth:`flush` dispatches at most one
    ``on_tensor(region)`` call (``None`` when a full-floor recompute is pending,
    otherwise the bounding box union of all marked regions) and at most one
    ``on_phy()`` call, then clears the pending state.
    """

    def __init__(self) -> None:
        self._on_tensor: Callable[[Region], None] = lambda region: None
        self._on_phy: Callable[[], None] = lambda: None
        self._tensor_regions: list[tuple[int, int, int, int]] = []
        self._tensor_full: bool = False
        self._phy_pending: bool = False

    # ------------------------------------------------------------------ wiring

    def set_callbacks(
        self,
        on_tensor: Callable[[Region], None],
        on_phy: Callable[[], None],
    ) -> None:
        """Inject the dispatch callbacks (MainWindow wires these to the engine).

        Both are callables: ``on_tensor(region | None)`` and ``on_phy()``.
        """
        if not callable(on_tensor) or not callable(on_phy):
            raise TypeError("on_tensor and on_phy must be callable")
        self._on_tensor = on_tensor
        self._on_phy = on_phy

    # ------------------------------------------------------------------ marking

    def mark_tensor_dirty(self, region: Region = None) -> None:
        """Mark a tensor-dirty trigger (spec §9 table row 1).

        ``region`` is half-open grid bounds ``(y0, x0, y1, x1)``; ``None``
        requests a full-floor recompute (used for AP add/remove, which changes
        the num_radios dimension, and for any edit whose affected extent is
        unknown/whole-grid). Marks coalesce: a pending full mark subsumes all
        region marks; region marks union into their bounding box at flush time.
        """
        if region is None:
            self._tensor_full = True
            return
        if (
            not isinstance(region, (tuple, list))
            or len(region) != 4
            or any(not isinstance(v, int) or isinstance(v, bool) for v in region)
        ):
            raise ValueError(
                f"tensor dirty region must be a 4-tuple of ints (y0, x0, y1, x1) "
                f"or None for full recompute, got {region!r}"
            )
        y0, x0, y1, x1 = region
        if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0:
            raise ValueError(f"invalid half-open grid region {tuple(region)!r}")
        self._tensor_regions.append((y0, x0, y1, x1))

    def mark_phy_dirty(self) -> None:
        """Mark a PHY-only trigger (spatial_streams, guard_interval_us).

        Skips the RF recompute entirely; only ``est_phy_mbps`` / goodput
        estimates are refreshed (by the ``on_phy`` callback owner).
        """
        self._phy_pending = True

    def mark_view_state_changed(self) -> None:
        """Intentional NO-OP (spec §9): visibility/view-state never dirty.

        Exists so view-layer code has an explicit, documented routing point and
        tests can assert that calling it produces zero dispatches.
        """
        return None

    # ------------------------------------------------------------------ state

    @property
    def tensor_pending(self) -> bool:
        """True when at least one tensor-dirty mark is awaiting flush."""
        return self._tensor_full or bool(self._tensor_regions)

    @property
    def phy_pending(self) -> bool:
        """True when a PHY-only mark is awaiting flush."""
        return self._phy_pending

    def pending_tensor_region(self) -> Region:
        """The coalesced pending tensor region, or None if none pending.

        Returns ``None`` (full recompute) when a full mark is pending, else the
        bounding box union of all marked half-open regions. Purely introspective;
        does not clear pending state.
        """
        if self._tensor_full:
            return None
        if not self._tensor_regions:
            raise ValueError("no tensor marks pending")
        y0 = min(r[0] for r in self._tensor_regions)
        x0 = min(r[1] for r in self._tensor_regions)
        y1 = max(r[2] for r in self._tensor_regions)
        x1 = max(r[3] for r in self._tensor_regions)
        return (y0, x0, y1, x1)

    # ------------------------------------------------------------------ dispatch

    def flush(self) -> None:
        """Dispatch pending marks once each, then clear.

        Calls ``on_tensor`` exactly once when tensor marks are pending (with
        ``None`` for full recompute, else the bounding-box union) and ``on_phy``
        exactly once when a PHY mark is pending. No-op when nothing is pending.
        """
        tensor = self._tensor_full
        regions = self._tensor_regions
        phy = self._phy_pending
        # Clear BEFORE invoking callbacks so re-entrant marking starts clean.
        self._tensor_full = False
        self._tensor_regions = []
        self._phy_pending = False

        if tensor or regions:
            self._on_tensor(None if tensor else self._bbox(regions))
        if phy:
            self._on_phy()

    @staticmethod
    def _bbox(regions: list[tuple[int, int, int, int]]) -> tuple[int, int, int, int]:
        y0 = min(r[0] for r in regions)
        x0 = min(r[1] for r in regions)
        y1 = max(r[2] for r in regions)
        x1 = max(r[3] for r in regions)
        return (y0, x0, y1, x1)
