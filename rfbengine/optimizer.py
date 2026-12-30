# SPDX-License-Identifier: MIT
"""RFBench M3 — VLM optimization loop (spec §10), Agent H ownership.

The six-step loop per goal spec §10 and the "M3 VLM-loop contracts" pins in
docs/ARCHITECTURE.md:

    render -> metrics packet -> capped proposal -> strict validator ->
    NumPy scoring gate -> apply/rollback  (best_state = highest-scoring
    state; one-click revert restores floor JSON + tensor)

Design decisions (documented per the "write lessons, not logs" rule):

* **Threshold units.** ``min_delta_pct`` and ``convergence_delta_pct`` are
  interpreted as percentages of ``abs(score_current)`` (relative), so the
  gate scales with the score magnitude: a proposal is applied only when
  ``score_new >= score_current + abs(score_current) * min_delta_pct / 100``.
  The loop converges (stops) when a scored iteration's delta falls below
  ``abs(score_current) * convergence_delta_pct / 100``. When the score is
  exactly 0 the thresholds are 0, so only strictly negative deltas converge.
* **best_state = highest-scoring state observed**, tracked across the initial
  state AND every validated candidate (including candidates the min-delta gate
  rolled back — they were observed states, per spec §10 step 6). Ties keep the
  earliest state. ``OptimizationResult.score_best`` may therefore exceed
  ``score_current`` when a gate-rolled-back candidate outscored the final
  working state.
* **Snapshots are write-once.** Each iteration n (0 = pre-optimization state)
  is stored as ``floor_NNNN.json`` under ``snapshot_dir`` with payload
  ``{iteration, score_before, score_after, applied, reason, before, after}``
  where ``before`` is the floor state at iteration start and ``after`` is the
  proposed candidate state when the proposal reached scoring (else identical to
  ``before``). Files are created with ``O_CREAT | O_EXCL`` and NEVER overwritten
  — a second run in the same directory leaves the first run's files untouched.
  ``snapshot_dir=None`` (the constructor default) means cwd-relative
  ``exports/.best_state`` per the spec §1 layout (``exports/`` is gitignored);
  bundle-aware callers should pass ``<bundle>/exports/.best_state`` explicitly.
* **run(floor) mutates the floor in memory only.** The optimizer never writes
  the bundle until the user accepts (spec §10); APRecord object identity is
  preserved across iterations so UI models holding AP references stay live.
* **Channel locks (spec §8).** The validator rejects any channel reassignment
  targeting an AP with ``channel_source == "locked"`` BEFORE scoring, and the
  apply path defensively skips locked APs as well. Applied channel
  reassignments set ``channel_source = "optimizer"`` on the reassigned AP.
* **PHY-only refresh.** ``VLMProposal`` carries no spatial_streams /
  guard_interval_us fields, so the loop itself never mutates PHY-only fields
  and never triggers an RF recompute for them. :func:`refresh_est_phy_mbps`
  is the engine's PHY-only refresh path (spec §4/§9): callers that edit
  ``spatial_streams`` / ``guard_interval_us`` directly recompute
  ``ap.est_phy_mbps`` via ``metrics.estimate_phy_mbps`` — no tensor work.
  The loop does not fabricate an SNR input for it.
* **Stop conditions.** ``max_iterations`` reached, convergence
  (Δscore < convergence_delta_pct), or cooperative :meth:`VLMFitLoop.stop`
  (threading.Event, checked between iterations — the M3 UI panel drives it
  from a QThread).
* **Config.** ``config.yaml`` is read once at construction via the pinned
  ``rfbengine.vlm.load_config``; a missing file falls back to module defaults
  (no exception). Keys honored: ``optimizer.min_delta_pct`` (0.5),
  ``optimizer.max_iterations`` (20), ``optimizer.convergence_delta_pct`` (0.1),
  ``grid.feet_per_cell`` (1.0), ``metrics.min_rssi_dbm`` (-67.0),
  ``scoring.{coverage_weight,cci_penalty,roaming_bonus,ap_penalty}``, and
  optional per-turn caps ``optimizer.max_{ap_moves,channel_reassignments,
  power_changes,rotation_changes}`` (defaults 3/1/2/3 per spec §10).

Imports: numpy is NOT needed here (tensors pass through untouched); only
stdlib + PyYAML (via rfbengine.vlm.load_config) + sibling rfbengine modules.
Nothing from Qt, Ollama, or any display stack (grep-verified acceptance rule).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from rfbengine.channels import ChannelCatalog, default_channels_path
from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    CeilingZone,
    FloorDesign,
    Obstacle,
    TX_POWER_DBM_MAX,
    TX_POWER_DBM_MIN,
    VALID_BANDS,
    ViewState,
    Wall,
)
from rfbengine.metrics import MetricsPacket, estimate_phy_mbps, metrics_packet
from rfbengine.propagation import compute_signal
from rfbengine.scoring import ScoringWeights, score
from rfbengine.vlm import (
    ProposalError,
    VLMConstraints,
    VLMProposal,
    VLMProposer,
    load_config,
)

__all__ = [
    "VLMFitLoop",
    "IterationRecord",
    "OptimizationResult",
    "validate_proposal",
    "refresh_est_phy_mbps",
]

# ---------------------------------------------------------------- defaults
#: Percent of |score_current| required to apply a proposal (spec §10 step 6).
DEFAULT_MIN_DELTA_PCT = 0.5
#: Hard iteration cap (spec §10: "max 20 iterations").
DEFAULT_MAX_ITERATIONS = 20
#: Percent of |score_current| below which the loop converges (spec §10).
DEFAULT_CONVERGENCE_DELTA_PCT = 0.1
DEFAULT_FEET_PER_CELL = 1.0
DEFAULT_MIN_RSSI_DBM = -67.0
#: Spec §10 caps per turn: ≤3 AP moves, ≤1 channel reassignment, ≤2 power
#: changes; rotations capped at 3 by orchestrator decision (PROJECT_PLAN).
DEFAULT_MAX_AP_MOVES = 3
DEFAULT_MAX_CHANNEL_REASSIGNMENTS = 1
DEFAULT_MAX_POWER_CHANGES = 2
DEFAULT_MAX_ROTATION_CHANGES = 3
#: cwd-relative default snapshot directory (``exports/`` is gitignored).
DEFAULT_SNAPSHOT_DIR = Path("exports") / ".best_state"


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class IterationRecord:
    """One loop iteration (M3 pin, docs/ARCHITECTURE.md).

    ``score_after`` is the score of the EVALUATED candidate when the proposal
    reached the scoring gate, and ``None`` when it never did (proposal error or
    validator rejection — rejects happen BEFORE scoring, spec §10 step 4).
    ``applied`` is True only when the min-delta gate kept the candidate.
    """

    iteration: int
    score_before: float
    score_after: Optional[float]
    applied: bool
    reason: str
    snapshot_path: Optional[str]


@dataclass(frozen=True)
class OptimizationResult:
    """Aggregate outcome of :meth:`VLMFitLoop.run` (M3 pin).

    ``best_state_path`` points at the write-once snapshot file holding the
    highest-scoring state observed (``None`` only if snapshots were disabled);
    :meth:`VLMFitLoop.revert_to_best` restores it one-click.
    """

    best_state_path: Optional[str]
    iterations: tuple
    score_current: float
    score_best: float
    converged: bool
    stopped_reason: str


# ---------------------------------------------------------------- helpers


def _finite(value: Any) -> Optional[float]:
    """Float(value) when finite, else None (validator input hygiene)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _point_in_obstacle(x_ft: float, y_ft: float, ob: Obstacle) -> bool:
    """True iff (x_ft, y_ft) lies inside obstacle ``ob``.

    Mirrors ``floor._point_in_obstacle`` (private there): obstacles are
    rectangles centered on (x_ft, y_ft) with rotation about the center; the
    boundary counts as inside (inclusive ``<=``), matching the engine's
    placement-validation convention.
    """
    if ob.width_ft <= 0 or ob.height_ft <= 0:
        return False
    dx = x_ft - ob.x_ft
    dy = y_ft - ob.y_ft
    if ob.rotation_deg:
        rad = math.radians(ob.rotation_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        lx = cos_a * dx + sin_a * dy
        ly = -sin_a * dx + cos_a * dy
    else:
        lx, ly = dx, dy
    return abs(lx) <= ob.width_ft / 2.0 and abs(ly) <= ob.height_ft / 2.0


def _reconstruct(cls, data: Any):
    """Rebuild a floor.py dataclass from its asdict()-shaped JSON mapping."""
    if not isinstance(data, dict):
        raise ValueError(f"snapshot payload: expected object for {cls.__name__}")
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def _reconstruct_bands(raw: Any) -> dict[str, BandConfig]:
    """Rebuild ``{band: BandConfig}`` from the asdict()-flattened snapshot mapping.

    ``dataclasses.asdict`` flattens each ``BandConfig`` to a plain dict, so the
    JSON round-trip loses the type; restore it here so ``ap.bands[band].enabled``
    (and friends) work after a snapshot reload.
    """
    bands: dict[str, BandConfig] = {}
    for band, bc in (raw or {}).items():
        bands[str(band)] = BandConfig(**bc)
    return bands


def _floor_from_snapshot_dict(d: Any) -> FloorDesign:
    """Reconstruct a FloorDesign from a snapshot's floor payload (JSON round-trip)."""
    if not isinstance(d, dict):
        raise ValueError("snapshot payload: floor field must be a JSON object")
    aps = []
    for a in d.get("aps", []):
        ap = _reconstruct(APRecord, a)
        ap.bands = _reconstruct_bands(a.get("bands"))
        aps.append(ap)
    return FloorDesign(
        floor_id=d["floor_id"],
        name=d["name"],
        calibration=_reconstruct(Calibration, d["calibration"]),
        walls=[_reconstruct(Wall, w) for w in d.get("walls", [])],
        obstacles=[_reconstruct(Obstacle, o) for o in d.get("obstacles", [])],
        ceiling_zones=[_reconstruct(CeilingZone, z) for z in d.get("ceiling_zones", [])],
        aps=aps,
        view_state=_reconstruct(ViewState, d["view_state"]) if "view_state" in d else ViewState(),
        default_ceiling_height_ft=float(d.get("default_ceiling_height_ft", 10.0)),
    )


def _first_enabled_band(ap: APRecord) -> Optional[str]:
    """Return the first enabled band of *ap* (VALID_BANDS order), or None."""
    for band in VALID_BANDS:
        if ap.bands[band].enabled:
            return band
    return None


def refresh_est_phy_mbps(ap: APRecord, snr_db: float) -> float:
    """PHY-only refresh of ``ap.est_phy_mbps`` (spec §4/§9).

    Recomputes the derived PHY estimate via
    :func:`rfbengine.metrics.estimate_phy_mbps` from the AP's current
    per-band width (first enabled band), ``spatial_streams / guard_interval_us``
    and the caller-supplied ``snr_db``. NEVER triggers an RF recompute — no
    tensor is produced or consumed here. Callers that edit PHY-only fields
    (NSS, GI) directly use this; the VLM proposal schema carries no PHY-only
    fields, so the fit loop itself never needs it.

    Returns the est_phy_mbps value, or 0.0 when the AP has no enabled band.
    """
    band = _first_enabled_band(ap)
    if band is None:
        ap.est_phy_mbps = 0.0
        return 0.0
    bc = ap.bands[band]
    ap.est_phy_mbps = estimate_phy_mbps(
        band,
        int(bc.width_mhz),
        int(ap.spatial_streams),
        int(ap.guard_interval_us),
        float(snr_db),
    )
    return ap.est_phy_mbps


# ---------------------------------------------------------------- validator


def validate_proposal(
    proposal: VLMProposal,
    floor: FloorDesign,
    constraints: VLMConstraints,
    catalog: ChannelCatalog,
) -> list:
    """Strict pre-scoring validator (spec §10 step 4). Returns issue strings.

    Empty list = valid. Checks, in order:

    1. per-turn caps (spec §10: ≤3 AP moves, ≤1 channel reassignment, ≤2
       power changes; rotations ≤3 by orchestrator decision),
    2. entry shapes and finiteness,
    3. AP moves: known AP id, position within the floor extent
       ``[0, floor_width_ft] x [0, floor_height_ft]``, and NOT inside any
       ``blocks_ap_placement`` obstacle (point-in-polygon, inclusive edge),
    4. channel reassignments: known AP id, channel-lock enforcement (never
       reassign ``channel_source == "locked"``, spec §8), catalog validity of
       ``(band, channel, width_mhz)``,
    5. rotation range ``0..359`` inclusive,
    6. tx bounds: ``ap.tx_power_dbm + delta`` within
       ``constraints.tx_bounds_dbm`` inclusive.

    Malformed input produces issue strings, never exceptions — the loop
    rejects BEFORE scoring and records the reasons.
    """
    issues: list = []
    by_id = {ap.id: ap for ap in floor.aps}

    # 1. per-turn caps (spec §10) ----------------------------------------
    for name, got, cap in (
        ("ap_moves", len(proposal.ap_moves), constraints.max_ap_moves),
        ("channel_reassignments", len(proposal.channel_reassignments), constraints.max_channel_reassignments),
        ("power_changes", len(proposal.power_changes), constraints.max_power_changes),
        ("rotation_changes", len(proposal.rotation_changes), constraints.max_rotation_changes),
    ):
        if got > cap:
            issues.append(f"proposal exceeds {name} cap: {got} > {cap}")

    # 2./3. AP moves ----------------------------------------------------
    for entry in proposal.ap_moves:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            issues.append(f"malformed ap_move entry: {entry!r} (expected [ap_id, x_ft, y_ft])")
            continue
        ap_id = str(entry[0])
        x_ft, y_ft = _finite(entry[1]), _finite(entry[2])
        if x_ft is None or y_ft is None:
            issues.append(f"ap_move for {ap_id!r}: coordinates must be finite numbers, got {entry[1]!r}, {entry[2]!r}")
            continue
        if ap_id not in by_id:
            issues.append(f"ap_move references unknown AP id {ap_id!r}")
            continue
        if not (0.0 <= x_ft <= constraints.floor_width_ft) or not (
            0.0 <= y_ft <= constraints.floor_height_ft
        ):
            issues.append(
                f"ap_move for {ap_id!r} outside floor extent "
                f"[0, {constraints.floor_width_ft}] x [0, {constraints.floor_height_ft}]: "
                f"({x_ft}, {y_ft})"
            )
        for ob in floor.obstacles:
            if ob.blocks_ap_placement and _point_in_obstacle(x_ft, y_ft, ob):
                issues.append(f"ap_move for {ap_id!r} lands inside blocking obstacle {ob.id!r}")
                break

    # 4. channel reassignments --------------------------------------------
    # Entries are [ap_id, band, channel] (band selects which radio of the AP).
    for entry in proposal.channel_reassignments:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            issues.append(f"malformed channel_reassignment entry: {entry!r} (expected [ap_id, band, channel])")
            continue
        ap_id = str(entry[0])
        band = str(entry[1])
        channel = entry[2]
        if ap_id not in by_id:
            issues.append(f"channel_reassignment references unknown AP id {ap_id!r}")
            continue
        ap = by_id[ap_id]
        if band not in VALID_BANDS:
            issues.append(f"channel_reassignment for {ap_id!r}: unknown band {band!r} (expected {VALID_BANDS})")
            continue
        bc = ap.bands[band]
        if not bc.enabled:
            issues.append(f"channel_reassignment for {ap_id!r}: band {band!r} is disabled on this AP")
            continue
        if str(ap.channel_source) == "locked":
            issues.append(f"channel_reassignment targets locked AP {ap_id!r} (channel_source == 'locked'; spec §8)")
        elif ap_id in constraints.locked_ap_ids:
            issues.append(f"channel_reassignment targets locked AP {ap_id!r} (constraints.locked_ap_ids)")
        if not catalog.is_valid(band, channel, bc.width_mhz):
            issues.append(
                f"channel_reassignment for {ap_id!r} band {band!r}: channel {channel!r} "
                f"width {bc.width_mhz} MHz is not valid in the catalog"
            )

    # 5. rotation range ---------------------------------------------------
    for entry in proposal.rotation_changes:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            issues.append(f"malformed rotation_change entry: {entry!r} (expected [ap_id, rotation_deg])")
            continue
        ap_id = str(entry[0])
        rotation = _finite(entry[1])
        if ap_id not in by_id:
            issues.append(f"rotation_change references unknown AP id {ap_id!r}")
            continue
        if rotation is None:
            issues.append(f"rotation_change for {ap_id!r}: rotation must be a finite number, got {entry[1]!r}")
        elif not (0.0 <= rotation <= 359.0):
            issues.append(f"rotation_change for {ap_id!r}: rotation {rotation} outside 0..359")

    # 6. tx bounds -------------------------------------------------------
    lo, hi = constraints.tx_bounds_dbm
    for entry in proposal.power_changes:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            issues.append(f"malformed power_change entry: {entry!r} (expected [ap_id, delta_dbm])")
            continue
        ap_id = str(entry[0])
        delta = _finite(entry[1])
        if ap_id not in by_id:
            issues.append(f"power_change references unknown AP id {ap_id!r}")
            continue
        if delta is None:
            issues.append(f"power_change for {ap_id!r}: delta must be a finite number, got {entry[1]!r}")
            continue
        new_tx = float(by_id[ap_id].tx_power_dbm) + delta
        if not (lo <= new_tx <= hi):
            issues.append(
                f"power_change for {ap_id!r}: resulting tx_power_dbm {new_tx} outside bounds [{lo}, {hi}]"
            )

    return issues


# ---------------------------------------------------------------- fit loop


class VLMFitLoop:
    """Spec §10 VLM optimization loop over one :class:`FloorDesign`.

    ``proposer`` is any object implementing the pinned
    :class:`rfbengine.vlm.VLMProposer` ABC (tests inject a fake; production
    uses G's :class:`~rfbengine.vlm.OllamaProposer`). ``render_fn(floor) ->
    bytes | None`` produces the offscreen heatmap PNG; ``None`` (or no
    render_fn) routes the proposer down its text-only path. ``config_path``
    points at config.yaml (missing file ⇒ module defaults). ``snapshot_dir``
    receives the write-once iteration snapshots (None ⇒ cwd-relative
    ``exports/.best_state``).
    """

    def __init__(
        self,
        proposer: VLMProposer,
        *,
        render_fn: Optional[Callable[[FloorDesign], Optional[bytes]]] = None,
        config_path: str = "config.yaml",
        snapshot_dir: Optional[Any] = None,
    ) -> None:
        self.proposer = proposer
        self.render_fn = render_fn
        self.config_path = config_path
        self.config: dict = _load_config_or_defaults(config_path)

        opt = self.config.get("optimizer") or {}
        self.min_delta_pct: float = float(opt.get("min_delta_pct", DEFAULT_MIN_DELTA_PCT))
        self.convergence_delta_pct: float = float(
            opt.get("convergence_delta_pct", DEFAULT_CONVERGENCE_DELTA_PCT)
        )
        self.max_iterations_cfg: int = int(opt.get("max_iterations", DEFAULT_MAX_ITERATIONS))
        self.max_ap_moves: int = int(opt.get("max_ap_moves", DEFAULT_MAX_AP_MOVES))
        self.max_channel_reassignments: int = int(
            opt.get("max_channel_reassignments", DEFAULT_MAX_CHANNEL_REASSIGNMENTS)
        )
        self.max_power_changes: int = int(opt.get("max_power_changes", DEFAULT_MAX_POWER_CHANGES))
        self.max_rotation_changes: int = int(
            opt.get("max_rotation_changes", DEFAULT_MAX_ROTATION_CHANGES)
        )

        grid = self.config.get("grid") or {}
        self.feet_per_cell: float = float(grid.get("feet_per_cell", DEFAULT_FEET_PER_CELL))
        met = self.config.get("metrics") or {}
        self.min_rssi_dbm: float = float(met.get("min_rssi_dbm", DEFAULT_MIN_RSSI_DBM))

        sc = self.config.get("scoring") or {}
        self.weights = ScoringWeights(
            coverage_weight=float(sc.get("coverage_weight", 1.0)),
            cci_penalty=float(sc.get("cci_penalty", 0.5)),
            roaming_bonus=float(sc.get("roaming_bonus", 0.3)),
            ap_penalty=float(sc.get("ap_penalty", 0.05)),
        )

        self.snapshot_dir: Optional[Path] = (
            Path(snapshot_dir) if snapshot_dir is not None else DEFAULT_SNAPSHOT_DIR
        )
        self.catalog = ChannelCatalog.load(default_channels_path())

        self._stop_event = threading.Event()
        # best-state tracking; reset at the start of every run()
        self._best_floor: Optional[FloorDesign] = None
        self._best_score: Optional[float] = None
        self._best_state_path: Optional[str] = None

    # ------------------------------------------------------------ public

    @property
    def best_state_path(self) -> Optional[str]:
        """Snapshot file holding the highest-scoring state observed (or None)."""
        return self._best_state_path

    @property
    def best_score(self) -> Optional[float]:
        """Highest-scoring state observed so far (or None before run())."""
        return self._best_score

    def stop(self) -> None:
        """Cooperative cancellation: the loop stops between iterations.

        The M3 UI panel (rfbui/vlm_panel.py) drives this from a QThread; the
        resulting :class:`OptimizationResult` carries ``stopped_reason ==
        "stopped"``.
        """
        self._stop_event.set()

    def run(self, floor: FloorDesign, max_iterations: int = DEFAULT_MAX_ITERATIONS) -> OptimizationResult:
        """Optimize *floor* in place per spec §10 and return the result.

        Mutates the passed :class:`FloorDesign` (APRecord identity is
        preserved); NEVER writes the bundle (spec §10: the optimizer writes
        nothing until the user accepts). Snapshots are write-once under
        ``snapshot_dir``. ``max_iterations=None`` falls back to the configured
        ``optimizer.max_iterations``.
        """
        self._stop_event.clear()
        if max_iterations is None:
            max_iter = self.max_iterations_cfg
        else:
            max_iter = max(0, int(max_iterations))

        # best_state = highest-scoring state observed, starting from the
        # pre-optimization state (spec §2 goal 4 / §10 step 6).
        self._best_floor = copy.deepcopy(floor)
        self._best_score = self._score_of(floor)
        self._best_state_path = None

        records: list = []
        converged = False
        stopped_reason = "max_iterations"
        score_current = self._best_score

        # Iteration 0: immutable snapshot of the pre-optimization state, so
        # one-click revert has a target even when nothing ever improves.
        initial_snap = self._write_snapshot(
            0, score_current, score_current, False, "pre-optimization state", floor, floor
        )
        self._best_state_path = initial_snap

        for n in range(1, max_iter + 1):
            if self._stop_event.is_set():
                stopped_reason = "stopped"
                break

            score_before = self._score_of(floor)
            tensor = compute_signal(floor, self.feet_per_cell)
            packet = metrics_packet(tensor, floor, self.min_rssi_dbm)
            render = self.render_fn(floor) if self.render_fn is not None else None
            constraints = self._constraints_for(floor)

            # Step 3: capped proposal. ProposalError (over-cap / unparseable)
            # is recorded, never applied, and does NOT drive convergence.
            try:
                proposal = self.proposer.propose(render, packet, constraints)
            except ProposalError as exc:
                records.append(
                    IterationRecord(
                        iteration=n,
                        score_before=score_before,
                        score_after=None,
                        applied=False,
                        reason=f"proposal_error: {exc}",
                        snapshot_path=self._write_snapshot(n, score_before, None, False, f"proposal_error: {exc}", floor, floor),
                    )
                )
                continue

            # Step 4: strict validator — rejects BEFORE scoring (spec §10).
            issues = validate_proposal(proposal, floor, constraints, self.catalog)
            if issues:
                reason = "validator_rejected: " + "; ".join(issues)
                records.append(
                    IterationRecord(
                        iteration=n,
                        score_before=score_before,
                        score_after=None,
                        applied=False,
                        reason=reason,
                        snapshot_path=self._write_snapshot(n, score_before, None, False, reason, floor, floor),
                    )
                )
                continue

            # Step 5: NumPy scoring gate on a candidate copy.
            candidate = copy.deepcopy(floor)
            self.apply_proposal(candidate, proposal)
            score_new = self._score_of(candidate)
            threshold = abs(score_current) * self.min_delta_pct / 100.0
            applied = score_new >= score_current + threshold

            # Step 6: apply or roll back; immutable before/after snapshot.
            if applied:
                self._adopt_proposed_changes(floor, candidate)
                score_current = score_new
                reason = (
                    f"applied: score {score_before:.6g} -> {score_new:.6g} "
                    f"(min_delta_pct={self.min_delta_pct})"
                )
            else:
                reason = (
                    f"score gate: score_new {score_new:.6g} < required "
                    f"{score_current + threshold:.6g} (min_delta_pct={self.min_delta_pct})"
                )
            snap_path = self._write_snapshot(n, score_before, score_new, applied, reason, floor, candidate)

            # best_state = highest-scoring state observed (strictly-greater
            # keeps the earliest state on ties).
            if score_new > self._best_score:
                self._best_score = score_new
                self._best_floor = copy.deepcopy(candidate)
                self._best_state_path = snap_path

            records.append(
                IterationRecord(
                    iteration=n,
                    score_before=score_before,
                    score_after=score_new,
                    applied=applied,
                    reason=reason,
                    snapshot_path=snap_path,
                )
            )

            # Convergence: Δscore below the configured percent of |score|.
            conv_threshold = abs(score_before) * self.convergence_delta_pct / 100.0
            if score_new - score_before < conv_threshold:
                converged = True
                stopped_reason = "converged"
                break

        return OptimizationResult(
            best_state_path=self._best_state_path,
            iterations=tuple(records),
            score_current=score_current,
            score_best=self._best_score if self._best_score is not None else 0.0,
            converged=converged,
            stopped_reason=stopped_reason,
        )

    def revert_to_best(self, floor: FloorDesign) -> FloorDesign:
        """One-click revert: restore the highest-scoring state observed.

        Reads the best_state snapshot JSON when one exists (proving the floor
        JSON round-trips), else falls back to the in-memory best copy; raises
        :class:`ValueError` when :meth:`run` has not been called yet or the
        given floor belongs to a different floor_id.
        """
        restored: Optional[FloorDesign] = None
        if self._best_state_path is not None:
            try:
                with open(self._best_state_path, "r", encoding="utf-8") as fh:
                    payload = json.load(fh)
                restored = _floor_from_snapshot_dict(payload.get("after"))
            except (OSError, ValueError, KeyError, TypeError):
                restored = None  # fall through to the in-memory copy
        if restored is None and self._best_floor is not None:
            restored = copy.deepcopy(self._best_floor)
        if restored is None:
            raise ValueError("no best_state recorded — call run() first")
        if restored.floor_id != floor.floor_id:
            raise ValueError(
                f"revert_to_best: floor_id mismatch (best_state={restored.floor_id!r}, "
                f"given={floor.floor_id!r})"
            )
        return restored

    # ------------------------------------------------------------ internals

    def apply_proposal(self, floor: FloorDesign, proposal: VLMProposal) -> None:
        """Apply a proposal to *floor* in memory (spec §10 step 6).

        Mutates the APRecord fields in place; never touches the bundle.
        Channel reassignments respect ``channel_source == "locked"`` (spec §8:
        the optimizer reassigns only unlocked channels) — locked APs are
        skipped defensively even though the validator rejects them before
        scoring. Reassigned APs get ``channel_source = "optimizer"``.
        """
        by_id = {ap.id: ap for ap in floor.aps}
        for entry in proposal.ap_moves:
            ap = self._require_ap(by_id, entry, "ap_move")
            ap.x_ft = float(entry[1])
            ap.y_ft = float(entry[2])
        for entry in proposal.rotation_changes:
            ap = self._require_ap(by_id, entry, "rotation_change")
            ap.rotation_deg = float(entry[1])
        for entry in proposal.channel_reassignments:
            if not isinstance(entry, (list, tuple)) or len(entry) != 3:
                continue  # malformed; validator already flagged it
            ap = self._require_ap(by_id, entry, "channel_reassignment")
            band = str(entry[1])
            channel = entry[2]
            if band not in ap.bands or not ap.bands[band].enabled:
                continue  # band not present/disabled; validator flagged
            if str(ap.channel_source) == "locked":
                continue  # never reassign locked channels (spec §8)
            ap.bands[band].channel = channel
            ap.channel_source = "optimizer"
        for entry in proposal.power_changes:
            ap = self._require_ap(by_id, entry, "power_change")
            ap.tx_power_dbm = float(ap.tx_power_dbm) + float(entry[1])

    @staticmethod
    def _require_ap(by_id: dict, entry, what: str) -> APRecord:
        if not isinstance(entry, (list, tuple)) or len(entry) < 2:
            raise ValueError(f"malformed {what} entry: {entry!r}")
        ap_id = str(entry[0])
        ap = by_id.get(ap_id)
        if ap is None:
            raise ValueError(f"{what} references unknown AP id {ap_id!r}")
        return ap

    @staticmethod
    def _adopt_proposed_changes(target: FloorDesign, source: FloorDesign) -> None:
        """Adopt a candidate's AP state into *target* in place.

        APRecord object identity is preserved (``__dict__.update``), so UI
        models and canvas items holding AP references stay live across
        iterations. Proposals never add/remove APs, so id sets match; unknown
        ids on either side are simply ignored.
        """
        src_by_id = {ap.id: ap for ap in source.aps}
        for ap in target.aps:
            src = src_by_id.get(ap.id)
            if src is not None:
                ap.__dict__.update(src.__dict__)

    def _score_of(self, floor: FloorDesign) -> float:
        """Deterministic scoring gate value for a floor state (spec §10 step 5)."""
        tensor = compute_signal(floor, self.feet_per_cell)
        packet = metrics_packet(tensor, floor, self.min_rssi_dbm)
        return score(packet, self.weights)

    def _constraints_for(self, floor: FloorDesign) -> VLMConstraints:
        cal = floor.calibration
        locked = frozenset(ap.id for ap in floor.aps if str(ap.channel_source) == "locked")
        obstacle_rects = tuple(
            (ob.id, ob.x_ft, ob.y_ft, ob.width_ft, ob.height_ft, ob.rotation_deg)
            for ob in floor.obstacles
            if ob.blocks_ap_placement
        )
        return VLMConstraints(
            floor_width_ft=float(cal.width_px) * float(cal.feet_per_pixel),
            floor_height_ft=float(cal.height_px) * float(cal.feet_per_pixel),
            locked_ap_ids=locked,
            tx_bounds_dbm=(TX_POWER_DBM_MIN, TX_POWER_DBM_MAX),
            allowed_bands=VALID_BANDS,
            max_ap_moves=self.max_ap_moves,
            max_channel_reassignments=self.max_channel_reassignments,
            max_power_changes=self.max_power_changes,
            max_rotation_changes=self.max_rotation_changes,
            obstacle_rects=obstacle_rects,
        )

    def _write_snapshot(
        self,
        n: int,
        score_before: float,
        score_after: Optional[float],
        applied: bool,
        reason: str,
        before_floor: FloorDesign,
        after_floor: FloorDesign,
    ) -> Optional[str]:
        """Write-once iteration snapshot ``floor_NNNN.json``; never overwritten.

        Returns the path (existing files are left byte-identical — write-once
        semantics per spec §10 step 6 and the snapshot-immutability test).
        """
        if self.snapshot_dir is None:
            return None
        os.makedirs(self.snapshot_dir, exist_ok=True)
        path = os.path.join(str(self.snapshot_dir), f"floor_{n:04d}.json")
        payload = {
            "iteration": n,
            "score_before": score_before,
            "score_after": score_after,
            "applied": applied,
            "reason": reason,
            "before": dataclasses.asdict(before_floor),
            "after": dataclasses.asdict(after_floor),
        }
        data = json.dumps(payload, indent=2, sort_keys=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return path  # write-once: a previous iteration/run owns this file
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(data)
        return path


def _load_config_or_defaults(path: Any) -> dict:
    """yaml config via the pinned ``rfbengine.vlm.load_config``; {} when absent.

    A missing/unreadable/malformed config.yaml is not fatal: the loop falls
    back to module defaults (documented in the module docstring).
    """
    try:
        cfg = load_config(path)
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    return cfg if isinstance(cfg, dict) else {}
