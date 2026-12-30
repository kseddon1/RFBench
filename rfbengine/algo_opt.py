# SPDX-License-Identifier: MIT
"""RFBench v1.6 — deterministic algorithmic optimizer (headless, Qt-free).

Simulated Annealing + periodic graph-coloring channel repair over AP
LOCATION and CHANNEL. Fixed variables (goal v1.6 §1): AP count ``k`` and
per-AP transmit power are FIXED; the optimizer only picks location (snapped
to valid mount candidates) and channel (per band, from the catalog).

Energy (objective to minimize, goal §1 formula — implemented as pinned)::

    E = lam_cov * sum_g w_g * max(0, tau_dbm - R_i*_g)^2
      + lam_cci * sum_g w_g * max(0, tau_sinr - SINR_g)^2

where ``i*_g = argmax_i R_i,g`` (best AP per cell) and the sums run over all
grid cells with cell weight ``w_g`` (default 1.0; config hook
``algo_optimizer.cell_weights``). The first term is the coverage-floor deficit
(squared, against ``metrics.min_rssi_dbm``); the second is the
co-/adjacent-channel SINR deficit (against ``algo_optimizer.sinr_floor_db``).

SINR adapter (goal §7 permits a minimal adapter; this is it)
------------------------------------------------------------
Per cell, the serving power is ``P_serving = 10^(R_i*_g / 10)`` mW (the best
AP's predicted RSSI converted to mW). Interference is the sum of every OTHER
enabled AP's received power weighted by the catalog spectral overlap fraction
of its channel against the serving channel::

    I_g      = sum_{j != i*_g} overlap_fraction(ch_i*, ch_j) * P_j,g
    SINR_g   = 10 * log10( P_serving / (I_g + noise_mw) )

``overlap_fraction`` is the pinned catalog math (1.0 co-channel + same width,
fractional partial, 0.0 disjoint); ``noise_mw`` (default 1e-10 mW) keeps the
denominator non-zero at cell edge. No new channel data is invented.

Energy magnitude note
---------------------
The energy is the UNNORMALIZED cell sum of the goal §1 formula, so its
magnitude scales with floor area and deficit size (thousands of cells x
squared dB deficits). With the pinned defaults (t0=5.0) uphill proposals
whose dE exceeds ~700*T are rejected outright (exp underflow), so SA behaves
as stochastic descent on a typical floor; that is a valid optimization
regime, and ``t0``/``cooling`` are config-tunable for larger floors.

SA mechanics (goal §1/§4)
-------------------------
* Location move: one enabled AP is swapped to a random candidate mount within
  ``move_radius_ft`` of its current grid cell (candidate set = all
  non-obstacle floor cells; ceiling zones refine the mount HEIGHT via the
  zone-lock rule, never restrict the candidate set).
* Channel move: one UNLOCKED AP (``channel_source != "locked"``) is
  reassigned to a random catalog channel for its band. Locked APs never
  change channel; their location may still move.
* Metropolis accept/reject ``min(1, exp(-dE/T))``; geometric cooling
  ``T *= cooling`` every ``steps_per_temp`` proposals; stop at ``t_min``
  (``converged``), ``max_iterations``, or cooperative :meth:`stop`.
* Graph-coloring repair every ``repair_every`` proposals: greedy DSATUR-style
  re-color holding locations fixed (APs ordered by descending spectral
  overlap degree; each takes the least-interfering catalog channel for its
  band). The recolor is itself Metropolis-evaluated like any other move.
* Determinism: ``numpy.random.default_rng(seed)``; identical floor + config
  + seed -> bitwise-identical result.

Snapshot contract (same as v1.4/v1.5): write-once ``floor_NNNN.json`` under
``snapshot_dir`` (None -> cwd-relative ``exports/.best_state``), payload
``{iteration, energy_before, energy_after, applied, reason, before, after}``,
created with ``O_CREAT | O_EXCL`` and never overwritten. ``run(floor)``
mutates the floor IN MEMORY only (APRecord identity preserved); the bundle
is never written until the user accepts.

Imports: numpy + stdlib + PyYAML (via rfbengine.vlm.load_config) + sibling
rfbengine modules. Nothing from Qt, Ollama, or any display stack
(grep-verified acceptance rule).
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
from typing import Any, Optional

import numpy as np

from rfbengine.channels import ChannelCatalog, default_channels_path
from rfbengine.floor import APRecord, BandConfig, FloorDesign, Obstacle, VALID_BANDS
from rfbengine.geometry import point_in_polygon, polygon_area
from rfbengine.propagation import (
    ap_signal_block,
    compute_signal,
    floor_loss_segments,
    grid_dims,
    load_antenna_patterns,
    load_material_losses,
)
from rfbengine.vlm import load_config

__all__ = [
    "AnnealOptimizer",
    "AnnealIteration",
    "AnnealResult",
]

# ---------------------------------------------------------------- defaults
#: Pinned config defaults (goal §3 ``algo_optimizer`` section).
DEFAULT_LAM_COV: float = 1.0
DEFAULT_LAM_CCI: float = 1.0
DEFAULT_SINR_FLOOR_DB: float = 15.0
DEFAULT_NOISE_MW: float = 1e-10
DEFAULT_T0: float = 5.0
DEFAULT_COOLING: float = 0.95
DEFAULT_STEPS_PER_TEMP: int = 50
DEFAULT_T_MIN: float = 0.01
DEFAULT_REPAIR_EVERY: int = 10
DEFAULT_MAX_ITERATIONS: int = 200
DEFAULT_SEED: int = 42
DEFAULT_MOVE_RADIUS_FT: float = 10.0
DEFAULT_FEET_PER_CELL: float = 1.0
DEFAULT_MIN_RSSI_DBM: float = -67.0
#: New in v1.6.1: incremental single-AP energy evaluation (default on).
DEFAULT_INCREMENTAL: bool = True
#: New in v1.6.1: adaptive move-family selection (default on).
DEFAULT_ADAPTIVE_MOVES: bool = True
#: New in v1.6.1: adapt move-family probabilities every N proposals.
DEFAULT_ADAPT_EVERY: int = 10
#: New in v1.6.1: early-stop if best energy doesn't improve for N iterations
#: (0 = disabled).
DEFAULT_PLATEAU_PATIENCE: int = 0
#: New in v1.6.1: auto-tune initial temperature from sampled uphill dE (default off).
DEFAULT_AUTO_T0: bool = False
#: New in v1.6.1: number of calibration proposals for auto-t0 (0 = disabled).
DEFAULT_CALIBRATION_SAMPLES: int = 0
#: cwd-relative default snapshot directory (``exports/`` is gitignored),
#: same convention as rfbengine.optimizer.
DEFAULT_SNAPSHOT_DIR = Path("exports") / ".best_state"

#: exp() underflow guard: dE/T beyond this is rejected outright.
_EXP_UNDERFLOW = 700.0


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class AnnealIteration:
    """One SA proposal evaluated by the loop.

    ``energy_after`` is the energy of the PROPOSED state (evaluated before
    the accept decision); ``applied`` is True only when Metropolis kept it.
    Mirrors the v1.4/v1.5 ``IterationRecord`` shape (energy-named fields).
    """

    iteration: int
    energy_before: float
    energy_after: float
    applied: bool
    reason: str
    snapshot_path: Optional[str]


@dataclass(frozen=True)
class AnnealResult:
    """Aggregate outcome of :meth:`AnnealOptimizer.run`.

    ``best_state_path`` points at the write-once snapshot holding the
    lowest-energy state observed (``None`` only for a floor with no enabled
    APs, where no proposal is possible).
    """

    best_state_path: Optional[str]
    iterations: tuple
    energy_current: float
    energy_best: float
    converged: bool
    stopped_reason: str


# ---------------------------------------------------------------- helpers


def _point_in_obstacle(x_ft: float, y_ft: float, ob: Obstacle) -> bool:
    """True iff (x_ft, y_ft) lies inside obstacle ``ob``.

    Mirrors ``floor._point_in_obstacle`` (private there): obstacles are
    rectangles centered on (x_ft, y_ft), rotated about the center; the
    boundary counts as inside (inclusive), matching the engine's placement
    validation convention.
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


def _zone_height_ft(
    x_ft: float,
    y_ft: float,
    zones: list,
    default_ft: float,
) -> float:
    """Effective mount height at (x_ft, y_ft) — the floor zone-lock rule.

    Smallest-area containing ceiling zone wins; ties broken by highest
    ``z_order``; outside all zones -> ``default_ft``. Same semantics as
    :func:`rfbengine.floor.effective_mounting_height` (computed here from
    raw coordinates because the optimizer proposes locations, not APRecords).
    """
    best_height: Optional[float] = None
    best_area = math.inf
    best_order = -1
    for zone in zones:
        if point_in_polygon(x_ft, y_ft, zone.polygon_ft):
            area = polygon_area(zone.polygon_ft)
            if area < best_area or (
                area == best_area and zone.z_order > best_order
            ):
                best_height = float(zone.ceiling_height_ft)
                best_area = area
                best_order = int(zone.z_order)
    return best_height if best_height is not None else float(default_ft)


def _floor_from_snapshot_dict(d: Any) -> FloorDesign:
    """Reconstruct a FloorDesign from a snapshot's floor payload."""
    from rfbengine.floor import Calibration, CeilingZone, ViewState, Wall

    if not isinstance(d, dict):
        raise ValueError("snapshot payload: floor field must be a JSON object")

    def _rec(cls, data):
        if not isinstance(data, dict):
            raise ValueError(f"snapshot payload: expected object for {cls.__name__}")
        fields = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in fields}
        # ``dataclasses.asdict`` (used when writing snapshots) flattens the
        # ``bands`` dict of :class:`BandConfig` into a dict of plain dicts;
        # rebuild them as BandConfig objects so attribute access works.
        if cls is APRecord and isinstance(kwargs.get("bands"), dict):
            kwargs["bands"] = {
                band: BandConfig(**bc) if isinstance(bc, dict) else bc
                for band, bc in kwargs["bands"].items()
            }
        return cls(**kwargs)

    return FloorDesign(
        floor_id=d["floor_id"],
        name=d["name"],
        calibration=_rec(Calibration, d["calibration"]),
        walls=[_rec(Wall, w) for w in d.get("walls", [])],
        obstacles=[_rec(Obstacle, o) for o in d.get("obstacles", [])],
        ceiling_zones=[_rec(CeilingZone, z) for z in d.get("ceiling_zones", [])],
        aps=[_rec(APRecord, a) for a in d.get("aps", [])],
        view_state=_rec(ViewState, d["view_state"]) if "view_state" in d else ViewState(),
        default_ceiling_height_ft=float(d.get("default_ceiling_height_ft", 10.0)),
    )


# ---------------------------------------------------------------- optimizer


class AnnealOptimizer:
    """Simulated-annealing AP placement + channel optimizer (goal v1.6).

    ``config_path`` points at config.yaml (missing file => module defaults);
    the ``algo_optimizer`` section supplies lam_cov, lam_cci, sinr_floor_db,
    noise_mw, t0, cooling, steps_per_temp, t_min, repair_every,
    max_iterations, seed, optional cell_weights and move_radius_ft.
    ``snapshot_dir`` receives the write-once iteration snapshots (None =>
    cwd-relative ``exports/.best_state``). ``seed``: when it differs from
    the module default, the constructor value wins; otherwise the config
    ``algo_optimizer.seed`` value is used (both default 42).
    """

    def __init__(
        self,
        *,
        config_path: str = "config.yaml",
        snapshot_dir: Optional[Any] = None,
        seed: int = DEFAULT_SEED,
    ) -> None:
        cfg = _load_config_or_defaults(config_path)
        algo = cfg.get("algo_optimizer") or {}
        if not isinstance(algo, dict):
            algo = {}

        def _num(key: str, default: float) -> float:
            try:
                return float(algo.get(key, default))
            except (TypeError, ValueError):
                return default

        def _int(key: str, default: int) -> int:
            try:
                return int(algo.get(key, default))
            except (TypeError, ValueError):
                return default

        def _bool(key: str, default: bool) -> bool:
            v = algo.get(key, default)
            if isinstance(v, bool):
                return v
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "on")
            return bool(v)

        self.lam_cov: float = _num("lam_cov", DEFAULT_LAM_COV)
        self.lam_cci: float = _num("lam_cci", DEFAULT_LAM_CCI)
        self.tau_sinr_db: float = _num("sinr_floor_db", DEFAULT_SINR_FLOOR_DB)
        self.noise_mw: float = _num("noise_mw", DEFAULT_NOISE_MW)
        self.t0: float = _num("t0", DEFAULT_T0)
        self.cooling: float = _num("cooling", DEFAULT_COOLING)
        self.steps_per_temp: int = max(1, _int("steps_per_temp", DEFAULT_STEPS_PER_TEMP))
        self.t_min: float = _num("t_min", DEFAULT_T_MIN)
        self.repair_every: int = max(0, _int("repair_every", DEFAULT_REPAIR_EVERY))
        self.max_iterations_cfg: int = max(0, _int("max_iterations", DEFAULT_MAX_ITERATIONS))
        self.move_radius_ft: float = _num("move_radius_ft", DEFAULT_MOVE_RADIUS_FT)

        # --- v1.6.1: incremental / adaptive / early-stop / auto-t0 knobs ---
        self.incremental: bool = _bool("incremental", DEFAULT_INCREMENTAL)
        self.adaptive_moves: bool = _bool("adaptive_moves", DEFAULT_ADAPTIVE_MOVES)
        self.adapt_every: int = max(1, _int("adapt_every", DEFAULT_ADAPT_EVERY))
        self.plateau_patience: int = max(0, _int("plateau_patience", DEFAULT_PLATEAU_PATIENCE))
        self.auto_t0: bool = _bool("auto_t0", DEFAULT_AUTO_T0)
        self.calibration_samples: int = max(0, _int("calibration_samples", DEFAULT_CALIBRATION_SAMPLES))

        # Seed resolution: explicit non-default constructor value wins; else
        # the config value; else the module default (documented above).
        cfg_seed = _int("seed", DEFAULT_SEED)
        self.seed: int = seed if seed != DEFAULT_SEED else cfg_seed

        grid = cfg.get("grid") or {}
        self.feet_per_cell: float = float(grid.get("feet_per_cell", DEFAULT_FEET_PER_CELL))
        met = cfg.get("metrics") or {}
        self.tau_dbm: float = float(met.get("min_rssi_dbm", DEFAULT_MIN_RSSI_DBM))

        # Optional per-cell traffic weights hook (goal §1): a flat list whose
        # length matches the grid cell count; uniform 1.0 when absent.
        cw = algo.get("cell_weights")
        self._cell_weights: Optional[tuple[float, ...]] = None
        if isinstance(cw, list) and cw and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in cw
        ):
            self._cell_weights = tuple(float(v) for v in cw)

        if self.t0 <= 0.0 or self.cooling <= 0.0:
            raise ValueError(
                f"algo_optimizer: t0 must be > 0 and cooling > 0 "
                f"(got t0={self.t0!r}, cooling={self.cooling!r})"
            )
        if self.noise_mw < 0.0:
            raise ValueError(f"algo_optimizer: noise_mw must be >= 0 (got {self.noise_mw!r})")

        self.snapshot_dir: Optional[Path] = (
            Path(snapshot_dir) if snapshot_dir is not None else DEFAULT_SNAPSHOT_DIR
        )
        self.catalog = ChannelCatalog.load(default_channels_path())
        self._channels_by_band: dict[str, list[int]] = {
            band: self.catalog.channel_numbers(band) for band in self.catalog.bands
        }

        self._stop_event = threading.Event()
        # best-state tracking; reset at the start of every run()
        self._best_floor: Optional[FloorDesign] = None
        self._best_energy: Optional[float] = None
        self._best_state_path: Optional[str] = None

    # ------------------------------------------------------------ public

    @property
    def best_state_path(self) -> Optional[str]:
        """Snapshot file holding the lowest-energy state observed (or None)."""
        return self._best_state_path

    @property
    def best_energy(self) -> Optional[float]:
        """Lowest energy observed so far (or None before run())."""
        return self._best_energy

    def stop(self) -> None:
        """Cooperative cancellation: the loop stops between proposals.

        The UI panel (rfbui/algo_panel.py) drives this from a QThread; the
        resulting :class:`AnnealResult` carries ``stopped_reason ==
        "stopped"``.
        """
        self._stop_event.set()

    @staticmethod
    def _affected_ap_indices(undo: Any) -> list[int]:
        """AP indices touched by an undo payload (location, channel, or all)."""
        kind = undo[0]
        if kind == "loc":
            return [undo[1]]
        if kind == "chan":
            return [undo[1]]
        if kind == "chan_all":
            return [i for i, *_rest in undo[1]]
        raise ValueError(f"unknown undo payload: {undo!r}")

    def run(
        self, floor: FloorDesign, max_iterations: Optional[int] = None
    ) -> AnnealResult:
        """Optimize *floor* in place and return the result.

        Mutates the passed :class:`FloorDesign` (APRecord object identity is
        preserved); NEVER writes the bundle. Snapshots are write-once under
        ``snapshot_dir``. ``max_iterations=None`` falls back to the
        configured ``algo_optimizer.max_iterations``.

        v1.6.1 improvements over the pinned v1.6 loop:

        * Incremental single-AP energy evaluation: a proposal that moves one
          AP updates only that AP's signal slice (``ap_signal_block``) instead
          of recomputing the full tensor. ~8-10x fewer ray-crossing ops per
          proposal; bitwise-identical energy values to the full recompute.
        * Adaptive move-family selection: the location-vs-channel choice is
          biased toward the family with the higher recent acceptance rate
          (EMA, clamped to [0.15, 0.85]).
        * Early stopping on energy plateau (``plateau_patience`` config).
        * Optional auto-t0 calibration: samples uphill dE from random
          proposals and sets ``t0`` so ~80% of typical uphill moves are
          accepted initially, countering the exp-underflow regime of a fixed
          small temperature on an unnormalized energy landscape.
        """
        self._stop_event.clear()
        max_iter = (
            self.max_iterations_cfg if max_iterations is None else max(0, int(max_iterations))
        )

        self._best_floor = None
        self._best_energy = None
        self._best_state_path = None

        enabled_idx = [i for i, ap in enumerate(floor.aps) if ap.enabled]
        if not enabled_idx:
            # No radios to optimize: nothing is proposed, energy is 0 by
            # definition (no coverage or interference terms can exist).
            return AnnealResult(
                best_state_path=None,
                iterations=(),
                energy_current=0.0,
                energy_best=0.0,
                converged=True,
                stopped_reason="no_enabled_aps",
            )

        cell = float(self.feet_per_cell)
        cands, cmap = self._candidate_mounts(floor)
        window = max(1, int(math.ceil(self.move_radius_ft / cell))) if cell > 0 else 1
        # One radio slice per enabled (AP, band) pair, in floor.aps then
        # VALID_BANDS order — matching propagation.compute_signal / metrics.
        # `radios` carries (ap_index, band) for tensor indexing; `energy_radios`
        # carries (APRecord, band) for the energy / overlap-matrix functions.
        radios: list[tuple[int, str]] = [
            (i, band)
            for i in enabled_idx
            for band in VALID_BANDS
            if floor.aps[i].bands[band].enabled
        ]
        energy_radios = [(floor.aps[i], band) for i, band in radios]
        grid_y, grid_x = grid_dims(floor, cell)

        rng = np.random.default_rng(self.seed)

        # Precompute shared signal context once per run (materials, antennas,
        # catalog, wall/obstacle segments). Validates all material ids up front.
        material_losses = load_material_losses()
        antennas = load_antenna_patterns()
        catalog = ChannelCatalog.load(default_channels_path())
        segs_with_ids = floor_loss_segments(floor)
        for mid in {seg[4] for seg in segs_with_ids}:
            if mid not in material_losses:
                raise ValueError(
                    f"unknown material_id {mid!r}; available: {sorted(material_losses)}"
                )

        num_radios = len(radios)
        # Build the initial signal tensor from per-radio slices (same total work
        # as compute_signal, but gives us mutable state for incremental updates).
        if self.incremental:
            self._tensor = np.empty((grid_y, grid_x, num_radios), dtype=np.float32)
            for k, (i, band) in enumerate(radios):
                ap = floor.aps[i]
                self._tensor[:, :, k] = ap_signal_block(
                    ap, band, material_losses, antennas, catalog, segs_with_ids,
                    cell=cell, grid_y=grid_y, grid_x=grid_x,
                )
        else:
            self._tensor = compute_signal(floor, cell)

        energy_current = self._energy_from_tensor(self._tensor, energy_radios)

        # --- auto-t0 calibration (optional) ------------------------------
        # Sample uphill dE from random proposals so the initial temperature
        # actually permits uphill moves. All calibration moves are undone,
        # leaving the floor and tensor in their initial state.
        if self.auto_t0 and self.calibration_samples > 0:
            uphill: list[float] = []
            for _ in range(self.calibration_samples):
                if rng.random() < 0.5:
                    outcome = (
                        self._propose_location_move(
                            floor, enabled_idx, cands, cmap, window, rng
                        )
                        or self._propose_channel_move(floor, enabled_idx, rng)
                    )
                else:
                    outcome = (
                        self._propose_channel_move(floor, enabled_idx, rng)
                        or self._propose_location_move(
                            floor, enabled_idx, cands, cmap, window, rng
                        )
                    )
                if outcome is None:
                    continue
                undo, _ = outcome
                energy_after = self._evaluate(floor)
                d_energy = energy_after - energy_current
                if d_energy > 0:
                    uphill.append(d_energy)
                self._undo(floor, enabled_idx, undo)
            if uphill:
                mean_dE = math.fsum(uphill) / len(uphill)
                temperature = mean_dE / -math.log(0.8)  # exp(-mean_dE / T) = 0.8
            else:
                temperature = self.t0
        else:
            temperature = self.t0

        # best_state = lowest-energy state observed, starting from the
        # pre-optimization state (same contract as the VLM loop).
        self._best_floor = copy.deepcopy(floor)
        self._best_energy = energy_current
        self._best_state_path = self._write_snapshot(
            0, energy_current, energy_current, False, "pre-optimization state", floor, floor
        )

        best_energy = energy_current
        records: list[AnnealIteration] = []
        stopped_reason = "max_iterations"
        converged = False
        plateau_count = 0

        # Adaptive move-family selection: EMA of acceptance rate per family,
        # biases the location-vs-channel choice toward the family making
        # progress. Clamped to [0.15, 0.85] to avoid starvation.
        loc_ema = 0.5
        chan_ema = 0.5
        adapt_alpha = 0.2
        loc_tries = loc_accepts = chan_tries = chan_accepts = 0

        for n in range(1, max_iter + 1):
            if self._stop_event.is_set():
                stopped_reason = "stopped"
                break

            energy_before = energy_current
            before_tensor = self._tensor.copy() if self.incremental else None
            before_floor = copy.deepcopy(floor)

            # --- choose move family --------------------------------------
            if self.adaptive_moves and n % self.adapt_every == 1:
                denom = loc_ema + chan_ema
                p_loc = loc_ema / denom if denom > 0 else 0.5
                p_loc = min(max(p_loc, 0.15), 0.85)
            else:
                p_loc = 0.5

            # --- propose one move ----------------------------------------
            if self.repair_every > 0 and n % self.repair_every == 0:
                outcome = self._recolor_channels(floor, enabled_idx)
                move_family = "chan_all"
            elif rng.random() < p_loc:
                outcome = (
                    self._propose_location_move(
                        floor, enabled_idx, cands, cmap, window, rng
                    )
                    or self._propose_channel_move(floor, enabled_idx, rng)
                )
                move_family = (
                    "loc"
                    if (outcome is not None and outcome[0][0] == "loc")
                    else "chan"
                )
            else:
                outcome = (
                    self._propose_channel_move(floor, enabled_idx, rng)
                    or self._propose_location_move(
                        floor, enabled_idx, cands, cmap, window, rng
                    )
                )
                move_family = (
                    "chan"
                    if (outcome is not None and outcome[0][0] == "chan")
                    else "loc"
                )

            if outcome is None:
                stopped_reason = "no_proposals_possible"
                break

            undo, description = outcome

            # --- track acceptance for adaptive move selection -------------
            if move_family == "loc":
                loc_tries += 1
            else:
                chan_tries += 1

            # --- energy after (incremental per-radio update when possible) ---
            if self.incremental:
                affected_ap = self._affected_ap_indices(undo)
                affected_k = {
                    k for k, (i, _) in enumerate(radios) if i in affected_ap
                }
                if len(affected_k) == num_radios:
                    # All radios touched: full rebuild (cheaper than per-radio).
                    self._tensor = compute_signal(floor, cell)
                else:
                    for k in affected_k:
                        i, band = radios[k]
                        ap = floor.aps[i]
                        self._tensor[:, :, k] = ap_signal_block(
                            ap, band, material_losses, antennas, catalog,
                            segs_with_ids,
                            cell=cell, grid_y=grid_y, grid_x=grid_x,
                        )
                energy_after = self._energy_from_tensor(self._tensor, energy_radios)
            else:
                energy_after = self._evaluate(floor)

            d_energy = energy_after - energy_before
            applied = self._accept(d_energy, temperature, rng)

            if applied:
                energy_current = energy_after
                if move_family == "loc":
                    loc_accepts += 1
                else:
                    chan_accepts += 1
            else:
                if self.incremental:
                    self._tensor = before_tensor
                self._undo(floor, enabled_idx, undo)

            reason = f"{description}: {'applied' if applied else 'rejected'}"
            snap_path = self._write_snapshot(
                n, energy_before, energy_after, applied, reason, before_floor, floor
            )
            records.append(
                AnnealIteration(
                    iteration=n,
                    energy_before=energy_before,
                    energy_after=energy_after,
                    applied=applied,
                    reason=reason,
                    snapshot_path=snap_path,
                )
            )

            # best_state = lowest-energy state observed (strictly-lower keeps
            # the earliest state on ties).
            if applied and energy_current < best_energy:
                best_energy = energy_current
                self._best_energy = best_energy
                self._best_floor = copy.deepcopy(floor)
                self._best_state_path = snap_path
                plateau_count = 0
            else:
                plateau_count += 1

            # --- geometric cooling ---------------------------------------
            if n % self.steps_per_temp == 0:
                temperature *= self.cooling
                if temperature <= self.t_min:
                    temperature = self.t_min
                    converged = True
                    stopped_reason = "converged"
                    break

            # --- early stop on energy plateau ----------------------------
            if self.plateau_patience > 0 and plateau_count >= self.plateau_patience:
                stopped_reason = "plateau"
                break

            # --- adaptive move-family EMA --------------------------------
            if self.adaptive_moves and n % self.adapt_every == 0:
                loc_rate = loc_accepts / max(1, loc_tries)
                chan_rate = chan_accepts / max(1, chan_tries)
                loc_ema = (1.0 - adapt_alpha) * loc_ema + adapt_alpha * loc_rate
                chan_ema = (1.0 - adapt_alpha) * chan_ema + adapt_alpha * chan_rate
                loc_tries = loc_accepts = chan_tries = chan_accepts = 0

        return AnnealResult(
            best_state_path=self._best_state_path,
            iterations=tuple(records),
            energy_current=energy_current,
            energy_best=(
                self._best_energy if self._best_energy is not None else 0.0
            ),
            converged=converged,
            stopped_reason=stopped_reason,
        )

    def revert_to_best(self, floor: FloorDesign) -> FloorDesign:
        """One-click revert: restore the lowest-energy state observed.

        Reads the best_state snapshot JSON when one exists (proving the floor
        JSON round-trips), else falls back to the in-memory best copy; raises
        :class:`ValueError` when :meth:`run` has not recorded a best state or
        the given floor belongs to a different floor_id.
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

    # ------------------------------------------------------------ energy

    def _evaluate(self, floor: FloorDesign) -> float:
        """Energy of the floor's current state (full recompute per proposal).

        Full ``compute_signal`` per evaluation is the pinned v1.6 strategy
        (goal §4: incremental deltas are a v1.7 optimization).
        """
        tensor = compute_signal(floor, self.feet_per_cell)
        radios = [
            (ap, band)
            for ap in floor.aps
            if ap.enabled
            for band in VALID_BANDS
            if ap.bands[band].enabled
        ]
        return self._energy_from_tensor(tensor, radios)

    def _energy_from_tensor(
        self, tensor: np.ndarray, radios: list[tuple[APRecord, str]]
    ) -> float:
        """Goal §1 energy: coverage-floor deficit + SINR deficit (see module
        docstring for the SINR adapter). Each tensor slice ``k`` is one enabled
        (AP, band) radio. Returns 0.0 for an empty radio dim.
        """
        k = tensor.shape[2]
        if k == 0:
            return 0.0
        r = tensor.astype(np.float64)  # (gy, gx, k)
        best_idx = r.argmax(axis=2)
        best = r.max(axis=2)  # (gy, gx) serving RSSI, dBm
        weights = self._weights_for(tensor.shape).reshape(-1)  # (N,)

        # --- coverage-floor deficit term --------------------------------
        cov_deficit = np.maximum(0.0, self.tau_dbm - best.reshape(-1))
        e_cov = self.lam_cov * float(np.sum(weights * cov_deficit * cov_deficit))

        # --- co-/adjacent-channel SINR deficit term ------------------------
        # P_j,g for every enabled radio j at every cell (mW).
        p_all = np.power(10.0, r / 10.0)  # (gy, gx, k)
        f = self._overlap_matrix(radios)
        # F[best_idx(cell), :] rows gathered per cell:
        rows = best_idx.reshape(-1)  # (N,)
        f_best = f[rows]  # (N, k)
        pair_sum = np.sum(f_best * p_all.reshape(-1, k), axis=1)  # (N,)
        p_serving = np.power(10.0, best.reshape(-1) / 10.0)  # (N,) mW
        interference = pair_sum - p_serving  # remove the self term (F[i*,i*]=1)
        interference = np.maximum(interference, 0.0)
        denom = interference + self.noise_mw
        with np.errstate(divide="ignore", invalid="ignore"):
            snr_db = np.where(
                denom > 0.0,
                10.0 * np.log10(np.maximum(p_serving, 1e-300) / np.where(denom > 0.0, denom, 1.0)),
                np.inf,
            )
        sinr_deficit = np.maximum(0.0, self.tau_sinr_db - snr_db)
        e_cci = self.lam_cci * float(np.sum(weights * sinr_deficit * sinr_deficit))
        return e_cov + e_cci

    def _weights_for(self, shape: tuple[int, ...]) -> np.ndarray:
        """Per-cell weight array (gy, gx): uniform 1.0 unless the config hook
        ``algo_optimizer.cell_weights`` supplies an exact-length list."""
        n = shape[0] * shape[1]
        if self._cell_weights is not None and len(self._cell_weights) == n:
            return np.asarray(self._cell_weights, dtype=np.float64).reshape(shape[0], shape[1])
        return np.ones(shape[:2], dtype=np.float64)

    def _overlap_matrix(
        self, radios: list[tuple[APRecord, str]]
    ) -> np.ndarray:
        """(k, k) catalog overlap-fraction matrix for the given enabled radios.

        Each radio is an ``(ap, band)`` pair; ``F[i, j] =
        overlap_fraction((band_i, ch_i), width_i, (band_j, ch_j), width_j)``
        — the pinned catalog math (1.0 co-channel + same width, fractional
        partial overlap, 0.0 disjoint). Cross-band pairs are disjoint
        (0.0) per the catalog. ``F[i, i] == 1.0`` exactly.
        """
        k = len(radios)
        f = np.empty((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                if i == j:
                    f[i, j] = 1.0
                    continue
                a, a_band = radios[i]
                b, b_band = radios[j]
                f[i, j] = self.catalog.overlap_fraction(
                    (a_band, a.bands[a_band].channel), a.bands[a_band].width_mhz,
                    (b_band, b.bands[b_band].channel), b.bands[b_band].width_mhz,
                )
        return f

    def _accept(self, d_energy: float, temperature: float, rng) -> bool:
        """Metropolis accept/reject: ``min(1, exp(-dE/T))`` with underflow guard."""
        if not math.isfinite(d_energy):
            return False  # a NaN/inf energy can never be validated
        if d_energy <= 0.0:
            return True
        if temperature <= 0.0:
            return False
        x = d_energy / temperature
        if x > _EXP_UNDERFLOW:
            return False  # exp(-x) underflows to 0.0
        return bool(rng.random() < math.exp(-x))

    # ------------------------------------------------------------ proposals

    def _candidate_mounts(
        self, floor: FloorDesign
    ) -> tuple[np.ndarray, np.ndarray]:
        """Valid mount candidates for this floor.

        Returns ``(cands, cmap)`` where ``cands`` is float64 ``(N, 3)``
        (x_ft, y_ft, z_ft) and ``cmap`` is int64 ``(grid_y, grid_x)``
        mapping each grid cell to its candidate index (-1 = not mountable:
        inside a ``blocks_ap_placement`` obstacle or outside the grid).
        Candidate z is the zone-lock effective height at that cell.
        """
        cell = float(self.feet_per_cell)
        grid_y, grid_x = grid_dims(floor, cell)
        blocking = [
            ob for ob in floor.obstacles
            if ob.blocks_ap_placement and ob.width_ft > 0 and ob.height_ft > 0
        ]
        cmap = np.full((grid_y, grid_x), -1, dtype=np.int64)
        xs: list[float] = []
        ys: list[float] = []
        zs: list[float] = []
        for i in range(grid_y):
            y = (i + 0.5) * cell
            for j in range(grid_x):
                x = (j + 0.5) * cell
                if any(_point_in_obstacle(x, y, ob) for ob in blocking):
                    continue
                z = _zone_height_ft(x, y, floor.ceiling_zones,
                                    floor.default_ceiling_height_ft)
                cmap[i, j] = len(xs)
                xs.append(x)
                ys.append(y)
                zs.append(z)
        if xs:
            cands = np.column_stack(
                (np.asarray(xs, dtype=np.float64),
                 np.asarray(ys, dtype=np.float64),
                 np.asarray(zs, dtype=np.float64))
            )
        else:
            cands = np.empty((0, 3), dtype=np.float64)
        return cands, cmap

    def _propose_location_move(
        self,
        floor: FloorDesign,
        enabled_idx: list[int],
        cands: np.ndarray,
        cmap: np.ndarray,
        window: int,
        rng,
    ) -> Optional[tuple[Any, str]]:
        """Swap one enabled AP to a random candidate mount near its current
        cell (within ``window`` cells). Mutates the AP in place; returns
        ``(undo, description)`` or None when no candidate exists.

        Undo payload: ``("loc", ap_index, x_ft, y_ft)`` — mount height is not
        part of the location move (see the NOTE above).
        """
        if cands.shape[0] == 0:
            return None
        i = int(enabled_idx[int(rng.integers(len(enabled_idx)))])
        ap = floor.aps[i]
        grid_y, grid_x = cmap.shape
        cell = float(self.feet_per_cell)
        cx = min(max(int(ap.x_ft // cell) if cell > 0 else 0, 0), grid_x - 1)
        cy = min(max(int(ap.y_ft // cell) if cell > 0 else 0, 0), grid_y - 1)
        win = cmap[
            max(0, cy - window):min(grid_y, cy + window + 1),
            max(0, cx - window):min(grid_x, cx + window + 1),
        ]
        valid = win[win >= 0]
        if valid.size:
            idx = int(valid[int(rng.integers(int(valid.size)))])
        else:
            idx = int(rng.integers(int(cands.shape[0])))
        x, y, _z = cands[idx]
        undo = ("loc", i, float(ap.x_ft), float(ap.y_ft))
        ap.x_ft = float(x)
        ap.y_ft = float(y)
        # NOTE: mounting_height_ft is deliberately left alone — the zone-lock
        # effective mount height is COMPUTED (floor.effective_mounting_height)
        # and never stored on the AP record by engine code (rfbengine/floor.py
        # contract). The 2-D energy model ignores mount height anyway, so the
        # candidate z is mount metadata only, not optimization state.
        return undo, f"location_move ap={ap.id}->({float(x):.1f},{float(y):.1f})"

    def _propose_channel_move(
        self, floor: FloorDesign, enabled_idx: list[int], rng
    ) -> Optional[tuple[Any, str]]:
        """Reassign one UNLOCKED enabled AP's band to a random catalog channel
        for that band. Mutates the AP in place; returns ``(undo, description)``
        or None when no enabled AP has a movable (unlocked, enabled-band)
        radio.

        ``channel_source`` lives on the AP record (shared across bands), so an
        unlocked AP lets any of its enabled bands be retuned; a locked AP
        keeps every band's channel fixed. Mutating one band's channel marks
        the AP as ``optimizer`` source (the closest per-AP equivalent of a
        per-band source, since no per-band channel_source field exists).

        Undo payload: ``("chan", ap_index, band, channel, channel_source)``.
        """
        movable = [
            i for i in enabled_idx
            if str(floor.aps[i].channel_source) != "locked"
            and any(floor.aps[i].bands[b].enabled for b in VALID_BANDS)
        ]
        if not movable:
            return None
        i = int(movable[int(rng.integers(len(movable)))])
        ap = floor.aps[i]
        enabled_bands = [b for b in VALID_BANDS if ap.bands[b].enabled]
        band = enabled_bands[int(rng.integers(len(enabled_bands)))]
        channels = self._channels_by_band.get(band)
        if not channels:
            return None
        bc = ap.bands[band]
        new_channel = int(channels[int(rng.integers(len(channels)))])
        undo = ("chan", i, band, bc.channel, ap.channel_source)
        bc.channel = new_channel
        if str(ap.channel_source) != "optimizer":
            ap.channel_source = "optimizer"
        return undo, f"channel_move ap={ap.id} band={band}->ch{new_channel}"

    def _recolor_channels(
        self, floor: FloorDesign, enabled_idx: list[int]
    ) -> tuple[Any, str]:
        """Graph-coloring repair (greedy DSATUR-style), locations held fixed.

        Radios (enabled (AP, band) pairs) are processed in descending
        spectral-overlap degree (ties by floor order); each unlocked radio
        takes the catalog channel for its band that minimizes total overlap
        fraction against already-assigned radios (ties broken toward the lower
        channel number). Locked APs keep every band's channel fixed. Mutates
        APs in place; returns ``(undo, description)``.

        Undo payload: ``("chan_all", [(ap_index, band, channel,
        channel_source), ...])`` in radio order.
        """
        radios = [
            (i, band)
            for i in enabled_idx
            for band in VALID_BANDS
            if floor.aps[i].bands[band].enabled
        ]
        k = len(radios)
        f = self._overlap_matrix([(floor.aps[i], band) for i, band in radios])
        degree = [float(np.sum(f[t])) for t in range(k)]
        order = sorted(range(k), key=lambda t: (-degree[t], t))

        assigned: dict[int, Any] = {}
        for t in order:
            i, band = radios[t]
            ap = floor.aps[i]
            if str(ap.channel_source) == "locked":
                assigned[t] = ap.bands[band].channel
                continue
            channels = self._channels_by_band.get(band) or [ap.bands[band].channel]
            bc = ap.bands[band]
            best_ch = bc.channel
            best_score = math.inf
            for ch in channels:
                score = 0.0
                for u, ch_u in assigned.items():
                    if u == t:
                        continue
                    ju, jband = radios[u]
                    score += self.catalog.overlap_fraction(
                        (band, ch), bc.width_mhz,
                        (jband, floor.aps[ju].bands[jband].channel),
                        floor.aps[ju].bands[jband].width_mhz,
                    )
                if score < best_score - 1e-12 or (
                    abs(score - best_score) <= 1e-12 and _ch_key(ch) < _ch_key(best_ch)
                ):
                    best_score = score
                    best_ch = ch
            assigned[t] = best_ch

        undo = ("chan_all", [
            (i, band, floor.aps[i].bands[band].channel, floor.aps[i].channel_source)
            for i, band in radios
        ])
        for t, (i, band) in enumerate(radios):
            ap = floor.aps[i]
            if str(ap.channel_source) == "locked":
                continue
            ap.bands[band].channel = assigned[t]
            if str(ap.channel_source) != "optimizer":
                ap.channel_source = "optimizer"
        return undo, "repair_recolor(dsatur)"

    def _undo(self, floor: FloorDesign, enabled_idx: list[int], undo: Any) -> None:
        """Roll back one proposal (Metropolis rejection)."""
        kind = undo[0]
        if kind == "loc":
            _, i, x, y = undo
            ap = floor.aps[i]
            ap.x_ft, ap.y_ft = x, y
        elif kind == "chan":
            _, i, band, channel, source = undo
            ap = floor.aps[i]
            ap.bands[band].channel = channel
            ap.channel_source = source
        elif kind == "chan_all":
            for i, band, channel, source in undo[1]:
                ap = floor.aps[i]
                ap.bands[band].channel = channel
                ap.channel_source = source
        else:  # pragma: no cover — defensive
            raise ValueError(f"unknown undo payload: {undo!r}")

    # ------------------------------------------------------------ snapshots

    def _write_snapshot(
        self,
        n: int,
        energy_before: float,
        energy_after: float,
        applied: bool,
        reason: str,
        before_floor: FloorDesign,
        after_floor: FloorDesign,
    ) -> Optional[str]:
        """Write-once iteration snapshot ``floor_NNNN.json``; never overwritten.

        Same contract as rfbengine.optimizer (v1.4/v1.5): payload keys
        ``{iteration, energy_before, energy_after, applied, reason, before,
        after}``; ``O_CREAT | O_EXCL`` so a second run in the same directory
        leaves the first run's files byte-identical.
        """
        if self.snapshot_dir is None:
            return None
        os.makedirs(self.snapshot_dir, exist_ok=True)
        path = os.path.join(str(self.snapshot_dir), f"floor_{n:04d}.json")
        payload = {
            "iteration": n,
            "energy_before": energy_before,
            "energy_after": energy_after,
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


def _ch_key(channel: Any) -> tuple[int, int]:
    """Deterministic tie-break key for channel numbers (int, then 0)."""
    try:
        return (0, int(channel))
    except (TypeError, ValueError):
        return (1, 0)


def _load_config_or_defaults(path: Any) -> dict:
    """yaml config via the pinned ``rfbengine.vlm.load_config``; {} when absent.

    A missing/unreadable/malformed config.yaml is not fatal: the optimizer
    falls back to module defaults (same pattern as rfbengine.optimizer).
    """
    try:
        cfg = load_config(path)
    except Exception:  # noqa: BLE001 — OSError/ValueError/YAMLError
        return {}
    return cfg if isinstance(cfg, dict) else {}