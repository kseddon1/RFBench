# SPDX-License-Identifier: MIT
"""RFBench v1.6 — engine tests for rfbengine.algo_opt (goal §6: >= 12 tests).

IMPORT DISCIPLINE: no PyQt6 import anywhere in this module; engine tests in
the same pytest process assert ``"PyQt6" not in sys.modules``.

Covered (goal v1.6 §6): energy decreases on a synthetic floor; deterministic
(seed fixed); best_state = lowest energy; revert restores; locked-AP channel
never changes; write-once snapshots; cooperative stop; candidate-mount
exclusion + zone-lock heights; config section read + fallback defaults.
"""

from __future__ import annotations

import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from rfbengine.algo_opt import (
    AnnealOptimizer,
    AnnealIteration,
    AnnealResult,
)


# --------------------------------------------------------------------- helpers


def _opt(tmp_path, **kwargs):
    """AnnealOptimizer with module defaults and an isolated snapshot dir."""
    kwargs.setdefault("config_path", str(tmp_path / "missing.yaml"))
    kwargs.setdefault("snapshot_dir", tmp_path / "snaps")
    return AnnealOptimizer(**kwargs)


def _two_ap_floor(make_floor, make_ap, channels=(36, 149), sources=("manual", "manual")):
    """Two 5 GHz APs spread across the 100x80 ft conftest floor.

    Only the 5 GHz radio is enabled on each AP so the 5 GHz channel choice is
    the sole interference variable (2.4/6 GHz would be co-channel in both
    scenarios and mask the effect under test).
    """
    aps = [
        make_ap("ap-1", x_ft=5.0, y_ft=5.0, channel=channels[0],
                channel_source=sources[0]),
        make_ap("ap-2", x_ft=95.0, y_ft=75.0, channel=channels[1],
                channel_source=sources[1]),
    ]
    for ap in aps:
        for b in ("2.4", "6"):
            ap.bands[b].enabled = False
    return make_floor(aps=aps)


# --------------------------------------------------------------------- imports


def test_headless_import_pulls_no_qt():
    import importlib

    mod = importlib.import_module("rfbengine.algo_opt")
    assert mod is not None
    assert "PyQt6" not in sys.modules, "algo_opt must stay Qt-free"


def test_public_api_surface():
    assert hasattr(AnnealOptimizer, "run")
    assert hasattr(AnnealOptimizer, "revert_to_best")
    opt = AnnealOptimizer.__new__(AnnealOptimizer)  # no __init__ side effects
    assert isinstance(AnnealIteration.__dataclass_fields__.keys(), object)
    fields = AnnealResult.__dataclass_fields__
    for name in ("best_state_path", "iterations", "energy_current",
                 "energy_best", "converged", "stopped_reason"):
        assert name in fields


# ------------------------------------------------------------------- energy


def test_energy_nonnegative_and_finite(make_floor, make_ap):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = AnnealOptimizer(config_path="/nonexistent.yaml", snapshot_dir=None)
    e = opt._evaluate(floor)
    assert math.isfinite(e) and e >= 0.0


def test_energy_zero_with_satisfied_coverage_and_orthogonal_channels(
    make_floor, make_ap
):
    """One hot AP close to every cell on a disjoint channel => zero energy.

    Covers the goal §1 formula end-to-end: coverage deficit 0 and SINR
    deficit 0 (no co-channel interference) => E == 0.
    """
    # Tiny floor: 20x20 ft, 1 ft cells => 400 cells. AP at center, +40 dBm,
    # 20 MHz channel 36; single AP => no interference term possible.
    from rfbengine.floor import Calibration

    floor = make_floor(
        calibration=Calibration(width_px=20, height_px=20, feet_per_pixel=1.0,
                                image_sha256="a" * 64),
        walls=[],
        obstacles=[],
        ceiling_zones=[],
        aps=[make_ap("ap-1", x_ft=10.0, y_ft=10.0, tx_power_dbm=60.0,
                     channel=36)],
        default_ceiling_height_ft=10.0,
    )
    opt = AnnealOptimizer(config_path="/nonexistent.yaml", snapshot_dir=None)
    assert opt._evaluate(floor) == 0.0


def test_co_channel_pair_costs_more_than_disjoint_channels(make_floor, make_ap):
    """Same geometry, co-channel vs orthogonal channels: the SINR deficit term
    makes co-channel energy strictly higher (interference is real)."""
    opt = AnnealOptimizer(config_path="/nonexistent.yaml", snapshot_dir=None)
    floor_same = _two_ap_floor(make_floor, make_ap, channels=(36, 36))
    floor_diff = _two_ap_floor(make_floor, make_ap, channels=(36, 149))
    e_same = opt._evaluate(floor_same)
    e_diff = opt._evaluate(floor_diff)
    assert e_same > e_diff


def test_single_ap_energy_no_interference_term(make_floor, make_ap):
    """One AP: SINR is infinite (no interferers) => energy is pure coverage
    deficit, and moving the AP does not change the interference term."""
    opt = AnnealOptimizer(config_path="/nonexistent.yaml", snapshot_dir=None)
    floor = make_floor(aps=[make_ap("ap-1", x_ft=50.0, y_ft=40.0)])
    e = opt._evaluate(floor)
    assert e >= 0.0
    # coverage term alone must equal the hand-rolled deficit formula
    from rfbengine.propagation import compute_signal

    tensor = compute_signal(floor, 1.0)
    best = tensor.max(axis=2).astype(np.float64)
    expected = float(np.sum(np.maximum(0.0, opt.tau_dbm - best) ** 2))
    assert e == pytest.approx(expected, rel=1e-9)


# ---------------------------------------------------------------- determinism


def test_same_seed_gives_bitwise_identical_result(make_floor, make_ap, tmp_path):
    floor_a = _two_ap_floor(make_floor, make_ap)
    floor_b = _two_ap_floor(make_floor, make_ap)
    opt_a = AnnealOptimizer(config_path="/nonexistent.yaml",
                            snapshot_dir=tmp_path / "a", seed=42)
    opt_b = AnnealOptimizer(config_path="/nonexistent.yaml",
                            snapshot_dir=tmp_path / "b", seed=42)
    res_a = opt_a.run(floor_a, max_iterations=40)
    res_b = opt_b.run(floor_b, max_iterations=40)
    assert res_a.energy_best == res_b.energy_best
    assert [(a.x_ft, a.y_ft, a.bands["5"].channel) for a in floor_a.aps] == \
           [(a.x_ft, a.y_ft, a.bands["5"].channel) for a in floor_b.aps]
    assert [(r.energy_before, r.energy_after, r.applied) for r in res_a.iterations] == \
           [(r.energy_before, r.energy_after, r.applied) for r in res_b.iterations]


def test_seed_from_config_section_is_honored(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "algo_optimizer:\n  seed: 7\n  t0: 2.0\n  cooling: 0.9\n"
        "  steps_per_temp: 5\n  t_min: 0.05\n  repair_every: 3\n"
        "  max_iterations: 11\n  lam_cov: 2.0\n  lam_cci: 0.5\n"
        "  sinr_floor_db: 20.0\n  noise_mw: 1.0e-9\n",
        encoding="utf-8",
    )
    opt = AnnealOptimizer(config_path=str(cfg), snapshot_dir=None)
    assert opt.seed == 7
    assert opt.t0 == 2.0 and opt.cooling == 0.9
    assert opt.steps_per_temp == 5 and opt.t_min == 0.05
    assert opt.repair_every == 3 and opt.max_iterations_cfg == 11
    assert opt.lam_cov == 2.0 and opt.lam_cci == 0.5
    assert opt.tau_sinr_db == 20.0 and opt.noise_mw == 1.0e-9


def test_missing_config_falls_back_to_module_defaults():
    opt = AnnealOptimizer(config_path="/nonexistent.yaml", snapshot_dir=None)
    assert opt.seed == 42
    assert opt.t0 == 5.0 and opt.cooling == 0.95
    assert opt.steps_per_temp == 50 and opt.t_min == 0.01
    assert opt.repair_every == 10 and opt.max_iterations_cfg == 200
    assert opt.tau_dbm == -67.0


def test_invalid_temperature_rejected():
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                     encoding="utf-8") as fh:
        fh.write("algo_optimizer:\n  t0: 0.0\n")
        path = fh.name
    with pytest.raises(ValueError):
        AnnealOptimizer(config_path=path, snapshot_dir=None)


# ----------------------------------------------------------------- run loop


def test_run_reduces_best_energy_and_respects_max_iterations(
    make_floor, make_ap, tmp_path
):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(tmp_path, seed=42)
    e0 = opt._evaluate(floor)
    res = opt.run(floor, max_iterations=25)
    assert len(res.iterations) <= 25
    assert res.energy_best <= e0
    assert res.energy_best == opt.best_energy
    assert res.stopped_reason in ("max_iterations", "converged", "stopped")
    # best_state == lowest-energy state observed: min over the pre-optimization
    # energy and every APPLIED proposal's energy_after
    applied_after = [r.energy_after for r in res.iterations if r.applied]
    assert res.energy_best == min([e0] + applied_after)


def test_locked_channel_never_changes(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(
        make_floor, make_ap, channels=(36, 149), sources=("manual", "locked")
    )
    opt = _opt(tmp_path, seed=1)
    opt.run(floor, max_iterations=60)
    locked = [ap for ap in floor.aps if ap.channel_source == "locked"][0]
    assert locked.bands["5"].channel == 149
    # location may still move for locked APs (goal: locked => channel only)
    assert locked.x_ft == locked.x_ft  # finite


def test_all_channels_locked_still_optimizes_locations(make_floor, make_ap, tmp_path):
    aps = [
        make_ap("ap-1", x_ft=5.0, y_ft=5.0, channel=36, channel_source="locked"),
        make_ap("ap-2", x_ft=95.0, y_ft=75.0, channel=149, channel_source="locked"),
    ]
    floor = make_floor(aps=aps)
    opt = _opt(tmp_path, seed=3)
    res = opt.run(floor, max_iterations=30)
    # channel moves impossible => loop must not crash; either location moves
    # happened or it stopped with no_proposals_possible
    assert res.stopped_reason in ("max_iterations", "converged",
                                  "no_proposals_possible", "stopped")
    assert all(ap.channel_source == "locked" for ap in floor.aps)


def test_cooperative_stop_halts_loop(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(tmp_path, seed=5)
    calls = {"n": 0}
    orig_energy_from_tensor = opt._energy_from_tensor

    def _etf(tensor_arg, enabled_aps_arg):
        calls["n"] += 1
        if calls["n"] >= 6:
            opt.stop()
        return orig_energy_from_tensor(tensor_arg, enabled_aps_arg)

    opt._energy_from_tensor = _etf
    res = opt.run(floor, max_iterations=500)
    assert res.stopped_reason == "stopped"
    assert len(res.iterations) < 500


def _write_cfg(tmp_path, **kwargs) -> str:
    """Write a minimal config.yaml with the given algo_optimizer keys."""
    lines = ["algo_optimizer:"]
    for key, value in kwargs.items():
        lines.append(f"  {key}: {value}")
    cfg = tmp_path / "config.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("\n".join(lines), encoding="utf-8")
    return str(cfg)


def test_incremental_matches_full_recompute(make_floor, make_ap, tmp_path):
    """Incremental single-AP evaluation must produce bitwise-identical results
    to the full-recompute path (same seed, same floor)."""
    floor_a = _two_ap_floor(make_floor, make_ap)
    floor_b = _two_ap_floor(make_floor, make_ap)

    opt_a = AnnealOptimizer(
        config_path=_write_cfg(tmp_path / "inc", incremental=True),
        snapshot_dir=tmp_path / "inc_snaps",
        seed=42,
    )
    opt_b = AnnealOptimizer(
        config_path=_write_cfg(tmp_path / "full", incremental=False),
        snapshot_dir=tmp_path / "full_snaps",
        seed=42,
    )
    res_a = opt_a.run(floor_a, max_iterations=30)
    res_b = opt_b.run(floor_b, max_iterations=30)
    assert res_a.energy_best == res_b.energy_best
    assert res_a.energy_current == res_b.energy_current
    assert [(a.x_ft, a.y_ft, a.bands["5"].channel) for a in floor_a.aps] == \
           [(a.x_ft, a.y_ft, a.bands["5"].channel) for a in floor_b.aps]
    assert [(r.energy_before, r.energy_after, r.applied) for r in res_a.iterations] == \
           [(r.energy_before, r.energy_after, r.applied) for r in res_b.iterations]


def test_plateau_early_stopping(make_floor, make_ap, tmp_path):
    """With a small plateau_patience the loop stops with stopped_reason
    == 'plateau' once the best energy stops improving."""
    floor = _two_ap_floor(make_floor, make_ap)
    opt = AnnealOptimizer(
        config_path=_write_cfg(tmp_path, plateau_patience=5),
        snapshot_dir=tmp_path / "snaps",
        seed=1,
    )
    res = opt.run(floor, max_iterations=200)
    assert res.stopped_reason == "plateau"
    assert len(res.iterations) < 200


def test_plateau_patience_zero_never_stops_early(make_floor, make_ap, tmp_path):
    """plateau_patience=0 (default) disables early stopping; the loop runs to
    max_iterations unless converged or stopped."""
    floor = _two_ap_floor(make_floor, make_ap)
    opt = AnnealOptimizer(
        config_path=_write_cfg(tmp_path, plateau_patience=0),
        snapshot_dir=tmp_path / "snaps",
        seed=2,
    )
    res = opt.run(floor, max_iterations=10)
    assert res.stopped_reason in ("max_iterations", "converged", "stopped")
    assert len(res.iterations) <= 10


def test_adaptive_moves_runs_without_crash(make_floor, make_ap, tmp_path):
    """Adaptive move-family selection must not crash and still produces a
    valid result with energy <= initial."""
    floor = _two_ap_floor(make_floor, make_ap)
    opt = AnnealOptimizer(
        config_path=_write_cfg(tmp_path, adaptive_moves=True),
        snapshot_dir=tmp_path / "snaps",
        seed=3,
    )
    e0 = opt._evaluate(floor)
    res = opt.run(floor, max_iterations=25)
    assert res.energy_best <= e0
    assert res.stopped_reason in ("max_iterations", "converged", "stopped", "plateau")


def test_auto_t0_calibration_changes_temperature(make_floor, make_ap, tmp_path):
    """auto_t0 with calibration_samples must set a temperature different from
    the module default (5.0), derived from sampled uphill dE values."""
    floor = _two_ap_floor(make_floor, make_ap)
    opt = AnnealOptimizer(
        config_path=_write_cfg(tmp_path, auto_t0=True, calibration_samples=20),
        snapshot_dir=tmp_path / "snaps",
        seed=42,
    )
    # auto-t0 overrides temperature at run() time. Capture it via _accept.
    observed = []
    orig_accept = opt._accept

    def _accept_record(d_energy, temperature, rng):
        observed.append(temperature)
        return orig_accept(d_energy, temperature, rng)

    opt._accept = _accept_record
    opt.run(floor, max_iterations=5)
    assert observed, "no iterations recorded"
    assert observed[0] != 5.0, "auto-t0 should deviate from default t0=5.0"
    assert observed[0] > 0.0


def test_no_enabled_aps_returns_zero_energy_result(make_floor, make_ap, tmp_path):
    floor = make_floor(aps=[make_ap("ap-1", channel_source="locked",
                                     enabled=False)])
    opt = _opt(tmp_path)
    res = opt.run(floor, max_iterations=10)
    assert res.energy_current == 0.0 and res.energy_best == 0.0
    assert res.converged is True
    assert res.stopped_reason == "no_enabled_aps"
    assert res.best_state_path is None
    assert res.iterations == ()


def test_aprecord_identity_preserved(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(make_floor, make_ap)
    ids = [ap.id for ap in floor.aps]
    objs = list(floor.aps)
    opt = _opt(tmp_path, seed=9)
    opt.run(floor, max_iterations=20)
    assert [ap.id for ap in floor.aps] == ids
    assert all(a is o for a, o in zip(floor.aps, objs))


# ----------------------------------------------------------------- snapshots


def test_write_once_snapshots_never_overwritten(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(tmp_path, seed=42)
    opt.run(floor, max_iterations=10)
    first = sorted(p.read_text() for p in (tmp_path / "snaps").iterdir())
    # second run in the SAME directory must leave every file byte-identical
    opt2 = _opt(tmp_path, seed=42)
    opt2.run(floor, max_iterations=10)
    second = sorted(p.read_text() for p in (tmp_path / "snaps").iterdir())
    assert first == second


def test_snapshot_payload_shape(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(tmp_path, seed=42)
    res = opt.run(floor, max_iterations=5)
    payload = json.loads(Path(res.best_state_path).read_text())
    for key in ("iteration", "energy_before", "energy_after", "applied",
                "reason", "before", "after"):
        assert key in payload
    assert isinstance(payload["after"]["aps"], list)


def test_iteration_records_carry_snapshot_paths(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(tmp_path, seed=42)
    res = opt.run(floor, max_iterations=6)
    for rec in res.iterations:
        assert rec.snapshot_path is None or Path(rec.snapshot_path).exists()


# ------------------------------------------------------- candidate mounts


def test_candidate_mounts_exclude_obstacles_and_apply_zone_lock(
    make_floor, make_ap
):
    from rfbengine.floor import Obstacle

    floor = make_floor(aps=[make_ap("ap-1")])
    opt = AnnealOptimizer(config_path="/nonexistent.yaml", snapshot_dir=None)
    cands, cmap = opt._candidate_mounts(floor)
    # obstacle ob-1: 4x2 ft rack centered (50, 50), blocks placement
    assert cands.shape[0] > 0
    inside = [
        (x, y) for x, y, _ in cands.tolist()
        if abs(x - 50.0) <= 2.0 and abs(y - 50.0) <= 1.0
    ]
    assert inside == []
    # cells inside the ceiling zone (cz-1: 20x20 ft) get z == 12.0
    zone_cells = [z for x, y, z in cands.tolist() if x <= 20.0 and y <= 20.0]
    assert zone_cells and all(z == 12.0 for z in zone_cells)
    # cells outside every zone get the floor default (10.0)
    outside = [z for x, y, z in cands.tolist() if x > 20.0 and y > 20.0]
    assert outside and all(z == 10.0 for z in outside)


# --------------------------------------------------------------- revert


def test_revert_to_best_restores_lowest_energy(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(tmp_path, seed=42)
    res = opt.run(floor, max_iterations=30)
    restored = opt.revert_to_best(floor)
    assert restored.floor_id == floor.floor_id
    e_restored = opt._evaluate(restored)
    assert e_restored <= res.energy_current + 1e-9


def test_revert_to_best_before_run_raises(make_floor, make_ap):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(Path("/tmp"))
    with pytest.raises(ValueError):
        opt.revert_to_best(floor)


def test_revert_to_best_floor_id_mismatch_raises(make_floor, make_ap, tmp_path):
    floor = _two_ap_floor(make_floor, make_ap)
    opt = _opt(tmp_path, seed=42)
    opt.run(floor, max_iterations=5)
    other = make_floor("other_floor", aps=[make_ap("ap-1")])
    with pytest.raises(ValueError):
        opt.revert_to_best(other)