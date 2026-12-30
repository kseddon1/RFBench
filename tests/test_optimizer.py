# SPDX-License-Identifier: MIT
"""RFBench M3 — VLM optimization loop tests (Agent H).

Spec §13: mock the VLMProposer (FakeProposer below implements the pinned
``rfbengine.vlm.VLMProposer`` ABC); NO real LLM call, NO sockets, NO PyQt6
import at module level (collection-time poisoning rule — this file stays
engine-style and headless).

Coverage per the task manifest: validator rejection matrix (caps, unknown AP,
bounds, obstacle point-in-polygon, channel lock, catalog validity, rotation
range, tx bounds — each rejects BEFORE scoring with no score change), the
min-delta scoring gate (rollback below / apply above), best_state one-click
revert restoring floor JSON + tensor bitwise, snapshot write-once immutability,
iteration-count and convergence stop conditions, channel-lock enforcement in
the loop, PHY-only est_phy_mbps refresh, and the apply path mutating the floor
in memory only (bundle untouched).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
from pathlib import Path

import pytest
import yaml

from rfbengine.channels import load_default_catalog
from rfbengine.floor import APRecord, FloorDesign, Obstacle
from rfbengine.metrics import estimate_phy_mbps, metrics_packet
from rfbengine.optimizer import (
    IterationRecord,
    OptimizationResult,
    VLMFitLoop,
    refresh_est_phy_mbps,
    validate_proposal,
)
from rfbengine.propagation import compute_signal
from rfbengine.scoring import ScoringWeights, score
from rfbengine.vlm import (
    ProposalError,
    VLMConstraints,
    VLMProposal,
    VLMProposer,
)

from tests.rf_core_fixtures import make_ap_record, make_rf_floor

# ---------------------------------------------------------------- doubles


class FakeProposer(VLMProposer):
    """Scripted proposer implementing the pinned ABC. No network, ever.

    ``script`` is either a list (item per call, repeated last item when the
    list is exhausted is NOT done — index errors surface test bugs loudly) or
    a callable ``f(call_number) -> VLMProposal | Exception``. Items that are
    exceptions are raised (e.g. ProposalError). Every call is recorded.
    """

    def __init__(self, script):
        self._script = script
        self.calls: list = []

    def propose(self, render_png, metrics, constraints):
        self.calls.append(
            {"render_png": render_png, "metrics": metrics, "constraints": constraints}
        )
        n = len(self.calls)
        item = self._script[n - 1] if isinstance(self._script, list) else self._script(n)
        if isinstance(item, BaseException):
            raise item
        return item


def proposal(moves=(), rotations=(), channels=(), powers=()):
    return VLMProposal(
        ap_moves=tuple(moves),
        rotation_changes=tuple(rotations),
        channel_reassignments=tuple(channels),
        power_changes=tuple(powers),
    )


def constraints_for(floor: FloorDesign, locked=frozenset()) -> VLMConstraints:
    cal = floor.calibration
    return VLMConstraints(
        floor_width_ft=float(cal.width_px) * float(cal.feet_per_pixel),
        floor_height_ft=float(cal.height_px) * float(cal.feet_per_pixel),
        locked_ap_ids=frozenset(locked),
        tx_bounds_dbm=(-100.0, 60.0),
        allowed_bands=("2.4", "5", "6"),
    )


def write_config(tmp_path: Path, data: dict) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


CATALOG = load_default_catalog()

# blocking rack: center (50, 37.5), 8 x 4 ft, material metal_stud
BLOCKING_RACK = Obstacle(
    id="ob-rack", type="rack", x_ft=50.0, y_ft=37.5, width_ft=8.0, height_ft=4.0,
    rotation_deg=0.0, material_id="metal_stud", blocks_ap_placement=True,
)
# open obstacle the validator must NOT reject on: blocks_ap_placement=False
OPEN_OBSTACLE = Obstacle(
    id="ob-open", type="other", x_ft=10.0, y_ft=60.0, width_ft=6.0, height_ft=6.0,
    rotation_deg=0.0, material_id=None, blocks_ap_placement=False,
)


def make_floor_2ap() -> FloorDesign:
    """100 x 75 ft extent (400x300 px @ 0.25 ft/px); two 5 GHz APs + obstacles."""
    aps = [
        make_ap_record("ap-1", x_ft=10.0, y_ft=10.0, band="5", channel=36),
        make_ap_record("ap-2", x_ft=90.0, y_ft=65.0, band="5", channel=36),
    ]
    return make_rf_floor(aps, walls=[], obstacles=[BLOCKING_RACK, OPEN_OBSTACLE])


def initial_score(floor: FloorDesign, cutoff: float = -67.0) -> float:
    tensor = compute_signal(floor, 1.0)
    return score(metrics_packet(tensor, floor, cutoff), ScoringWeights())


# ---------------------------------------------------------------- validator: caps & shapes


@pytest.mark.parametrize(
    "field,cap,over",
    [
        ("ap_moves", 3, 4),
        ("channel_reassignments", 1, 2),
        ("power_changes", 2, 3),
        ("rotation_changes", 3, 4),
    ],
)
def test_validator_rejects_over_cap(field, cap, over):
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    kwargs = {}
    if field == "ap_moves":
        kwargs["moves"] = [("ap-1", 10.0, 10.0), ("ap-2", 20.0, 20.0),
                           ("ap-1", 30.0, 30.0), ("ap-2", 40.0, 40.0)]
    elif field == "channel_reassignments":
        kwargs["channels"] = [["ap-1", "5", 100], ["ap-2", "5", 44]]
    elif field == "power_changes":
        kwargs["powers"] = [("ap-1", 1.0), ("ap-2", 1.0), ("ap-1", -1.0)]
    else:
        kwargs["rotations"] = [("ap-1", 90.0), ("ap-2", 90.0),
                               ("ap-1", 180.0), ("ap-2", 270.0)]
    issues = validate_proposal(proposal(**kwargs), floor, cons, CATALOG)
    assert issues, f"{field} over cap must produce issues"
    assert any("cap" in i for i in issues)


def test_validator_accepts_valid_proposal():
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    p = proposal(
        moves=[("ap-1", 20.0, 20.0)],            # in extent, clear of obstacles
        rotations=[("ap-1", 90.0)],               # 0..359
        channels=[["ap-2", "5", 100]],            # 5 GHz ch 100 is catalog-valid
        powers=[("ap-1", 5.0)],                   # 20 + 5 = 25 <= 60
    )
    assert validate_proposal(p, floor, cons, CATALOG) == []


def test_validator_rejects_unknown_ap_id():
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    for kwargs in (
        {"moves": [("ghost", 10.0, 10.0)]},
        {"channels": [["ghost", "5", 100]]},
        {"rotations": [("ghost", 90.0)]},
        {"powers": [("ghost", 1.0)]},
    ):
        issues = validate_proposal(proposal(**kwargs), floor, cons, CATALOG)
        assert issues and any("unknown AP" in i for i in issues), kwargs


def test_validator_rejects_malformed_entries():
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    cases = [
        proposal(moves=[("ap-1", 10.0)]),                      # length 2
        proposal(moves=["not-a-sequence"]),                      # not a sequence
        proposal(moves=[("ap-1", 1.0, 2.0, 3.0)]),               # length 4
        proposal(channels=[("ap-1", 100)]),                      # length 2 -> malformed now (expects [ap_id, band, channel])
        proposal(rotations=[("ap-1",)]),                          # length 1
        proposal(powers=[("ap-1",)]),                             # length 1
    ]
    for p in cases:
        issues = validate_proposal(p, floor, cons, CATALOG)
        assert issues and any("malformed" in i for i in issues), p


def test_validator_rejects_non_finite_and_non_numeric_coords():
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    for bad in (float("nan"), float("inf"), "abc", None):
        issues = validate_proposal(
            proposal(moves=[("ap-1", bad, 10.0)]), floor, cons, CATALOG
        )
        assert issues, bad
    issues = validate_proposal(
        proposal(powers=[("ap-1", float("nan"))]), floor, cons, CATALOG
    )
    assert issues
    issues = validate_proposal(
        proposal(rotations=[("ap-1", float("nan"))]), floor, cons, CATALOG
    )
    assert issues


# ---------------------------------------------------------------- validator: bounds & obstacles


@pytest.mark.parametrize(
    "x,y,ok",
    [(-1.0, 10.0, False), (101.0, 10.0, False), (10.0, -1.0, False),
     (10.0, 76.0, False), (100.0, 75.0, True), (0.0, 0.0, True)],
)
def test_validator_position_bounds(x, y, ok):
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    issues = validate_proposal(proposal(moves=[("ap-1", x, y)]), floor, cons, CATALOG)
    if ok:
        assert issues == []
    else:
        assert issues and any("outside floor extent" in i for i in issues)


def test_validator_rejects_blocking_obstacle_allows_open_one():
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    # inside the blocking rack (center 50,37.5 — 8x4 ft) -> rejected
    issues = validate_proposal(proposal(moves=[("ap-1", 50.0, 37.5)]), floor, cons, CATALOG)
    assert issues and any("blocking obstacle" in i for i in issues)
    # inside the OPEN obstacle (blocks_ap_placement=False) -> allowed
    assert validate_proposal(proposal(moves=[("ap-1", 10.0, 60.0)]), floor, cons, CATALOG) == []


def test_validator_rotated_obstacle_point_in_polygon():
    ob = Obstacle(
        id="ob-rot", type="rack", x_ft=50.0, y_ft=37.5, width_ft=8.0, height_ft=4.0,
        rotation_deg=45.0, material_id=None, blocks_ap_placement=True,
    )
    floor = make_rf_floor([make_ap_record("ap-1")], obstacles=[ob])
    cons = constraints_for(floor)
    # center of a rotated rectangle is inside regardless of rotation
    issues = validate_proposal(proposal(moves=[("ap-1", 50.0, 37.5)]), floor, cons, CATALOG)
    assert issues and any("blocking obstacle" in i for i in issues)
    # a point 10 ft to the right is outside the 8x4 rotated rect (half-diagonal ~4.47)
    assert validate_proposal(proposal(moves=[("ap-1", 60.0, 37.5)]), floor, cons, CATALOG) == []


# ---------------------------------------------------------------- validator: locks, catalog, rotation, tx


def test_validator_channel_lock_enforcement():
    floor = make_floor_2ap()
    floor.aps[1].channel_source = "locked"
    cons = constraints_for(floor)
    # locked AP reassignment -> rejected (floor-state check)
    issues = validate_proposal(proposal(channels=[["ap-2", "5", 100]]), floor, cons, CATALOG)
    assert issues and any("locked" in i for i in issues)
    # manual AP reassignment to a catalog-valid channel -> fine
    assert validate_proposal(proposal(channels=[["ap-1", "5", 100]]), floor, cons, CATALOG) == []
    # constraints.locked_ap_ids is honored even if the floor record says manual
    cons2 = constraints_for(floor, locked={"ap-1"})
    issues = validate_proposal(proposal(channels=[["ap-1", "5", 100]]), floor, cons2, CATALOG)
    assert issues and any("locked" in i for i in issues)


def test_validator_catalog_validity():
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    # 5 GHz ch 999 does not exist -> rejected
    issues = validate_proposal(proposal(channels=[["ap-1", "5", 999]]), floor, cons, CATALOG)
    assert issues and any("not valid in the catalog" in i for i in issues)
    # band-qualified channel validity: ("2.4", 11) valid on 2.4 GHz; ("2.4", 36) not.
    ap24 = make_ap_record("ap-3", band="2.4", channel=1, width_mhz=20)
    floor2 = make_rf_floor([ap24])
    cons2 = constraints_for(floor2)
    assert validate_proposal(proposal(channels=[["ap-3", "2.4", 11]]), floor2, cons2, CATALOG) == []
    issues = validate_proposal(proposal(channels=[["ap-3", "2.4", 36]]), floor2, cons2, CATALOG)
    assert issues  # 36 is not a valid 2.4 GHz channel


def test_validator_rotation_range():
    floor = make_floor_2ap()
    cons = constraints_for(floor)
    for bad in (400.0, -5.0, 360.0, 1e9):
        issues = validate_proposal(proposal(rotations=[("ap-1", bad)]), floor, cons, CATALOG)
        assert issues and any("outside 0..359" in i for i in issues), bad
    # boundaries 0 and 359 are inclusive
    assert validate_proposal(proposal(rotations=[("ap-1", 0.0), ("ap-2", 359.0)]),
                             floor, cons, CATALOG) == []


def test_validator_tx_bounds():
    floor = make_floor_2ap()  # ap tx_power_dbm = 20.0, bounds [-100, 60]
    cons = constraints_for(floor)
    issues = validate_proposal(proposal(powers=[("ap-1", 50.0)]), floor, cons, CATALOG)
    assert issues and any("outside bounds" in i for i in issues)  # 70 > 60
    issues = validate_proposal(proposal(powers=[("ap-1", -200.0)]), floor, cons, CATALOG)
    assert issues and any("outside bounds" in i for i in issues)  # -180 < -100
    # inclusive boundaries: +40 -> exactly 60, -120 -> exactly -100
    assert validate_proposal(proposal(powers=[("ap-1", 40.0), ("ap-2", -120.0)]),
                             floor, cons, CATALOG) == []


# ---------------------------------------------------------------- loop: rejections never change the score


def test_run_validator_rejection_matrix_no_score_change(tmp_path):
    floor = make_floor_2ap()
    floor.aps[1].channel_source = "locked"
    before = copy.deepcopy(floor)
    score0 = initial_score(floor)
    script = [
        proposal(channels=[["ap-2", "5", 100]]),     # channel lock
        proposal(moves=[("ap-1", 50.0, 37.5)]),      # blocking obstacle
        proposal(moves=[("ap-1", -1.0, 10.0)]),      # out of bounds
        proposal(rotations=[("ap-1", 400.0)]),        # rotation range
        proposal(powers=[("ap-1", 500.0)]),          # tx bounds
        proposal(channels=[["ap-1", "5", 999]]),     # catalog
    ]
    proposer = FakeProposer(script)
    loop = VLMFitLoop(proposer, config_path=str(tmp_path / "missing.yaml"),
                      snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=len(script))
    assert len(result.iterations) == len(script)
    assert all(not r.applied for r in result.iterations)
    assert all("validator_rejected" in r.reason for r in result.iterations)
    assert all(r.score_after is None for r in result.iterations)  # rejected BEFORE scoring
    assert floor == before  # in-memory floor untouched
    assert result.score_current == result.score_best == pytest.approx(score0)
    # every iteration still produced a write-once snapshot (before == after)
    snaps = sorted((tmp_path / "snaps").glob("floor_*.json"))
    assert [p.name for p in snaps] == [f"floor_{i:04d}.json" for i in range(len(script) + 1)]
    payload = json.loads(snaps[1].read_text(encoding="utf-8"))
    assert payload["before"] == payload["after"]


def test_run_proposal_error_recorded_and_floor_untouched(tmp_path):
    floor = make_floor_2ap()
    before = copy.deepcopy(floor)
    proposer = FakeProposer([ProposalError("over cap") for _ in range(3)])
    loop = VLMFitLoop(proposer, config_path=str(tmp_path / "missing.yaml"),
                      snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=3)
    assert len(result.iterations) == 3
    assert all(not r.applied and r.reason.startswith("proposal_error") for r in result.iterations)
    assert all(r.score_after is None for r in result.iterations)
    assert floor == before
    assert not result.converged and result.stopped_reason == "max_iterations"


# ---------------------------------------------------------------- loop: scoring gate


def test_scoring_gate_rolls_back_below_min_delta(tmp_path):
    floor = make_floor_2ap()
    before = copy.deepcopy(floor)
    cfg = write_config(tmp_path, {"optimizer": {"min_delta_pct": 100000.0},
                                  "metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer([proposal(powers=[("ap-1", 40.0)]) for _ in range(2)])
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=2)
    assert floor == before  # rolled back: nothing applied
    assert all(not r.applied for r in result.iterations)
    # the candidate WAS scored (gate ran) even though it was rolled back
    assert all(r.score_after is not None for r in result.iterations)
    assert all(r.score_after > r.score_before for r in result.iterations)
    assert result.score_current == pytest.approx(initial_score(before, -30.0))


def test_scoring_gate_applies_above_min_delta(tmp_path):
    floor = make_floor_2ap()
    cfg = write_config(tmp_path, {"metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer([proposal(powers=[("ap-1", 40.0)]) for _ in range(2)])
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=2)
    # iteration 1 applies (+40 dB, 20 -> 60); iteration 2's +40 on the already
    # raised AP would exceed the 60 dBm tx bound and be validator-rejected.
    assert result.iterations[0].applied
    assert not result.iterations[1].applied and "validator_rejected" in result.iterations[1].reason
    applies = [r for r in result.iterations if r.applied]
    assert len(applies) == 1
    assert floor.aps[0].tx_power_dbm == pytest.approx(60.0)
    assert result.score_current >= applies[0].score_after


# ---------------------------------------------------------------- loop: best_state revert


def test_best_state_revert_restores_floor_json_and_tensor_bitwise(tmp_path):
    floor = make_floor_2ap()
    cfg = write_config(tmp_path, {"metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer(lambda n: proposal(powers=[("ap-1", 6.0), ("ap-2", 6.0)]))
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=2)
    assert all(r.applied for r in result.iterations)
    expected = copy.deepcopy(floor)  # monotone improvement => final state is best
    assert result.best_state_path is not None and os.path.exists(result.best_state_path)

    # wreck the working floor, then one-click revert
    for ap in floor.aps:
        ap.x_ft = 0.0
        ap.y_ft = 0.0
        ap.tx_power_dbm = -100.0
    reverted = loop.revert_to_best(floor)
    assert isinstance(reverted, FloorDesign)
    assert reverted is not floor
    assert [(ap.id, ap.x_ft, ap.y_ft, ap.tx_power_dbm) for ap in reverted.aps] == [
        (ap.id, ap.x_ft, ap.y_ft, ap.tx_power_dbm) for ap in expected.aps
    ]
    # tensor bitwise equality: restoring the floor JSON restores the tensor
    assert compute_signal(reverted, 1.0).tobytes() == compute_signal(expected, 1.0).tobytes()
    # the snapshot file itself carries the same floor JSON (audit trail)
    payload = json.loads(Path(result.best_state_path).read_text(encoding="utf-8"))
    assert payload["applied"] is True
    assert [a["x_ft"] for a in payload["after"]["aps"]] == [ap.x_ft for ap in expected.aps]


def test_revert_falls_back_to_in_memory_best_when_snapshot_file_gone(tmp_path):
    floor = make_floor_2ap()
    cfg = write_config(tmp_path, {"metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer(lambda n: proposal(powers=[("ap-1", 6.0)]))
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=1)
    assert result.best_state_path
    os.remove(result.best_state_path)
    reverted = loop.revert_to_best(floor)  # memory fallback, no raise
    assert reverted.aps[0].tx_power_dbm == floor.aps[0].tx_power_dbm


def test_revert_without_run_raises():
    loop = VLMFitLoop(FakeProposer([]), config_path="does-not-exist.yaml")
    with pytest.raises(ValueError):
        loop.revert_to_best(make_floor_2ap())


def test_revert_floor_id_mismatch_raises(tmp_path):
    floor = make_floor_2ap()
    other = dataclasses.replace(floor, floor_id="floor_2")
    proposer = FakeProposer([proposal(powers=[("ap-1", 6.0)])])
    loop = VLMFitLoop(proposer, config_path=str(tmp_path / "missing.yaml"),
                      snapshot_dir=tmp_path / "snaps")
    loop.run(floor, max_iterations=1)
    with pytest.raises(ValueError):
        loop.revert_to_best(other)


# ---------------------------------------------------------------- loop: snapshot immutability


def test_snapshot_write_once_never_overwritten(tmp_path):
    snaps = tmp_path / "snaps"
    floor_a = make_floor_2ap()
    proposer_a = FakeProposer([proposal(powers=[("ap-1", 6.0)])])
    loop_a = VLMFitLoop(proposer_a, config_path=str(tmp_path / "missing.yaml"), snapshot_dir=snaps)
    loop_a.run(floor_a, max_iterations=1)
    first = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(snaps.glob("floor_*.json"))}
    assert first  # something was written

    # second run, different proposer script, SAME directory: write-once holds
    floor_b = make_floor_2ap()
    proposer_b = FakeProposer(lambda n: proposal(channels=[("ap-1", 100)]))
    loop_b = VLMFitLoop(proposer_b, config_path=str(tmp_path / "missing.yaml"), snapshot_dir=snaps)
    loop_b.run(floor_b, max_iterations=3)
    second = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in sorted(snaps.glob("floor_*.json"))}
    # every file from the first run is byte-identical with an untouched mtime
    for name, value in first.items():
        assert second[name] == value, name
    assert set(second) >= set(first)

    # tamper with one file, run again: still never overwritten
    victim = snaps / "floor_0001.json"
    victim.write_bytes(b"tampered")
    loop_c = VLMFitLoop(FakeProposer([proposal(powers=[("ap-2", 6.0)])]),
                        config_path=str(tmp_path / "missing.yaml"), snapshot_dir=snaps)
    loop_c.run(make_floor_2ap(), max_iterations=2)
    assert victim.read_bytes() == b"tampered"


def test_snapshot_default_dir_is_cwd_relative_exports(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    floor = make_floor_2ap()
    loop = VLMFitLoop(FakeProposer([proposal(powers=[("ap-1", 6.0)])]),
                      config_path=str(tmp_path / "missing.yaml"))  # snapshot_dir=None
    result = loop.run(floor, max_iterations=1)
    default_dir = tmp_path / "exports" / ".best_state"
    assert loop.snapshot_dir == Path("exports") / ".best_state"
    assert result.best_state_path is not None
    assert Path(result.best_state_path).resolve().parent == default_dir
    assert sorted(p.name for p in default_dir.glob("floor_*.json")) == ["floor_0000.json", "floor_0001.json"]


# ---------------------------------------------------------------- loop: stop conditions


def test_max_iterations_stop_reason(tmp_path):
    floor = make_floor_2ap()
    cfg = write_config(tmp_path, {"metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer(lambda n: proposal(powers=[("ap-1", 6.0)]))
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=3)
    assert len(result.iterations) == 3
    assert [r.iteration for r in result.iterations] == [1, 2, 3]
    assert not result.converged
    assert result.stopped_reason == "max_iterations"
    assert all(r.applied for r in result.iterations)
    assert floor.aps[0].tx_power_dbm == pytest.approx(38.0)  # 20 + 3*6
    assert result.score_current >= result.iterations[-1].score_after


def test_convergence_stops_loop(tmp_path):
    floor = make_floor_2ap()
    cfg = write_config(tmp_path, {
        "optimizer": {"convergence_delta_pct": 1000.0},  # threshold = |score|*10
        "metrics": {"min_rssi_dbm": -30.0},
    })
    proposer = FakeProposer(lambda n: proposal(powers=[("ap-1", 6.0)]))
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=20)
    assert len(result.iterations) == 1  # first scored iteration converged the loop
    assert result.converged
    assert result.stopped_reason == "converged"


def test_stop_request_cancels_between_iterations(tmp_path):
    floor = make_floor_2ap()
    cfg = write_config(tmp_path, {"metrics": {"min_rssi_dbm": -30.0}})
    loop_holder = {}

    def script(n):
        loop_holder["loop"].stop()  # cooperative cancel from inside the loop run
        return proposal(powers=[("ap-1", 6.0)])

    loop = VLMFitLoop(FakeProposer(script), config_path=cfg, snapshot_dir=tmp_path / "snaps")
    loop_holder["loop"] = loop
    result = loop.run(floor, max_iterations=10)
    assert len(result.iterations) == 1
    assert result.stopped_reason == "stopped"
    assert not result.converged


# ---------------------------------------------------------------- loop: channel lock in the loop


def test_channel_lock_enforced_in_loop(tmp_path):
    floor = make_floor_2ap()
    floor.aps[1].channel_source = "locked"
    cfg = write_config(tmp_path, {"optimizer": {"min_delta_pct": 0.0}})
    proposer = FakeProposer([
        proposal(channels=[["ap-2", "5", 100]]),  # locked -> validator rejects
        proposal(channels=[["ap-1", "5", 100]]),  # manual -> applied, source=optimizer
    ])
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=2)
    assert not result.iterations[0].applied
    assert "locked" in result.iterations[0].reason
    assert result.iterations[1].applied
    assert floor.aps[0].bands["5"].channel == 100 and floor.aps[0].channel_source == "optimizer"
    assert floor.aps[1].bands["5"].channel == 36 and floor.aps[1].channel_source == "locked"
    # the proposer saw the lock in its constraints
    assert proposer.calls[0]["constraints"].locked_ap_ids == frozenset({"ap-2"})
    assert result.score_current >= result.score_best * 0.99  # channel lock kept the floor sane


# ---------------------------------------------------------------- loop: apply path & plumbing


def test_apply_path_mutates_floor_in_memory_only(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    floor = make_floor_2ap()
    ap1 = floor.aps[0]
    cfg = write_config(tmp_path, {"optimizer": {"min_delta_pct": 0.0},
                                  "metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer([proposal(moves=[("ap-1", 25.0, 25.0)],
                                      rotations=[("ap-1", 90.0)],
                                      powers=[("ap-1", 5.0)])])
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    loop.run(floor, max_iterations=1)
    # in-memory mutation, APRecord identity preserved for UI models
    assert floor.aps[0] is ap1
    assert ap1.x_ft == 25.0 and ap1.y_ft == 25.0
    assert ap1.rotation_deg == 90.0 and ap1.tx_power_dbm == pytest.approx(25.0)
    # bundle untouched: no .wsurvey anywhere under cwd
    assert list(Path(".").glob("**/*.wsurvey")) == []
    # snapshots exist only under the injected snapshot_dir
    assert sorted(p.name for p in (tmp_path / "snaps").glob("floor_*.json")) == \
        ["floor_0000.json", "floor_0001.json"]


def test_render_fn_plumbing(tmp_path):
    floor = make_floor_2ap()
    cfg = str(tmp_path / "missing.yaml")

    proposer = FakeProposer([proposal() for _ in range(2)])
    VLMFitLoop(proposer, render_fn=lambda f: b"\x89PNG-fake", config_path=cfg,
               snapshot_dir=tmp_path / "s1").run(floor, max_iterations=1)
    assert proposer.calls[0]["render_png"] == b"\x89PNG-fake"

    proposer = FakeProposer([proposal()])
    VLMFitLoop(proposer, render_fn=None, config_path=cfg,
               snapshot_dir=tmp_path / "s2").run(floor, max_iterations=1)
    assert proposer.calls[0]["render_png"] is None

    proposer = FakeProposer([proposal()])
    VLMFitLoop(proposer, render_fn=lambda f: None, config_path=cfg,
               snapshot_dir=tmp_path / "s3").run(floor, max_iterations=1)
    assert proposer.calls[0]["render_png"] is None
    # the proposer always receives the metrics packet and constraints
    assert isinstance(proposer.calls[0]["metrics"].ap_count, int)
    assert proposer.calls[0]["constraints"].floor_width_ft == 100.0


def test_config_defaults_and_custom(tmp_path):
    missing = VLMFitLoop(FakeProposer([]), config_path=str(tmp_path / "nope.yaml"))
    assert missing.min_delta_pct == 0.5
    assert missing.convergence_delta_pct == 0.1
    assert missing.max_iterations_cfg == 20
    assert missing.feet_per_cell == 1.0
    assert missing.min_rssi_dbm == -67.0
    assert missing.weights == ScoringWeights()
    assert (missing.max_ap_moves, missing.max_channel_reassignments,
            missing.max_power_changes, missing.max_rotation_changes) == (3, 1, 2, 3)

    cfg = write_config(tmp_path, {
        "optimizer": {"min_delta_pct": 7.5, "convergence_delta_pct": 2.5,
                      "max_iterations": 5, "max_ap_moves": 1},
        "grid": {"feet_per_cell": 2.0},
        "metrics": {"min_rssi_dbm": -80.0},
        "scoring": {"coverage_weight": 2.0, "cci_penalty": 0.25,
                    "roaming_bonus": 0.5, "ap_penalty": 0.1},
    })
    loop = VLMFitLoop(FakeProposer([]), config_path=cfg)
    assert loop.min_delta_pct == 7.5
    assert loop.convergence_delta_pct == 2.5
    assert loop.max_iterations_cfg == 5
    assert loop.max_ap_moves == 1
    assert loop.feet_per_cell == 2.0
    assert loop.min_rssi_dbm == -80.0
    assert loop.weights == ScoringWeights(2.0, 0.25, 0.5, 0.1)

    # malformed YAML falls back to defaults instead of exploding
    bad = tmp_path / "bad.yaml"
    bad.write_text("[unclosed: {", encoding="utf-8")
    fallback = VLMFitLoop(FakeProposer([]), config_path=str(bad))
    assert fallback.min_delta_pct == 0.5


def test_run_with_max_iterations_none_uses_config(tmp_path):
    cfg = write_config(tmp_path, {"optimizer": {"max_iterations": 2},
                                  "metrics": {"min_rssi_dbm": -30.0}})
    floor = make_floor_2ap()
    proposer = FakeProposer([proposal(powers=[("ap-1", 6.0)]) for _ in range(5)])
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=None)
    assert len(result.iterations) == 2


def test_empty_floor_loop_survives(tmp_path):
    floor = make_rf_floor([], walls=[])
    cfg = write_config(tmp_path, {"metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer([proposal() for _ in range(2)])
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=2)
    assert len(result.iterations) == 2
    assert result.score_current == 0.0
    assert proposer.calls[0]["metrics"].ap_count == 0


# ---------------------------------------------------------------- PHY-only refresh


def test_refresh_est_phy_mbps_phy_only_path(monkeypatch):
    import rfbengine.optimizer as opt_module

    ap = make_ap_record("ap-phy", band="5", width_mhz=20)
    snr = 25.0
    value = refresh_est_phy_mbps(ap, snr)
    expected = estimate_phy_mbps("5", 20, ap.spatial_streams, ap.guard_interval_us, snr)
    assert value == ap.est_phy_mbps == expected

    # PHY-only edits (NSS, GI) change the estimate; no tensor is involved
    ap.spatial_streams = 4
    refreshed = refresh_est_phy_mbps(ap, snr)
    assert refreshed > value
    assert refreshed == estimate_phy_mbps("5", 20, 4, ap.guard_interval_us, snr)
    ap.guard_interval_us = 1600
    assert refresh_est_phy_mbps(ap, snr) < refreshed

    # proof it never triggers an RF recompute: compute_signal is poisoned
    def boom(*args, **kwargs):
        raise AssertionError("RF recompute must not happen on a PHY-only refresh")

    monkeypatch.setattr(opt_module, "compute_signal", boom)
    assert refresh_est_phy_mbps(ap, snr) == \
        estimate_phy_mbps("5", 20, 4, 1600, snr)


# ---------------------------------------------------------------- result/record contracts


def test_result_and_record_contracts(tmp_path):
    floor = make_floor_2ap()
    cfg = write_config(tmp_path, {"metrics": {"min_rssi_dbm": -30.0}})
    proposer = FakeProposer(lambda n: proposal(powers=[("ap-1", 6.0)]))
    loop = VLMFitLoop(proposer, config_path=cfg, snapshot_dir=tmp_path / "snaps")
    result = loop.run(floor, max_iterations=2)
    assert isinstance(result, OptimizationResult)
    assert isinstance(result.iterations, tuple)
    assert all(isinstance(r, IterationRecord) for r in result.iterations)
    assert [r.iteration for r in result.iterations] == [1, 2]
    assert isinstance(result.best_state_path, str)
    assert isinstance(result.score_current, float) and isinstance(result.score_best, float)
    assert isinstance(result.converged, bool) and isinstance(result.stopped_reason, str)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.iterations[0].iteration = 99
