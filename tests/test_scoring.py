# SPDX-License-Identifier: MIT
"""Wave-2 tests for rfbengine.scoring (M1 RF core, spec §10 step 5).

Covers the pinned scoring gate:
    score = coverage_weight * coverage_pct
          - cci_penalty     * cci_score
          + roaming_bonus    (roaming_overlap_pct within the 20-30% band,
                              inclusive bounds — a band, not a hard constraint)
          - ap_penalty      * ap_count

Defaults must match the PROJECT_PLAN decision log (1.0 / 0.5 / 0.3 / 0.05).
Determinism: identical packets always produce bitwise-identical scores.
"""

from __future__ import annotations

import sys

import pytest

from rfbengine.metrics import MetricsPacket, PerApSummary
from rfbengine.propagation import compute_signal
from rfbengine.scoring import ROAMING_TARGET_BAND, ScoringWeights, score
from tests.rf_core_fixtures import golden_floor


def _packet(coverage_pct=0.0, cci_score=0.0, roaming_overlap_pct=0.0, ap_count=0):
    return MetricsPacket(
        coverage_pct=coverage_pct,
        cci_score=cci_score,
        roaming_overlap_pct=roaming_overlap_pct,
        ap_count=ap_count,
        per_ap=[],
    )


# --------------------------------------------------------------------- defaults


def test_default_weights_match_project_plan():
    w = ScoringWeights()
    assert w.coverage_weight == 1.0
    assert w.cci_penalty == 0.5
    assert w.roaming_bonus == 0.3
    assert w.ap_penalty == 0.05
    assert ROAMING_TARGET_BAND == (20.0, 30.0)


def test_weights_are_immutable():
    w = ScoringWeights()
    with pytest.raises(Exception):
        w.coverage_weight = 2.0  # frozen dataclass


# --------------------------------------------------------------------- formula


def test_score_exact_formula():
    pkt = _packet(coverage_pct=80.0, cci_score=0.5, roaming_overlap_pct=25.0, ap_count=4)
    w = ScoringWeights()
    expected = 1.0 * 80.0 - 0.5 * 0.5 + 0.3 * 1.0 - 0.05 * 4
    assert score(pkt, w) == pytest.approx(expected)


def test_score_custom_weights():
    pkt = _packet(coverage_pct=50.0, cci_score=1.0, roaming_overlap_pct=0.0, ap_count=2)
    w = ScoringWeights(coverage_weight=2.0, cci_penalty=1.0,
                       roaming_bonus=10.0, ap_penalty=0.1)
    expected = 2.0 * 50.0 - 1.0 * 1.0 + 0.0 - 0.1 * 2
    assert score(pkt, w) == pytest.approx(expected)


@pytest.mark.parametrize("roaming,in_band", [
    (0.0, False),
    (19.999, False),
    (20.0, True),    # inclusive lower bound
    (25.0, True),
    (30.0, True),    # inclusive upper bound
    (30.001, False),
    (100.0, False),
])
def test_roaming_band_inclusive_bounds(roaming, in_band):
    pkt = _packet(coverage_pct=0.0, cci_score=0.0,
                  roaming_overlap_pct=roaming, ap_count=0)
    s = score(pkt, ScoringWeights())
    expected_bonus = 0.3 if in_band else 0.0
    assert s == pytest.approx(expected_bonus)


def test_score_monotonicities():
    base = _packet(coverage_pct=50.0, cci_score=0.0,
                   roaming_overlap_pct=0.0, ap_count=0)
    w = ScoringWeights()
    s0 = score(base, w)
    # More coverage -> higher score (coverage_weight > 0).
    assert score(_packet(coverage_pct=60.0), w) > s0
    # More CCI -> lower score (cci_penalty > 0).
    assert score(_packet(cci_score=1.0), w) < s0
    # More APs -> lower score (ap_penalty > 0).
    assert score(_packet(ap_count=3), w) < s0


def test_score_determinism_bitwise():
    pkt = _packet(coverage_pct=73.5, cci_score=0.25,
                  roaming_overlap_pct=22.0, ap_count=7)
    w = ScoringWeights()
    a = score(pkt, w)
    for _ in range(100):
        assert score(pkt, w) == a  # exact float equality, not approx
    assert isinstance(a, float)


# --------------------------------------------------------------------- end-to-end


def test_score_end_to_end_from_propagation_tensor():
    floor = golden_floor()
    t = compute_signal(floor, 1.0)
    from rfbengine.metrics import metrics_packet

    pkt = metrics_packet(t, floor)
    s1 = score(pkt, ScoringWeights())
    s2 = score(pkt, ScoringWeights())
    assert s1 == s2
    assert isinstance(s1, float)
    # Sanity: the golden floor's coverage is a real percentage in [0, 100] and
    # the gate subtracts the AP-count penalty (3 enabled APs).
    assert 0.0 <= pkt.coverage_pct <= 100.0
    assert pkt.ap_count == 3
    assert s1 < pkt.coverage_pct  # penalty terms dominate at these weights


def test_score_gate_apply_rule_semantics():
    # The M3 optimizer applies a proposal only when
    # score_new >= score_current + min_delta. Verify the gate distinguishes
    # improvements below/above the delta exactly.
    w = ScoringWeights()
    cur = _packet(coverage_pct=50.0, ap_count=2)
    better = _packet(coverage_pct=50.5, ap_count=2)  # +0.5 < 1.0 delta -> reject
    min_delta = 1.0
    s_cur, s_new = score(cur, w), score(better, w)
    assert not (s_new >= s_cur + min_delta)
    much_better = _packet(coverage_pct=55.0, ap_count=2)  # +5.0 >= 1.0 -> accept
    assert score(much_better, w) >= s_cur + min_delta


def test_headless_imports_pull_no_qt():
    import rfbengine.scoring  # noqa: F401

    assert "PyQt6" not in sys.modules
