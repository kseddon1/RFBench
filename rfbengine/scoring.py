# SPDX-License-Identifier: MIT
"""RFBench M1 wave 2 — deterministic NumPy scoring gate (spec §10 step 5).

    score = coverage_weight * coverage_pct
          - cci_penalty     * cci_score
          + roaming_bonus    (when roaming_overlap_pct is in the target band)
          - ap_penalty      * ap_count

Units are deliberately heterogeneous and pinned by the config defaults:
``coverage_pct`` and ``roaming_overlap_pct`` are percentages (0..100),
``cci_score`` is a 0..1 fraction, ``ap_count`` is an integer count. The
weights below compensate: coverage dominates (weight 1.0 on a 0..100 scale),
CCI is a mild 0..1 penalty, the roaming bonus is a flat award for landing in
the 20..30% target band (inclusive bounds — a band, not a hard constraint per
PROJECT_PLAN decision log), and the AP-count penalty is per radio.

Determinism: pure float arithmetic on immutable inputs; identical packets and
weights always produce bitwise-identical scores. No randomness, no I/O.
"""

from __future__ import annotations

from dataclasses import dataclass

from rfbengine.metrics import MetricsPacket

__all__ = ["ScoringWeights", "score", "ROAMING_TARGET_BAND"]

#: Target roaming-overlap band (percent), inclusive bounds. Spec §2 goal 3 /
#: §10 step 5: "roaming-overlap target-band bonus (20–30%)".
ROAMING_TARGET_BAND: tuple[float, float] = (20.0, 30.0)


@dataclass(frozen=True)
class ScoringWeights:
    """Scoring-gate weights; defaults match the pinned config.yaml keys."""

    coverage_weight: float = 1.0
    cci_penalty: float = 0.5
    roaming_bonus: float = 0.3
    ap_penalty: float = 0.05


def score(packet: MetricsPacket, weights: ScoringWeights) -> float:
    """Deterministic scoring gate (spec §10 step 5).

    ``score_new >= score_current + min_delta`` is the apply/rollback test used
    by the M3 optimizer loop; this function is the pure NumPy half of that gate.
    """
    lo, hi = ROAMING_TARGET_BAND
    in_band = 1.0 if lo <= packet.roaming_overlap_pct <= hi else 0.0
    return (
        weights.coverage_weight * packet.coverage_pct
        - weights.cci_penalty * packet.cci_score
        + weights.roaming_bonus * in_band
        - weights.ap_penalty * packet.ap_count
    )
