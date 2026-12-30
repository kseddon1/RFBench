# SPDX-License-Identifier: MIT
"""Tests for rfbengine.geometry — unit conversion, FSPL anchor, snapping,
point-in-polygon, segment intersection, hit-test distance.

All tests are headless: no Qt import may leak into sys.modules.
"""

from __future__ import annotations

import math
import sys

import pytest

from rfbengine.geometry import (
    FSPL_DISTANCE_EPS_FT,
    FT_PER_M,
    dbm_to_w,
    fspl_db,
    hit_test_distance,
    m_to_ft,
    point_in_polygon,
    polygon_area,
    segments_intersect,
    snap_angle_deg,
    ft_to_m,
)


class TestNoQt:
    def test_geometry_does_not_import_qt(self):
        # The engine must be importable with no Qt anywhere in the process.
        assert "PyQt6" not in sys.modules


class TestUnitConversion:
    def test_ft_per_m_constant(self):
        assert FT_PER_M == pytest.approx(0.3048)

    def test_ft_to_m(self):
        assert ft_to_m(1.0) == pytest.approx(0.3048)
        assert ft_to_m(0.0) == 0.0

    def test_m_to_ft(self):
        assert m_to_ft(0.3048) == pytest.approx(1.0)

    def test_round_trip(self):
        assert m_to_ft(ft_to_m(123.456)) == pytest.approx(123.456)

    def test_dbm_to_w_anchor(self):
        # 30 dBm = 1 W exactly (spec §4/§8 export formula).
        assert dbm_to_w(30.0) == pytest.approx(1.0)
        # 0 dBm = 1 mW.
        assert dbm_to_w(0.0) == pytest.approx(0.001)
        # -30 dBm = 1 µW.
        assert dbm_to_w(-30.0) == pytest.approx(1e-6)


class TestFSPL:
    def test_fspl_anchor_1m_2400mhz(self):
        # 1 m = 3.28084 ft; FSPL @ 2.4 GHz must be ~40.05 dB (spec §5).
        one_meter_ft = 1.0 / FT_PER_M  # 3.28084 ft
        assert fspl_db(one_meter_ft, 2400.0) == pytest.approx(40.05, abs=0.1)

    def test_fspl_anchor_explicit_ft(self):
        assert fspl_db(3.28084, 2400.0) == pytest.approx(40.05, abs=0.1)

    def test_fspl_distance_doubling_adds_6db(self):
        near = fspl_db(100.0, 5000.0)
        far = fspl_db(200.0, 5000.0)
        assert far - near == pytest.approx(20.0 * math.log10(2.0), abs=1e-9)

    def test_fspl_frequency_doubling_adds_6db(self):
        low = fspl_db(50.0, 2400.0)
        high = fspl_db(50.0, 4800.0)
        assert high - low == pytest.approx(20.0 * math.log10(2.0), abs=1e-9)

    def test_fspl_clamps_non_positive_distance(self):
        # Zero and negative distances clamp to the documented epsilon and
        # must return a finite value rather than raise or return -inf.
        zero = fspl_db(0.0, 2400.0)
        negative = fspl_db(-5.0, 2400.0)
        clamped = fspl_db(FSPL_DISTANCE_EPS_FT, 2400.0)
        assert math.isfinite(zero)
        assert zero == pytest.approx(clamped)
        assert negative == pytest.approx(clamped)

    def test_fspl_rejects_non_positive_frequency(self):
        with pytest.raises(ValueError):
            fspl_db(10.0, 0.0)
        with pytest.raises(ValueError):
            fspl_db(10.0, -2400.0)


class TestSnapAngle:
    @pytest.mark.parametrize(
        "angle,expected",
        [
            (0.0, 0.0),
            (10.0, 0.0),
            (22.0, 0.0),      # closer to 0 than 45
            (23.0, 45.0),     # closer to 45
            (45.0, 45.0),
            (67.0, 45.0),
            (68.0, 90.0),
            (90.0, 90.0),
            (134.0, 135.0),
            (180.0, 180.0),
            (270.0, 270.0),
            (350.0, 0.0),     # wraps to 0 family
            (-10.0, 0.0),     # negative angles normalize
            (370.0, 0.0),     # > 360 wraps
        ],
    )
    def test_snap_0_45_90(self, angle, expected):
        assert snap_angle_deg(angle) == pytest.approx(expected)

    def test_snap_mode_none_passes_through_normalized(self):
        assert snap_angle_deg(30.0, mode="none") == pytest.approx(30.0)
        assert snap_angle_deg(400.0, mode="none") == pytest.approx(40.0)

    def test_snap_unknown_mode_raises(self):
        with pytest.raises(ValueError):
            snap_angle_deg(10.0, mode="bogus")


class TestPointInPolygon:
    def test_inside_square(self):
        square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        assert point_in_polygon(5.0, 5.0, square) is True

    def test_outside_square(self):
        square = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]
        assert point_in_polygon(15.0, 5.0, square) is False
        assert point_in_polygon(-1.0, 5.0, square) is False

    def test_inside_convex_polygon(self):
        # A hexagon around the origin; interior point must test True.
        hexagon = [[math.cos(a), math.sin(a)] for a in
                   [i * math.pi / 3 for i in range(6)]]
        assert point_in_polygon(0.1, 0.05, hexagon) is True

    def test_degenerate_polygon_is_outside(self):
        assert point_in_polygon(0.0, 0.0, [[0.0, 0.0], [1.0, 1.0]]) is False


class TestPolygonArea:
    def test_square_area(self):
        square = [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]
        assert polygon_area(square) == pytest.approx(12.0)

    def test_area_independent_of_winding(self):
        cw = [[0.0, 0.0], [0.0, 3.0], [4.0, 3.0], [4.0, 0.0]]
        ccw = [[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]
        assert polygon_area(cw) == pytest.approx(polygon_area(ccw))

    def test_degenerate_area_zero(self):
        assert polygon_area([[0.0, 0.0], [1.0, 1.0]]) == 0.0


class TestSegmentsIntersect:
    def test_crossing_segments(self):
        assert segments_intersect([0, 0], [10, 10], [0, 10], [10, 0]) is True

    def test_disjoint_segments(self):
        assert segments_intersect([0, 0], [1, 0], [5, 5], [6, 5]) is False

    def test_touching_endpoints_counts(self):
        # Walls meeting at a shared corner must register as intersecting.
        assert segments_intersect([0, 0], [10, 0], [10, 0], [10, 10]) is True

    def test_collinear_overlap_counts(self):
        assert segments_intersect([0, 0], [10, 0], [5, 0], [15, 0]) is True

    def test_collinear_disjoint(self):
        assert segments_intersect([0, 0], [1, 0], [5, 0], [6, 0]) is False

    def test_t_junction(self):
        # Endpoint of one segment lands in the middle of another.
        assert segments_intersect([0, 0], [10, 0], [5, 5], [5, 0]) is True


class TestHitTestDistance:
    def test_point_on_segment(self):
        assert hit_test_distance(0, 0, 10, 0, 5, 0) == pytest.approx(0.0)

    def test_perpendicular_distance(self):
        assert hit_test_distance(0, 0, 10, 0, 5, 3) == pytest.approx(3.0)

    def test_beyond_endpoint_clamps_to_endpoint(self):
        # Query past the segment end: distance is to the endpoint, not the
        # infinite line.
        assert hit_test_distance(0, 0, 10, 0, 15, 0) == pytest.approx(5.0)

    def test_diagonal_segment(self):
        # Distance from (0, 5) to segment (0,0)-(10,10): projection lands at
        # t = 0.25 -> point (2.5, 2.5); distance = 5/sqrt(2).
        d = hit_test_distance(0, 0, 10, 10, 0, 5)
        assert d == pytest.approx(5.0 / math.sqrt(2.0))

    def test_query_beyond_segment_end_clamps(self):
        # Query (20, 0) vs segment (0,0)-(10,0): clamps to endpoint B.
        assert hit_test_distance(0, 0, 10, 0, 20, 0) == pytest.approx(10.0)

    def test_degenerate_segment(self):
        # Zero-length segment behaves as a point.
        assert hit_test_distance(0, 0, 0, 0, 3, 4) == pytest.approx(5.0)
