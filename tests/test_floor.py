# SPDX-License-Identifier: MIT
"""Tests for rfbengine.floor — data model, zone-lock rule, validation.

Zone-lock semantics under test (spec §6):
- AP inside a ceiling zone locks effective height to the zone height.
- Overlapping zones: smallest area wins.
- Equal-area overlap: highest z_order wins.
- Outside all zones: default_ceiling_height_ft.
- The lock is COMPUTED, never stored on the APRecord.
"""

from __future__ import annotations

import sys

import pytest

from rfbengine.floor import (
    BandConfig,
    CeilingZone,
    Obstacle,
    ProjectDesign,
    effective_mounting_height,
    validate_floor,
    validate_project,
)


class TestNoQt:
    def test_floor_does_not_import_qt(self):
        assert "PyQt6" not in sys.modules


class TestZoneLock:
    def test_ap_inside_zone_locks_to_zone_height(self, make_ap):
        zone = CeilingZone(
            id="z", polygon_ft=[[0, 0], [20, 0], [20, 20], [0, 20]],
            ceiling_height_ft=14.0, z_order=0,
        )
        ap = make_ap(x_ft=5.0, y_ft=5.0, mounting_height_ft=9.0)
        height, zone_id = effective_mounting_height(ap, [zone], 10.0)
        assert height == pytest.approx(14.0)
        assert zone_id == "z"

    def test_outside_all_zones_uses_default(self, make_ap):
        zone = CeilingZone(
            id="z", polygon_ft=[[0, 0], [10, 0], [10, 10], [0, 10]],
            ceiling_height_ft=14.0, z_order=0,
        )
        ap = make_ap(x_ft=50.0, y_ft=50.0)
        height, zone_id = effective_mounting_height(ap, [zone], 10.0)
        assert height == pytest.approx(10.0)
        assert zone_id is None

    def test_smallest_area_zone_wins(self, make_ap):
        # Big zone (10x10 = 100) fully contains small zone (2x2 = 4).
        big = CeilingZone(
            id="big", polygon_ft=[[0, 0], [10, 0], [10, 10], [0, 10]],
            ceiling_height_ft=20.0, z_order=5,
        )
        small = CeilingZone(
            id="small", polygon_ft=[[2, 2], [4, 2], [4, 4], [2, 4]],
            ceiling_height_ft=8.0, z_order=0,  # LOWER z_order but must win
        )
        ap = make_ap(x_ft=3.0, y_ft=3.0)
        height, zone_id = effective_mounting_height(ap, [big, small], 10.0)
        assert height == pytest.approx(8.0)
        assert zone_id == "small"

    def test_tie_broken_by_highest_z_order(self, make_ap):
        # Two zones with EQUAL area covering the AP; highest z_order wins.
        z_low = CeilingZone(
            id="low", polygon_ft=[[0, 0], [10, 0], [10, 10], [0, 10]],
            ceiling_height_ft=8.0, z_order=1,
        )
        z_high = CeilingZone(
            id="high", polygon_ft=[[5, 5], [15, 5], [15, 15], [5, 15]],
            ceiling_height_ft=9.0, z_order=7,
        )
        # Both have area 100; AP at (6, 6) is inside both.
        ap = make_ap(x_ft=6.0, y_ft=6.0)
        height, zone_id = effective_mounting_height(ap, [z_low, z_high], 10.0)
        assert height == pytest.approx(9.0)
        assert zone_id == "high"

        # Order of the zone list must not matter.
        height2, zone_id2 = effective_mounting_height(ap, [z_high, z_low], 10.0)
        assert height2 == pytest.approx(9.0)
        assert zone_id2 == "high"

    def test_zone_lock_is_computed_not_stored(self, make_ap):
        # The AP record's stored mounting_height_ft must be untouched after
        # the effective height is computed (spec §6: computed, never stored).
        zone = CeilingZone(
            id="z", polygon_ft=[[0, 0], [20, 0], [20, 20], [0, 20]],
            ceiling_height_ft=14.0, z_order=0,
        )
        ap = make_ap(x_ft=5.0, y_ft=5.0, mounting_height_ft=9.0)
        height, _ = effective_mounting_height(ap, [zone], 10.0)
        assert height == pytest.approx(14.0)
        assert ap.mounting_height_ft == pytest.approx(9.0)  # unchanged
        assert not hasattr(ap, "zone_id")
        assert not hasattr(ap, "locked_height_ft")

    def test_no_zones_always_default(self, make_ap):
        ap = make_ap()
        height, zone_id = effective_mounting_height(ap, [], 11.0)
        assert height == pytest.approx(11.0)
        assert zone_id is None

    def test_triangle_zone_area(self, make_ap):
        # Triangle zone with area 50; AP inside locks; outside falls to default.
        tri = CeilingZone(
            id="tri", polygon_ft=[[0, 0], [20, 0], [0, 20]],
            ceiling_height_ft=7.5, z_order=0,
        )
        inside = make_ap(ap_id="in", x_ft=2.0, y_ft=2.0)
        outside = make_ap(ap_id="out", x_ft=15.0, y_ft=15.0)
        assert effective_mounting_height(inside, [tri], 10.0)[0] == pytest.approx(7.5)
        assert effective_mounting_height(outside, [tri], 10.0)[0] == pytest.approx(10.0)


class TestValidateFloor:
    def test_valid_floor_has_no_problems(self, make_floor):
        assert validate_floor(make_floor()) == []

    def test_feet_per_pixel_non_positive(self, make_floor, make_calibration):
        floor = make_floor()
        floor.calibration = make_calibration(feet_per_pixel=0.0)
        problems = validate_floor(floor)
        assert any("feet_per_pixel" in p for p in problems)

        floor.calibration = make_calibration(feet_per_pixel=-0.1)
        problems = validate_floor(floor)
        assert any("feet_per_pixel" in p for p in problems)

    def test_rotation_out_of_range(self, make_floor, make_ap):
        floor = make_floor(aps=[make_ap(rotation_deg=360.0)])
        problems = validate_floor(floor)
        assert any("rotation_deg" in p for p in problems)

        floor = make_floor(aps=[make_ap(rotation_deg=-1.0)])
        problems = validate_floor(floor)
        assert any("rotation_deg" in p for p in problems)

        # Boundary values 0 and 359 are valid.
        floor = make_floor(aps=[make_ap(rotation_deg=0.0)])
        assert validate_floor(floor) == []
        floor = make_floor(aps=[make_ap(rotation_deg=359.0)])
        assert validate_floor(floor) == []

    def test_obstacle_rotation_out_of_range(self, make_floor):
        floor = make_floor()
        floor.obstacles = [
            Obstacle(id="ob", type="rack", x_ft=50, y_ft=50,
                     width_ft=2, height_ft=2, rotation_deg=400.0),
        ]
        problems = validate_floor(floor)
        assert any("rotation_deg" in p for p in problems)

    def test_band_enum_enforced(self, make_floor, make_ap):
        # Unknown band key in the per-band map is rejected by validation.
        ap = make_ap()
        ap.bands["4"] = BandConfig(enabled=True, antenna_id="", channel=1, width_mhz=20)
        floor = make_floor(aps=[ap])
        problems = validate_floor(floor)
        assert any("band" in p for p in problems)

        for good_band in ("2.4", "5", "6"):
            floor = make_floor(aps=[make_ap(band=good_band)])
            assert validate_floor(floor) == []

    def test_width_enum_enforced(self, make_floor, make_ap):
        floor = make_floor(aps=[make_ap(width_mhz=30)])
        problems = validate_floor(floor)
        assert any("width_mhz" in p for p in problems)

        for good_width in (20, 40, 80, 160):
            floor = make_floor(aps=[make_ap(width_mhz=good_width)])
            assert validate_floor(floor) == []

    def test_ap_inside_blocks_obstacle_is_problem(self, make_floor, make_ap):
        floor = make_floor()
        # Obstacle ob-1 is centered at (50, 50), 4x2 ft.
        floor.aps = [make_ap(x_ft=50.0, y_ft=50.0)]
        problems = validate_floor(floor)
        assert any("blocks AP placement" in p for p in problems)

        # Same position, but obstacle does not block placement: valid.
        floor.obstacles[0].blocks_ap_placement = False
        assert validate_floor(floor) == []

    def test_ap_near_obstacle_outside_is_valid(self, make_floor, make_ap):
        floor = make_floor()
        floor.aps = [make_ap(x_ft=50.0, y_ft=60.0)]  # 10 ft away in y
        assert validate_floor(floor) == []

    def test_rotated_obstacle_blocks_correctly(self, make_floor, make_ap):
        floor = make_floor()
        # 90-degree rotated rack: now 2 ft wide x 4 ft tall at (50, 50).
        floor.obstacles = [
            Obstacle(id="ob", type="rack", x_ft=50, y_ft=50,
                     width_ft=4, height_ft=2, rotation_deg=90.0),
        ]
        floor.aps = [make_ap(x_ft=50.0, y_ft=51.5)]  # inside after rotation
        problems = validate_floor(floor)
        assert any("blocks AP placement" in p for p in problems)

        floor.aps = [make_ap(x_ft=51.5, y_ft=50.0)]  # outside after rotation
        assert validate_floor(floor) == []

    def test_tx_power_bounds(self, make_floor, make_ap):
        floor = make_floor(aps=[make_ap(tx_power_dbm=1000.0)])
        problems = validate_floor(floor)
        assert any("tx_power_dbm" in p for p in problems)

        floor = make_floor(aps=[make_ap(tx_power_dbm=-200.0)])
        problems = validate_floor(floor)
        assert any("tx_power_dbm" in p for p in problems)

    def test_duplicate_ids_rejected(self, make_floor, make_ap):
        floor = make_floor(aps=[make_ap(ap_id="dup"), make_ap(ap_id="dup")])
        problems = validate_floor(floor)
        assert any("duplicate AP id" in p for p in problems)

    def test_missing_required_fields(self, make_floor):
        floor = make_floor()
        floor.floor_id = ""
        problems = validate_floor(floor)
        assert any("floor_id" in p for p in problems)

    def test_bad_ceiling_zone(self, make_floor):
        floor = make_floor()
        floor.ceiling_zones = [
            CeilingZone(id="cz", polygon_ft=[[0, 0], [5, 0]],  # only 2 points
                       ceiling_height_ft=10.0, z_order=0),
        ]
        problems = validate_floor(floor)
        assert any("polygon" in p for p in problems)


class TestValidateProject:
    def test_valid_project(self, make_project):
        assert validate_project(make_project()) == []

    def test_wrong_schema_version(self, make_project):
        project = make_project()
        project.schema_version = "2.0"
        problems = validate_project(project)
        assert any("schema_version" in p for p in problems)

        project.schema_version = 1.3  # must be the STRING "1.3"
        problems = validate_project(project)
        assert any("schema_version" in p for p in problems)

    def test_floor_problems_prefixed_with_floor_id(self, make_project, make_floor):
        floor = make_floor(floor_id="f1")
        floor.calibration.feet_per_pixel = 0.0
        project = make_project(floors=[floor])
        problems = validate_project(project)
        assert any(p.startswith("[f1]") for p in problems)

    def test_duplicate_floor_ids(self, make_project, make_floor):
        project = make_project(floors=[make_floor(floor_id="same"),
                                       make_floor(floor_id="same")])
        problems = validate_project(project)
        assert any("duplicate floor_id" in p for p in problems)

    def test_empty_site_name(self, make_project):
        project = make_project(site_name="")
        problems = validate_project(project)
        assert any("site_name" in p for p in problems)


class TestProjectDesignDefaults:
    def test_schema_version_default_is_string_13(self):
        project = ProjectDesign()
        assert project.schema_version == "1.3"
        assert isinstance(project.schema_version, str)
