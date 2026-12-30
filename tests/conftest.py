# SPDX-License-Identifier: MIT
"""Shared pytest fixtures for RFBench engine tests.

Kept minimal: only geometry/floor builders shared across test modules.
Engine tests must run headless (no Qt, no display).
"""

from __future__ import annotations

import pytest

from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    CeilingZone,
    DEFAULT_CHANNEL,
    FloorDesign,
    Obstacle,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
    Wall,
)


@pytest.fixture
def make_calibration() -> object:
    """Factory for a valid Calibration with sensible defaults."""

    def _make(width_px: int = 1000, height_px: int = 800, feet_per_pixel: float = 0.1) -> Calibration:
        return Calibration(
            width_px=width_px,
            height_px=height_px,
            feet_per_pixel=feet_per_pixel,
            image_sha256="a" * 64,
            origin_anchor_ft=None,
        )

    return _make


@pytest.fixture
def make_ap() -> object:
    """Factory for a valid, enabled 5 GHz AP record."""

    def _make(ap_id: str = "ap-1", x_ft: float = 5.0, y_ft: float = 5.0, **overrides) -> APRecord:
        # Per-band radio model: every VALID_BANDS entry gets a BandConfig.
        # The ``band``/``channel``/``width_mhz``/``antenna_id`` overrides (if
        # present) apply to the named band (default "5"); every other band uses
        # its catalog default channel and 20 MHz width.
        target_band = str(overrides.pop("band", "5"))
        if target_band not in VALID_BANDS:
            raise ValueError(f"make_ap: band {target_band!r} not in {VALID_BANDS}")
        channel = overrides.pop("channel", None)
        width_mhz = overrides.pop("width_mhz", None)
        antenna_id = overrides.pop("antenna_id", None)
        bands: dict[str, BandConfig] = {}
        for b in VALID_BANDS:
            bands[b] = BandConfig(
                enabled=True,
                antenna_id=antenna_id if antenna_id is not None else "omni_dipole_2dbi",
                channel=channel if (channel is not None and b == target_band)
                else DEFAULT_CHANNEL[b],
                width_mhz=width_mhz if width_mhz is not None else 20,
            )
        fields = dict(
            id=ap_id,
            name=f"AP {ap_id}",
            enabled=True,
            x_ft=x_ft,
            y_ft=y_ft,
            mounting_height_ft=9.0,
            rotation_deg=0.0,
            pattern_plane="azimuth",
            tx_power_dbm=20.0,
            spatial_streams=2,
            guard_interval_us=800,
            est_phy_mbps=0.0,
            channel_source="manual",
            bands=bands,
        )
        fields.update(overrides)
        return APRecord(**fields)

    return _make


@pytest.fixture
def make_floor(make_calibration) -> object:
    """Factory for a valid FloorDesign with one wall, obstacle and zone."""

    def _make(floor_id: str = "floor_1", **overrides) -> FloorDesign:
        fields = dict(
            floor_id=floor_id,
            name="Main floor",
            calibration=make_calibration(),
            walls=[
                Wall(id="w-1", points_ft=[[0.0, 0.0], [100.0, 0.0]], material_id="drywall", snap="0/45/90"),
            ],
            obstacles=[
                Obstacle(
                    id="ob-1",
                    type="rack",
                    x_ft=50.0,
                    y_ft=50.0,
                    width_ft=4.0,
                    height_ft=2.0,
                    rotation_deg=0.0,
                    material_id="metal_stud",
                    blocks_ap_placement=True,
                ),
            ],
            ceiling_zones=[
                CeilingZone(
                    id="cz-1",
                    polygon_ft=[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
                    ceiling_height_ft=12.0,
                    z_order=0,
                ),
            ],
            aps=[],
            view_state=ViewState(),
            default_ceiling_height_ft=10.0,
        )
        fields.update(overrides)
        return FloorDesign(**fields)

    return _make


@pytest.fixture
def make_project(make_floor) -> object:
    """Factory for a valid ProjectDesign wrapping one floor."""

    def _make(site_name: str = "Test site", floors=None) -> ProjectDesign:
        if floors is None:
            floors = [make_floor()]
        return ProjectDesign(
            schema_version="1.3",
            site_name=site_name,
            created_at="2026-12-26T00:00:00",
            floors=floors,
        )

    return _make
