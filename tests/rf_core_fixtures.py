# SPDX-License-Identifier: MIT
"""Shared builders for the wave-2 RF core tests (test_propagation / test_metrics / test_scoring).

Plain functions, not pytest fixtures: each test module imports what it needs.
Everything here is deterministic — fixed coordinates, no randomness — so the
golden snapshot test in test_propagation.py can freeze exact bytes.
"""

from __future__ import annotations

from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    CeilingZone,
    DEFAULT_CHANNEL,
    FloorDesign,
    Obstacle,
    VALID_BANDS,
    ViewState,
    Wall,
)

# Antenna ids that exist in data/antennas.json (the conftest make_ap default
# "ant-omni" is a placeholder that the catalog does not know; propagation and
# metrics raise ValueError on unknown antenna ids, so tests use real ids).
OMNI = "omni_dipole_2dbi"
OMNI_6 = "omni_collinear_6dbi"
PATCH = "patch_90deg"
SECTOR = "sector_120deg"
YAGI = "yagi_30deg"

# Band/channel pairs valid per the catalog (2.4 GHz widths limited to [20, 40]).
BAND_CH = {"2.4": 1, "5": 36, "6": 5}


def make_ap_record(
    ap_id: str = "ap-1",
    x_ft: float = 5.0,
    y_ft: float = 5.0,
    band: str = "5",
    channel: int | None = None,
    width_mhz: int = 20,
    tx_power_dbm: float = 20.0,
    antenna_id: str = OMNI,
    rotation_deg: float = 0.0,
    enabled: bool = True,
    pattern_plane: str = "azimuth",
) -> APRecord:
    """Valid APRecord with real catalog antenna/channel defaults.

    Per-band radio model (spec §4): only the named ``band`` is enabled, with
    the given channel/width/antenna; the other two bands are disabled. This
    preserves the single-band-per-AP semantics the RF core tests rely on — one
    radio slice per enabled AP, ``tensor[..., 0]`` is the configured band.
    """
    if channel is None:
        channel = BAND_CH[band]
    bands: dict[str, BandConfig] = {}
    for b in VALID_BANDS:
        if b == band and enabled:
            bands[b] = BandConfig(
                enabled=True,
                antenna_id=antenna_id,
                channel=channel,
                width_mhz=width_mhz,
            )
        else:
            bands[b] = BandConfig(
                enabled=False,
                antenna_id="",
                channel=DEFAULT_CHANNEL[b],
                width_mhz=20,
            )
    return APRecord(
        id=ap_id,
        name=f"AP {ap_id}",
        enabled=enabled,
        x_ft=x_ft,
        y_ft=y_ft,
        mounting_height_ft=9.0,
        rotation_deg=rotation_deg,
        pattern_plane=pattern_plane,
        tx_power_dbm=tx_power_dbm,
        spatial_streams=2,
        guard_interval_us=800,
        bands=bands,
        est_phy_mbps=0.0,
        channel_source="manual",
    )


def make_rf_floor(
    aps: list[APRecord],
    walls: list[Wall] | None = None,
    obstacles: list[Obstacle] | None = None,
    width_px: int = 400,
    height_px: int = 300,
    feet_per_pixel: float = 0.25,
) -> FloorDesign:
    """FloorDesign with explicit calibration; extent = px * feet_per_pixel feet."""
    return FloorDesign(
        floor_id="floor_1",
        name="RF core test floor",
        calibration=Calibration(
            width_px=width_px,
            height_px=height_px,
            feet_per_pixel=feet_per_pixel,
            image_sha256="c" * 64,
            origin_anchor_ft=None,
        ),
        walls=walls if walls is not None else [],
        obstacles=obstacles if obstacles is not None else [],
        ceiling_zones=[],
        aps=aps,
        view_state=ViewState(),
        default_ceiling_height_ft=10.0,
    )


def golden_floor() -> FloorDesign:
    """Deterministic floor for the frozen golden-snapshot test.

    100 x 75 ft extent (400x300 px @ 0.25 ft/px) -> grid (75, 100) at 1 ft/cell.
    Contains: a 3-point drywall polyline (2 segments), a 30-deg rotated concrete
    obstacle, one open (material_id=None) obstacle, and 4 APs — one per band
    plus one disabled — with isotropic, patch (rotated 45 deg), sector
    (rotated -30 deg) and an elevation-plane isotropic antenna pattern.
    """
    walls = [
        Wall(id="w-1", points_ft=[[0.0, 0.0], [60.0, 0.0], [60.0, 40.0]],
             material_id="drywall", snap="none"),
    ]
    obstacles = [
        Obstacle(id="ob-1", type="rack", x_ft=50.0, y_ft=37.5, width_ft=8.0,
                 height_ft=4.0, rotation_deg=30.0, material_id="concrete",
                 blocks_ap_placement=True),
        Obstacle(id="ob-open", type="other", x_ft=20.0, y_ft=60.0, width_ft=6.0,
                 height_ft=6.0, rotation_deg=0.0, material_id=None,
                 blocks_ap_placement=False),
    ]
    aps = [
        make_ap_record("ap-g1", x_ft=10.0, y_ft=10.0, band="2.4",
                       antenna_id=OMNI, rotation_deg=0.0),
        make_ap_record("ap-g2", x_ft=90.0, y_ft=65.0, band="5",
                       antenna_id=PATCH, rotation_deg=45.0),
        make_ap_record("ap-g3", x_ft=50.0, y_ft=20.0, band="6",
                       antenna_id=SECTOR, rotation_deg=-30.0),
        make_ap_record("ap-g4", x_ft=70.0, y_ft=50.0, band="5",
                       antenna_id=OMNI_6, rotation_deg=0.0, enabled=False,
                       pattern_plane="elevation"),
    ]
    return make_rf_floor(aps, walls=walls, obstacles=obstacles)


def perf_floor(n_aps: int = 30, extent_ft: float = 300.0, cell_ft: float = 1.0,
               n_wall_lines: int = 4) -> FloorDesign:
    """Floor for the performance-envelope test: extent_ft square, cell_ft per cell.

    Calibration: feet_per_pixel=0.1 with px dims = extent_ft/0.1 so the extent
    is exactly extent_ft x extent_ft; grid at cell_ft = (extent/cell)^2 cells.
    n_wall_lines vertical + horizontal drywall lines give 2*n_wall_lines wall
    segments; plus one rotated concrete obstacle (4 edges).
    """
    px = int(round(extent_ft / 0.1))
    walls = []
    step = extent_ft / (n_wall_lines + 1)
    for i in range(1, n_wall_lines + 1):
        x = i * step
        walls.append(Wall(id=f"wv-{i}", points_ft=[[x, 0.0], [x, extent_ft]],
                          material_id="drywall", snap="none"))
        walls.append(Wall(id=f"wh-{i}", points_ft=[[0.0, x], [extent_ft, x]],
                          material_id="drywall", snap="none"))
    obstacles = [
        Obstacle(id="ob-perf", type="rack", x_ft=extent_ft / 2.0,
                 y_ft=extent_ft / 2.0, width_ft=10.0, height_ft=4.0,
                 rotation_deg=15.0, material_id="metal_stud",
                 blocks_ap_placement=True),
    ]
    bands = ("2.4", "5", "6")
    aps = []
    side = 6  # 6 x 5 grid of APs >= 30 when n_aps <= 30
    for k in range(n_aps):
        row, col = divmod(k, side)
        aps.append(
            make_ap_record(
                f"ap-p{k}",
                x_ft=(col + 0.5) * extent_ft / side,
                y_ft=(row + 0.5) * extent_ft / 5.0,
                band=bands[k % 3],
                antenna_id=OMNI,
            )
        )
    return make_rf_floor(aps, walls=walls, obstacles=obstacles,
                         width_px=px, height_px=px, feet_per_pixel=0.1)
