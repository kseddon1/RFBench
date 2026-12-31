# SPDX-License-Identifier: MIT
"""Wave-2 tests for rfbengine.propagation (M1 RF core).

Covers the pinned contracts:
* float32 tensor shape (grid_y, grid_x, num_radios); num_radios = enabled APs.
* Grid derivation from calibration pixel extent (documented in propagation.py).
* Frozen golden snapshot (sha256 committed below) — bitwise determinism.
* Dirty-slice partial recompute: outside untouched, inside == full recompute.
* Performance envelope (spec §1/§15): dirty slice <= 100 ms median (10 runs),
  full-floor guard <= 1.0 s, on a 300x300 ft floor at 1 ft/cell, 30 radios.
* Physical sanity: distance decay, wall attenuation, band-qualified channels,
  azimuth pattern main-lobe vs sidelobe.
"""

from __future__ import annotations

import hashlib
import math
import statistics
import sys
import time

import numpy as np
import pytest

from rfbengine.floor import Wall
from rfbengine.geometry import FT_PER_M, fspl_db
from rfbengine.propagation import (
    _CLIENT_HEIGHT_FT,
    compute_signal,
    compute_signal_dirty,
    floor_loss_segments,
    grid_dims,
    load_antenna_patterns,
    load_material_losses,
)
from rfbengine.channels import ChannelCatalog, default_channels_path
from tests.rf_core_fixtures import (
    OMNI,
    OMNI_6,
    PATCH,
    SECTOR,
    YAGI,
    golden_floor,
    make_ap_record,
    make_rf_floor,
    perf_floor,
)

# Frozen golden snapshot of compute_signal(golden_floor(), 1.0):
# sha256 of the contiguous float32 bytes. Verified identical across separate
# OS processes (two interpreter runs produced this same digest).
#
# 2026-12-31: refreshed 2ab4e2df… -> e0b04fe6… by slant-range FSPL
# (propagation._ap_block and metrics._cell_edge_radius_ft now use slant range
# sqrt(r_horizontal^2 + (mounting_height - client_height)^2) instead of pure
# horizontal distance, with CLIENT_HEIGHT_FT = 5.0 ft).
#: Vertical AP-to-client separation in the fixtures: make_ap_record mounts APs
#: at 9 ft; propagation assumes a 5 ft client height.
_V_SEP_FT = 9.0 - _CLIENT_HEIGHT_FT

GOLDEN_SHA256 = "e0b04fe6bc04c3056bf38afdd37da434f1e58f0052ec4f75a1e87cf9ae26beb7"


# --------------------------------------------------------------------- shape/grid


def test_dtype_and_shape():
    floor = golden_floor()
    t = compute_signal(floor, 1.0)
    assert t.dtype == np.float32
    gy, gx = grid_dims(floor, 1.0)
    assert t.shape == (gy, gx, 3)  # 4 APs, 1 disabled -> 3 radio slices
    assert (gy, gx) == (75, 100)  # 300x400 px @ 0.25 ft/px -> 75x100 ft extent


def test_grid_dims_derivation_and_validation():
    # Exact division.
    floor = perf_floor(n_aps=1, extent_ft=300.0, cell_ft=1.0)
    assert grid_dims(floor, 1.0) == (300, 300)
    # Non-integer extent rounds UP (ceil), per the documented derivation.
    from rfbengine.floor import Calibration

    class _F:
        calibration = Calibration(width_px=100, height_px=100, feet_per_pixel=0.15,
                                  image_sha256="d" * 64, origin_anchor_ft=None)

    assert grid_dims(_F(), 4.0) == (4, 4)  # extent 15 ft / 4 -> ceil = 4
    with pytest.raises(ValueError):
        grid_dims(floor, 0.0)
    with pytest.raises(ValueError):
        grid_dims(floor, -1.0)


def test_num_radios_counts_enabled_only():
    aps = [make_ap_record(f"ap-{i}", enabled=(i != 2)) for i in range(4)]
    floor = make_rf_floor(aps)
    t = compute_signal(floor, 1.0)
    assert t.shape[2] == 3
    # All disabled -> zero radio slices, still a valid float32 tensor.
    floor0 = make_rf_floor([make_ap_record("ap-x", enabled=False)])
    t0 = compute_signal(floor0, 1.0)
    assert t0.shape[2] == 0 and t0.dtype == np.float32


# --------------------------------------------------------------------- golden


def test_golden_snapshot_frozen():
    t = compute_signal(golden_floor(), 1.0)
    digest = hashlib.sha256(np.ascontiguousarray(t).tobytes()).hexdigest()
    assert digest == GOLDEN_SHA256


def test_golden_snapshot_spot_values_exact():
    t = compute_signal(golden_floor(), 1.0)
    # Exact float32 values frozen from the reference implementation run
    # (slant-range FSPL, client height 5.0 ft, AP mounting height 9.0 ft).
    assert float(t[0, 0, 0]) == -30.711471557617188
    assert float(t[37, 50, 1]) == -70.09510803222656
    assert float(t[74, 99, 2]) == -61.010250091552734


def test_determinism_bitwise():
    floor = golden_floor()
    a = compute_signal(floor, 1.0)
    b = compute_signal(floor, 1.0)
    assert np.array_equal(a, b)  # bitwise (finite values, no NaN)


# --------------------------------------------------------------------- dirty slice


def test_dirty_slice_outside_untouched_inside_matches_full():
    floor = golden_floor()
    full = compute_signal(floor, 1.0)
    t = np.array(full, copy=True)
    region = (10, 40, 20, 60)  # (y0, y1, x0, x1) half-open
    t[region[0]:region[1], region[2]:region[3], :] = 0.0  # poison inside
    poisoned_snapshot = np.array(t, copy=True)
    dirty = compute_signal_dirty(t, floor, region, 1.0)

    # Outside the region: bitwise identical to the input tensor.
    out_mask = np.ones(dirty.shape, dtype=bool)
    out_mask[region[0]:region[1], region[2]:region[3], :] = False
    assert np.array_equal(dirty[out_mask], t[out_mask])
    # Inside the region: bitwise identical to a full recompute.
    assert np.array_equal(dirty[region[0]:region[1], region[2]:region[3], :],
                          full[region[0]:region[1], region[2]:region[3], :])
    # Input tensor never mutated.
    assert np.array_equal(t, poisoned_snapshot)


def test_dirty_slice_input_not_mutated():
    floor = golden_floor()
    t = compute_signal(floor, 1.0)
    snapshot = np.array(t, copy=True)
    _ = compute_signal_dirty(t, floor, (0, 75, 0, 100), 1.0)
    assert np.array_equal(t, snapshot)


def test_dirty_slice_region_validation():
    floor = golden_floor()
    t = compute_signal(floor, 1.0)
    gy, gx = grid_dims(floor, 1.0)
    with pytest.raises(ValueError):
        compute_signal_dirty(t, floor, (0, gy + 1, 0, gx), 1.0)  # y1 out of range
    with pytest.raises(ValueError):
        compute_signal_dirty(t, floor, (0, gy, 0, gx + 1), 1.0)  # x1 out of range
    with pytest.raises(ValueError):
        compute_signal_dirty(t, floor, (10, 5, 0, 10), 1.0)  # y0 >= y1
    with pytest.raises(ValueError):
        compute_signal_dirty(t.reshape(-1), floor, (0, 1, 0, 1), 1.0)  # not 3-D
    # Stale tensor guard: AP count change -> full recompute required (spec §9).
    stale = t[:, :, :1]
    with pytest.raises(ValueError):
        compute_signal_dirty(stale, floor, (0, 10, 0, 10), 1.0)


def test_dirty_slice_single_cell_half_open_convention():
    floor = golden_floor()
    full = compute_signal(floor, 1.0)
    t = np.full_like(full, np.nan)
    dirty = compute_signal_dirty(t, floor, (0, 1, 0, 1), 1.0)
    # Only cell (0,0) recomputed; everything else stays NaN.
    assert np.array_equal(dirty[0, 0, :], full[0, 0, :])
    assert np.all(np.isnan(dirty[0, 1:, :]))
    assert np.all(np.isnan(dirty[1:, :, :]))


# --------------------------------------------------------------------- physics


def test_fspl_matches_geometry_authority():
    # Single isotropic AP, no walls: signal == tx + gain - fspl_db(distance).
    ap = make_ap_record("ap-1", x_ft=5.0, y_ft=5.0, band="5", antenna_id=OMNI,
                        tx_power_dbm=20.0)
    floor = make_rf_floor([ap])
    t = compute_signal(floor, 1.0)
    gy, gx = grid_dims(floor, 1.0)
    freq = ChannelCatalog.load(default_channels_path()).center_mhz("5", 36)
    for (i, j) in [(0, 0), (10, 42), (gy - 1, gx - 1), (37, 50)]:
        cx, cy = (j + 0.5) * 1.0, (i + 0.5) * 1.0
        # Slant range: fixture AP mounted at 9 ft, client at 5 ft -> 4 ft vertical.
        d_ft = float(np.sqrt((cx - 5.0) ** 2 + (cy - 5.0) ** 2 + _V_SEP_FT ** 2))
        expected = np.float32(20.0 + 2.0 - fspl_db(d_ft, freq))
        assert float(t[i, j, 0]) == pytest.approx(float(expected), rel=1e-6, abs=1e-4)


def test_signal_decreases_with_distance():
    # Acceptance: moving an AP farther from a cell decreases that cell's signal.
    cell_i, cell_j = 50, 50  # cell center (50.5, 50.5) ft
    ap_near = make_ap_record("ap-1", x_ft=5.0, y_ft=50.5, band="5")
    ap_far = make_ap_record("ap-1", x_ft=-200.0, y_ft=50.5, band="5")
    t_near = compute_signal(make_rf_floor([ap_near]), 1.0)
    t_far = compute_signal(make_rf_floor([ap_far]), 1.0)
    assert float(t_far[cell_i, cell_j, 0]) < float(t_near[cell_i, cell_j, 0])
    # Decay equals the FSPL difference between the two distances.
    d_near = math.hypot((cell_j + 0.5) - 5.0, _V_SEP_FT)
    d_far = math.hypot((cell_j + 0.5) - (-200.0), _V_SEP_FT)
    freq = ChannelCatalog.load(default_channels_path()).center_mhz("5", 36)
    expected_drop = fspl_db(d_far, freq) - fspl_db(d_near, freq)
    actual_drop = float(t_near[cell_i, cell_j, 0]) - float(t_far[cell_i, cell_j, 0])
    assert actual_drop == pytest.approx(expected_drop, rel=1e-5, abs=1e-3)


def test_wall_between_ap_and_cell_reduces_signal():
    # Acceptance: a wall between AP and cell reduces signal vs no wall, by
    # exactly the material's loss_db for the AP's band per crossing.
    ap = make_ap_record("ap-1", x_ft=5.0, y_ft=5.0, band="5", antenna_id=OMNI)
    wall = Wall(id="w-1", points_ft=[[50.0, 0.0], [50.0, 75.0]],
                material_id="concrete", snap="none")
    t_nowall = compute_signal(make_rf_floor([ap], walls=[]), 1.0)
    t_wall = compute_signal(make_rf_floor([ap], walls=[wall]), 1.0)
    loss = load_material_losses()["concrete"]["5"]
    # Rays from the AP (x=5) to cells with center x > 50 cross the vertical
    # wall exactly once; cells at x <= 50 never reach it (drop == 0).
    drop_east = t_nowall[:, 50:, 0] - t_wall[:, 50:, 0]
    assert np.all(np.isfinite(drop_east))
    assert np.allclose(drop_east, loss, atol=1e-3)
    drop_west = t_nowall[:, :50, 0] - t_wall[:, :50, 0]
    assert np.allclose(drop_west, 0.0, atol=1e-4)


def test_band_dependent_wall_loss():
    # Same wall material, three AP bands: per-crossing loss must follow the
    # band-keyed materials.json table (concrete: 12 / 15 / 18 dB).
    losses = load_material_losses()["concrete"]
    signals = {}
    for band in ("2.4", "5", "6"):
        ap = make_ap_record(f"ap-{band}", x_ft=5.0, y_ft=37.5, band=band,
                            antenna_id=OMNI)
        wall = Wall(id="w-1", points_ft=[[50.0, 0.0], [50.0, 75.0]],
                    material_id="concrete", snap="none")
        t = compute_signal(make_rf_floor([ap], walls=[wall]), 1.0)
        signals[band] = float(t[37, 90, 0])  # cell center (90.5, 37.5): 1 crossing
    # Differences equal the loss-table differences (FSPL identical: same d, but
    # different center frequencies -> account for the FSPL frequency term too).
    freqs = {b: ChannelCatalog.load(default_channels_path()).center_mhz(b, 1 if b == "2.4" else (36 if b == "5" else 5))
             for b in ("2.4", "5", "6")}
    import math
    fspl_diff = {b: 20.0 * math.log10(freqs[b]) for b in freqs}
    for b1, b2 in [("2.4", "5"), ("5", "6"), ("2.4", "6")]:
        # signal(b) = tx + g - FSPL(f_b) - L_b  =>  s1 - s2 = (L2 - L1) + (FSPL2 - FSPL1)
        expected = (losses[b2] - losses[b1]) + (fspl_diff[b2] - fspl_diff[b1])
        actual = signals[b1] - signals[b2]
        assert actual == pytest.approx(expected, rel=1e-5, abs=1e-3)


def test_sector_pattern_main_lobe_vs_sidelobe():
    # sector_120deg: gain 9 dBi main lobe within +/-60 deg of bore-sight,
    # sidelobe gain = 9 + (-10) = -1 dBi outside. Bore-sight at rotation 0 -> +x.
    ap_main = make_ap_record("ap-1", x_ft=50.0, y_ft=37.5, band="5",
                             antenna_id=SECTOR, rotation_deg=0.0)
    t = compute_signal(make_rf_floor([ap_main]), 1.0)
    # Equal-distance cells about the AP: column 95 center (95.5, 37.5) is at
    # azimuth 0 deg (main lobe, 9 dBi); column 4 center (4.5, 37.5) at 180 deg
    # (sidelobe, 9 - 10 = -1 dBi). Same FSPL -> exactly 10 dB apart.
    east = float(t[37, 95, 0])
    west = float(t[37, 4, 0])
    assert east == pytest.approx(west + 10.0, abs=1e-3)  # gain diff = 10 dB
    # Rotating the AP 180 deg swaps which side is main lobe.
    ap_rot = make_ap_record("ap-1", x_ft=50.0, y_ft=37.5, band="5",
                           antenna_id=SECTOR, rotation_deg=180.0)
    t2 = compute_signal(make_rf_floor([ap_rot]), 1.0)
    assert float(t2[37, 95, 0]) == pytest.approx(west, abs=1e-3)
    assert float(t2[37, 4, 0]) == pytest.approx(east, abs=1e-3)


def test_isotropic_pattern_angle_independent():
    ap = make_ap_record("ap-1", x_ft=50.0, y_ft=37.5, band="5", antenna_id=OMNI)
    t = compute_signal(make_rf_floor([ap]), 1.0)
    # Isotropic gain -> signal depends only on distance. Mirror columns about
    # the AP x=50.0: column j center (j+0.5) mirrors to column 99-j center
    # (99-j+0.5) = 100-(j+0.5) about x=50 -> equal distances -> equal signal.
    for j in (10, 33, 50, 77, 95):
        assert float(t[37, j, 0]) == pytest.approx(float(t[37, 99 - j, 0]), abs=1e-5)


def test_elevation_pattern_plane_is_metadata_only():
    # pattern_plane="elevation" is recorded but NOT in v1.4 math: the azimuth
    # pattern is applied regardless (propagation.py docstring).
    ap_az = make_ap_record("ap-1", x_ft=50.0, y_ft=37.5, band="5",
                           antenna_id=YAGI, rotation_deg=0.0,
                           pattern_plane="azimuth")
    ap_el = make_ap_record("ap-1", x_ft=50.0, y_ft=37.5, band="5",
                           antenna_id=YAGI, rotation_deg=0.0,
                           pattern_plane="elevation")
    t_az = compute_signal(make_rf_floor([ap_az]), 1.0)
    t_el = compute_signal(make_rf_floor([ap_el]), 1.0)
    assert np.array_equal(t_az, t_el)


def test_band_qualified_channel_resolution():
    # Same channel NUMBER across bands must resolve to different frequencies
    # (catalog authority; ambiguous plain numbers would raise).
    catalog = ChannelCatalog.load(default_channels_path())
    f24 = catalog.center_mhz("2.4", 1)
    f6 = catalog.center_mhz("6", 1)
    assert f24 != f6
    ap_a = make_ap_record("ap-a", x_ft=50.0, y_ft=37.5, band="2.4", channel=1,
                          antenna_id=OMNI)
    ap_b = make_ap_record("ap-b", x_ft=50.0, y_ft=37.5, band="6", channel=1,
                          antenna_id=OMNI)
    t_a = compute_signal(make_rf_floor([ap_a]), 1.0)
    t_b = compute_signal(make_rf_floor([ap_b]), 1.0)
    import math
    # s(2.4) - s(6) = FSPL(f6) - FSPL(f24) = 20log10(f6/f24)  (f6 > f24)
    expected_diff = 20.0 * math.log10(f6) - 20.0 * math.log10(f24)
    actual_diff = float(t_a[37, 90, 0]) - float(t_b[37, 90, 0])
    assert actual_diff == pytest.approx(expected_diff, rel=1e-5, abs=1e-3)


def test_unknown_antenna_and_material_raise():
    ap = make_ap_record("ap-1", antenna_id="ant-omni")  # placeholder, not in catalog
    with pytest.raises(ValueError, match="unknown antenna_id"):
        compute_signal(make_rf_floor([ap]), 1.0)
    ap_ok = make_ap_record("ap-1", antenna_id=OMNI)
    wall = Wall(id="w-bad", points_ft=[[0.0, 0.0], [10.0, 0.0]],
                material_id="unobtainium", snap="none")
    with pytest.raises(ValueError, match="unknown material_id"):
        compute_signal(make_rf_floor([ap_ok], walls=[wall]), 1.0)


def test_floor_loss_segments_structure():
    floor = golden_floor()
    segs = floor_loss_segments(floor)
    # Wall polyline 3 points -> 2 segments; concrete obstacle -> 4 edges;
    # open obstacle (material_id=None) -> 0 segments.
    assert len(segs) == 6
    assert {s[4] for s in segs} == {"drywall", "concrete"}
    for x1, y1, x2, y2, mid in segs:
        assert isinstance(mid, str)


def test_antenna_catalog_loading():
    patterns = load_antenna_patterns()
    assert patterns[OMNI].is_isotropic
    assert patterns[SECTOR].beamwidth_deg == 120.0
    assert patterns[YAGI].gain_dbi == 14.0
    assert patterns[PATCH].sidelobe_db == -12.0


# --------------------------------------------------------------------- headless


def test_headless_imports_pull_no_qt():
    import rfbengine.propagation  # noqa: F401
    import rfbengine.metrics  # noqa: F401
    import rfbengine.scoring  # noqa: F401

    assert "PyQt6" not in sys.modules
    assert "PyQt6.QtWidgets" not in sys.modules


# --------------------------------------------------------------------- perf envelope


def test_perf_envelope_dirty_slice_and_full_floor():
    """Spec §1/§15 envelope: 300x300 ft floor, 1 ft/cell, 30 radios.

    Dirty-slice partial recompute (quarter-floor region) <= 100 ms MEDIAN of
    10 runs; full-floor recompute guard <= 1.0 s. Measured actuals are printed
    by pytest (-s) for the PROJECT_PLAN decision log.
    """
    floor = perf_floor(n_aps=30, extent_ft=300.0, cell_ft=1.0)
    gy, gx = grid_dims(floor, 1.0)
    assert (gy, gx) == (300, 300)

    t = compute_signal(floor, 1.0)  # warm-up (imports, numpy buffers)

    quarter = (gy // 4, 3 * gy // 4, gx // 4, 3 * gx // 4)  # 150x150 cells
    dirty_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        compute_signal_dirty(t, floor, quarter, 1.0)
        dirty_times.append((time.perf_counter() - t0) * 1e3)
    dirty_median = statistics.median(dirty_times)

    full_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        compute_signal(floor, 1.0)
        full_times.append((time.perf_counter() - t0) * 1e3)
    full_median = statistics.median(full_times)

    print(f"\n[perf] dirty quarter (150x150) median={dirty_median:.1f} ms "
          f"min={min(dirty_times):.1f} max={max(dirty_times):.1f}")
    print(f"[perf] full-floor 300x300 median={full_median:.1f} ms "
          f"min={min(full_times):.1f} max={max(full_times):.1f}")

    assert dirty_median <= 100.0, f"dirty-slice median {dirty_median:.1f} ms > 100 ms"
    assert full_median <= 1000.0, f"full-floor median {full_median:.1f} ms > 1.0 s"


# --------------------------------------------------------------- mounting height


def test_higher_mounting_height_weakens_signal_nearby():
    # Slant-range FSPL: raising the AP lengthens every AP->client path, so the
    # cell directly below it loses signal; far cells barely change.
    low = make_ap_record("ap-1", x_ft=50.0, y_ft=37.0, band="5")
    high = make_ap_record("ap-1", x_ft=50.0, y_ft=37.0, band="5")
    low.mounting_height_ft = 8.0
    high.mounting_height_ft = 20.0
    t_low = compute_signal(make_rf_floor([low]), 1.0)
    t_high = compute_signal(make_rf_floor([high]), 1.0)
    near_drop = float(t_low[37, 50, 0] - t_high[37, 50, 0])
    far_drop = float(t_low[37, 0, 0] - t_high[37, 0, 0])
    assert near_drop > 5.0
    assert 0.0 < far_drop < near_drop


def test_zone_locked_height_drives_rf():
    # Inside a ceiling zone the RF height is the zone's ceiling height, not the
    # AP's stored mounting_height_ft.
    from rfbengine.floor import CeilingZone
    from rfbengine.propagation import rf_mounting_height_ft

    ap = make_ap_record("ap-1", x_ft=50.0, y_ft=37.0, band="5")
    ap.mounting_height_ft = 9.0
    floor = make_rf_floor([ap])
    t_plain = compute_signal(floor, 1.0)
    floor.ceiling_zones = [CeilingZone(
        id="z-1", name="Atrium", polygon_ft=[[40, 30], [60, 30], [60, 45], [40, 45]],
        ceiling_height_ft=25.0, z_order=0)]
    assert rf_mounting_height_ft(ap, floor) == 25.0
    t_zone = compute_signal(floor, 1.0)
    assert float(t_zone[37, 50, 0]) < float(t_plain[37, 50, 0])
    # Stored record is never rewritten by the engine.
    assert ap.mounting_height_ft == 9.0
