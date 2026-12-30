# SPDX-License-Identifier: MIT
"""v1.5 engine tests: compute_cci view, CeilingZone.name, wall-material and
zone-name validation, bundle round-trip (new + old bundles).

IMPORT DISCIPLINE: no module-level PyQt6 import here (pytest imports every
test module at collection time; engine tests in the same process assert
``"PyQt6" not in sys.modules``). Pure engine — NumPy + stdlib only.
"""

import json
import zipfile

import numpy as np

from rfbengine.bundle import load_bundle, save_bundle
from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    CeilingZone,
    DEFAULT_CHANNEL,
    FloorDesign,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
    Wall,
    validate_floor,
)
from rfbengine.propagation import CCI_DEFAULT_MIN_RSSI_DBM, compute_cci, compute_signal

_CAL = Calibration(width_px=1000, height_px=800, feet_per_pixel=0.1,
                   image_sha256="a" * 64)


def _floor(*aps, **overrides):
    fields = dict(
        floor_id="f1", name="F1", calibration=_CAL,
        walls=[], obstacles=[], ceiling_zones=[],
        aps=list(aps), view_state=ViewState(),
        default_ceiling_height_ft=10.0,
    )
    fields.update(overrides)
    return FloorDesign(**fields)


def _ap(ap_id, x, y, **overrides):
    band = str(overrides.pop("band", "5"))
    channel = overrides.pop("channel", None)
    width_mhz = overrides.pop("width_mhz", 20)
    antenna_id = overrides.pop("antenna_id", "")
    if channel is None:
        channel = DEFAULT_CHANNEL[band]
    # Per-band radio model: only the named band is enabled; others disabled.
    bands = {b: BandConfig(enabled=False) for b in VALID_BANDS}
    bands[band] = BandConfig(
        enabled=True, antenna_id=antenna_id, channel=channel,
        width_mhz=width_mhz,
    )
    fields = dict(
        id=ap_id, name=f"AP {ap_id}", enabled=True,
        x_ft=float(x), y_ft=float(y), mounting_height_ft=9.0,
        rotation_deg=0.0, pattern_plane="azimuth", bands=bands,
        tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
        est_phy_mbps=0.0, channel_source="manual",
    )
    fields.update(overrides)
    return APRecord(**fields)


# --------------------------------------------------------------- compute_cci


def test_compute_cci_shape_and_dtype():
    floor = _floor(_ap("ap-1", 5, 5), _ap("ap-2", 50, 50))
    cci = compute_cci(floor)
    assert cci.shape == (80, 100)  # 100x80 ft extent at 1 ft cells
    assert cci.dtype == np.float32


def test_compute_cci_same_channel_full_overlap():
    a = _ap("ap-1", 5, 5)
    b = _ap("ap-2", 50, 50)  # same band/channel/width -> fraction 1.0
    floor = _floor(a, b)
    cci = compute_cci(floor)
    rssi = compute_signal(floor)
    both = (rssi[:, :, 0] >= CCI_DEFAULT_MIN_RSSI_DBM) & \
           (rssi[:, :, 1] >= CCI_DEFAULT_MIN_RSSI_DBM)
    assert both.any()  # fixture APs must actually cover shared cells
    # Every cell where BOTH APs cover scores exactly 1.0 per covering pair.
    assert np.all(cci[both] == 1.0)
    # Cells covered by at most one AP score 0.
    one_only = ((rssi[:, :, 0] >= CCI_DEFAULT_MIN_RSSI_DBM) ^
                (rssi[:, :, 1] >= CCI_DEFAULT_MIN_RSSI_DBM))
    assert np.all(cci[one_only] == 0.0)


def test_compute_cci_deterministic_bitwise():
    floor = _floor(_ap("ap-1", 5, 5), _ap("ap-2", 50, 50),
                   _ap("ap-3", 90, 70))
    a = compute_cci(floor)
    b = compute_cci(floor)
    assert np.array_equal(a, b)  # bitwise (finite values, no NaN)


def test_compute_cci_disjoint_channels_zero():
    # 5 GHz ch36 (20 MHz) vs ch40 (20 MHz): spectra do not overlap.
    floor = _floor(_ap("ap-1", 5, 5, channel=36, width_mhz=20),
                   _ap("ap-2", 50, 50, channel=40, width_mhz=20))
    cci = compute_cci(floor)
    assert np.all(cci == 0.0)


def test_compute_cci_partial_overlap_fractional():
    # ch36 @ 40 MHz spans 50 MHz +-20 -> [4980, 5020]; ch40 @ 20 MHz
    # spans [5010, 5030]. Overlap 10 MHz / min(40, 20) = 0.5.
    floor = _floor(_ap("ap-1", 5, 5, channel=36, width_mhz=40),
                   _ap("ap-2", 50, 50, channel=40, width_mhz=20))
    cci = compute_cci(floor)
    rssi = compute_signal(floor)
    both = (rssi[:, :, 0] >= CCI_DEFAULT_MIN_RSSI_DBM) & \
           (rssi[:, :, 1] >= CCI_DEFAULT_MIN_RSSI_DBM)
    assert both.any()
    assert np.all(np.isclose(cci[both], 0.5))


def test_compute_cci_disabled_ap_excluded():
    floor = _floor(_ap("ap-1", 5, 5), _ap("ap-2", 50, 50, enabled=False))
    cci = compute_cci(floor)
    assert np.all(cci == 0.0)  # only one enabled AP -> no pairs


def test_compute_cci_single_ap_zero():
    floor = _floor(_ap("ap-1", 5, 5))
    assert np.all(compute_cci(floor) == 0.0)


def test_compute_cci_no_aps_zero():
    assert np.all(compute_cci(_floor()) == 0.0)


def test_compute_cci_high_threshold_hides_everything():
    floor = _floor(_ap("ap-1", 5, 5), _ap("ap-2", 50, 50))
    cci = compute_cci(floor, min_rssi_dbm=1e6)
    assert np.all(cci == 0.0)


def test_compute_cci_symmetry_of_pairs():
    # Three same-channel APs: every covered cell scores 3.0 (three pairs).
    floor = _floor(_ap("ap-1", 5, 5), _ap("ap-2", 50, 50),
                   _ap("ap-3", 90, 70))
    cci = compute_cci(floor)
    rssi = compute_signal(floor)
    all_cover = np.all(rssi >= CCI_DEFAULT_MIN_RSSI_DBM, axis=2)
    if all_cover.any():
        assert np.all(cci[all_cover] == 3.0)


# ------------------------------------------------- floor validation (v1.5)


def test_ceiling_zone_name_defaults_empty():
    zone = CeilingZone(id="cz-1",
                       polygon_ft=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
                       ceiling_height_ft=10.0)
    assert zone.name == ""
    assert validate_floor(_floor(ceiling_zones=[zone])) == []


def test_validate_floor_rejects_non_string_zone_name():
    zone = CeilingZone(id="cz-1",
                       polygon_ft=[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
                       ceiling_height_ft=10.0, name=123)  # type: ignore[arg-type]
    errors = validate_floor(_floor(ceiling_zones=[zone]))
    assert any("name must be a string" in e for e in errors)


def test_validate_floor_rejects_unknown_wall_material():
    wall = Wall(id="w-1", points_ft=[[0.0, 0.0], [10.0, 0.0]],
                material_id="unobtainium", snap="0/45/90")
    errors = validate_floor(_floor(walls=[wall]))
    assert any("unobtainium" in e for e in errors)


def test_validate_floor_accepts_known_wall_material():
    wall = Wall(id="w-1", points_ft=[[0.0, 0.0], [10.0, 0.0]],
                material_id="drywall", snap="0/45/90")
    assert validate_floor(_floor(walls=[wall])) == []


# ------------------------------------------------------- bundle (v1.5)


def _project(*, zone_name=""):
    zone = CeilingZone(id="cz-1",
                       polygon_ft=[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0]],
                       ceiling_height_ft=12.0, name=zone_name, z_order=0)
    floor = FloorDesign(floor_id="floor_1", name="Main", calibration=_CAL,
                        walls=[], obstacles=[], ceiling_zones=[zone],
                        aps=[], view_state=ViewState(),
                        default_ceiling_height_ft=10.0)
    return ProjectDesign(schema_version="1.3", site_name="S",
                         created_at="2026-01-01T00:00:00+00:00",
                         floors=[floor])


def test_bundle_zone_name_round_trip(tmp_path):
    path = str(tmp_path / "site.wsurvey")
    save_bundle(_project(zone_name="Lobby"), path)
    loaded = load_bundle(path)
    assert loaded.floors[0].ceiling_zones[0].name == "Lobby"


def test_old_bundle_without_zone_name_loads(tmp_path):
    """A v1.4-era bundle whose floor.json lacks the "name" key must still
    load, with every zone name defaulting to "" (goal §1: additive change)."""
    path = str(tmp_path / "old.wsurvey")
    save_bundle(_project(zone_name="ignored"), path)

    # Rewrite the floor member with the "name" key stripped, mimicking an
    # old bundle produced before v1.5.
    with zipfile.ZipFile(path) as zf:
        members = {name: zf.read(name) for name in zf.namelist()}
    floor_key = "floors/floor_1/floor.json"
    data = json.loads(members[floor_key])
    for zone in data["ceiling_zones"]:
        zone.pop("name", None)
    members[floor_key] = json.dumps(data).encode("utf-8")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, blob in members.items():
            zf.writestr(name, blob)

    loaded = load_bundle(path)
    assert loaded.floors[0].ceiling_zones[0].name == ""
