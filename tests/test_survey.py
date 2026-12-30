# SPDX-License-Identifier: MIT
"""v1.7 RF calibration engine tests (rfbengine/survey.py).

IMPORT DISCIPLINE: pure engine — no PyQt6 (engine tests in the same process
assert ``"PyQt6" not in sys.modules``).
"""

import json
import math
import sys

import numpy as np
import pytest

from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    FloorDesign,
    Obstacle,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
    Wall,
)
from rfbengine.propagation import compute_signal, load_material_losses
from rfbengine.survey import (
    CalibrationFitter,
    Sample,
    SurveyError,
    SurveyFile,
    Target,
    calibrated_material_losses,
    crossing_counts,
    group_points,
    load_survey,
    proposal_to_rf_calibration,
    save_survey,
    survey_from_dict,
    validate_survey_dict,
)

_CAL = Calibration(width_px=400, height_px=300, feet_per_pixel=0.25,
                   image_sha256="a" * 64)  # 100 x 75 ft


def _ap(ap_id, x, y, bands=("5",), tx=20.0):
    defaults = {"2.4": 1, "5": 36, "6": 5}
    return APRecord(
        id=ap_id, name=ap_id, enabled=True, x_ft=x, y_ft=y,
        mounting_height_ft=10.0, rotation_deg=0.0, pattern_plane="azimuth",
        tx_power_dbm=tx, spatial_streams=2, guard_interval_us=800,
        bands={b: BandConfig(enabled=b in bands, antenna_id="",
                             channel=defaults[b], width_mhz=20)
               for b in VALID_BANDS})


def _floor(aps, obstacles=()):
    walls = [
        Wall(id="w-dry", points_ft=[[40.0, 0.0], [40.0, 75.0]],
             material_id="drywall", snap="none"),
        Wall(id="w-con", points_ft=[[70.0, 0.0], [70.0, 75.0]],
             material_id="concrete", snap="none"),
    ]
    return FloorDesign(floor_id="floor_1", name="F", calibration=_CAL,
                       walls=walls, obstacles=list(obstacles),
                       ceiling_zones=[], aps=list(aps), view_state=ViewState(),
                       default_ceiling_height_ft=10.0)


def _radio_index(floor):
    k, out = 0, {}
    for ap in floor.aps:
        if ap.enabled:
            for b in VALID_BANDS:
                if ap.bands[b].enabled:
                    out[(ap.id, b)] = k
                    k += 1
    return out


TRUE = {"drywall": {"5": 2.0, "2.4": -1.0}, "concrete": {"5": -4.0}}


def _synthetic_survey(floor, true_deltas=TRUE, rx_offset=-3.0, noise=None,
                      source="walk-stamp:pi"):
    """Measured = engine prediction with catalog+true deltas + receiver offset."""
    truth = calibrated_material_losses(load_material_losses(),
                                       {"material_deltas_db": true_deltas})
    tensor = compute_signal(floor, material_losses=truth)
    radio = _radio_index(floor)
    sf = SurveyFile(floor_id=floor.floor_id)
    rng = np.random.default_rng(0) if noise else None
    for (ap_id, band), k in radio.items():
        bssid = f"02:00:00:00:{len(sf.targets):02x}:00"
        sf.targets.append(Target(bssid=bssid, ap_id=ap_id))
        for x in (20, 30, 50, 60, 80, 90):
            for y in range(5, 75, 5):
                rssi = float(tensor[y, x, k]) + rx_offset
                if rng is not None:
                    rssi += float(rng.normal(0.0, noise))
                sf.samples.append(Sample(t=0.0, x_ft=x + 0.5, y_ft=y + 0.5,
                                         bssid=bssid, rssi_dbm=rssi, band=band,
                                         source=source))
    return sf


def _fitter(**kw):
    return CalibrationFitter(config_path="/nonexistent.yaml", **kw)


# ------------------------------------------------------------------ schema


def test_survey_roundtrip_and_validation(tmp_path):
    sf = _synthetic_survey(_floor([_ap("a", 10, 20)]))
    p = tmp_path / "s.survey.json"
    save_survey(sf, p)
    back = load_survey(p)
    assert back.samples == sf.samples and back.targets == sf.targets
    d = json.loads(p.read_text())
    assert d["schema_version"] == "1.0"
    d["schema_version"] = "2.0"
    d["samples"][0]["band"] = "7"
    problems = validate_survey_dict(d)
    assert any("schema_version" in m for m in problems)
    assert any("band" in m for m in problems)
    with pytest.raises(SurveyError):
        survey_from_dict(d)


def test_fixed_sensor_requires_position():
    d = {"schema_version": "1.0", "sensors": [{"sensor_id": "n1", "role": "fixed"}],
         "targets": [], "samples": []}
    assert any("fixed sensor" in m for m in validate_survey_dict(d))
    d["sensors"][0]["role"] = "mobile"
    assert validate_survey_dict(d) == []


def test_points_group_repeated_polls():
    s = [Sample(t=i, x_ft=10.0, y_ft=10.0, bssid="AA:bb:cc:dd:ee:ff",
                rssi_dbm=v, band="5", source="wlanscope:n1")
         for i, v in enumerate([-60.0, -62.0, -70.0])]
    pts = group_points(s)
    assert len(pts) == 1 and pts[0].n_samples == 3 and pts[0].rssi_dbm == -62.0
    assert pts[0].bssid == "aa:bb:cc:dd:ee:ff"


# ------------------------------------------------------------- crossings


def test_crossing_counts_match_engine_charges():
    floor = _floor([_ap("a", 10, 20)])
    assert crossing_counts(floor, floor.aps[0], 30.5, 20.5) == {}
    assert crossing_counts(floor, floor.aps[0], 50.5, 20.5) == {"drywall": 1}
    assert crossing_counts(floor, floor.aps[0], 80.5, 20.5) == {"drywall": 1, "concrete": 1}


def test_crossing_counts_obstacle_double_count():
    ob = Obstacle(id="o", type="rack", x_ft=25.0, y_ft=20.0, width_ft=4.0,
                  height_ft=4.0, rotation_deg=0.0, material_id="metal_stud",
                  blocks_ap_placement=False)
    floor = _floor([_ap("a", 10, 20.3)], obstacles=[ob])
    # A ray through a solid block crosses 2 edges — engine semantics, not fixed.
    assert crossing_counts(floor, floor.aps[0], 35.5, 20.5)["metal_stud"] == 2


# ------------------------------------------------------------------- fit


def test_synthetic_recovery_exact_with_tiny_ridge():
    floor = _floor([_ap("a", 10, 20, bands=("5", "2.4")), _ap("b", 10, 55)])
    sf = _synthetic_survey(floor)
    prop = _fitter(ridge_lambda=1e-9, fit_ap_offsets=False).fit(floor, sf)
    for mid, bands in TRUE.items():
        for band, d in bands.items():
            assert prop.material_deltas_db[mid][band] == pytest.approx(d, abs=1e-6)
    assert prop.global_offset_db == pytest.approx(-3.0, abs=1e-6)
    assert prop.stats["rmse_fit_db"] < 1e-6
    assert prop.stats["rmse_applied_db"] < 1e-4
    assert prop.stats["rmse_before_db"] > 1.0


def test_synthetic_recovery_with_noise_and_default_ridge():
    floor = _floor([_ap("a", 10, 20, bands=("5", "2.4")), _ap("b", 10, 55)])
    sf = _synthetic_survey(floor, noise=1.0)
    prop = _fitter().fit(floor, sf)
    assert prop.material_deltas_db["concrete"]["5"] == pytest.approx(-4.0, abs=0.6)
    assert prop.material_deltas_db["drywall"]["5"] == pytest.approx(2.0, abs=0.6)
    assert prop.stats["rmse_applied_db"] < prop.stats["rmse_before_db"]


def test_fit_is_deterministic_bitwise():
    floor = _floor([_ap("a", 10, 20, bands=("5", "2.4")), _ap("b", 10, 55)])
    sf = _synthetic_survey(floor, noise=2.0)
    a = _fitter().fit(floor, sf)
    b = _fitter().fit(floor, sf)
    assert a.material_deltas_db == b.material_deltas_db
    assert a.ap_offsets_db == b.ap_offsets_db and a.stats == b.stats


def test_clamp_holds_bound_and_refits():
    floor = _floor([_ap("a", 10, 20), _ap("b", 10, 55)])
    sf = _synthetic_survey(floor, true_deltas={"concrete": {"5": 25.0}})
    prop = _fitter(ridge_lambda=1e-9).fit(floor, sf)
    assert prop.material_deltas_db["concrete"]["5"] == pytest.approx(10.0)
    assert "concrete@5" in prop.clamped


def test_min_sample_guard_excludes_column():
    floor = _floor([_ap("a", 10, 20)])
    sf = _synthetic_survey(floor)
    prop = _fitter(min_samples=10_000).fit(floor, sf)
    assert prop.material_deltas_db == {}
    assert ("drywall", "5") in prop.insufficient
    assert prop.ap_offsets_db == {}  # AP column guarded by the same rule


def test_per_band_partition():
    floor = _floor([_ap("a", 10, 20, bands=("5", "2.4"))])
    sf = _synthetic_survey(floor)
    prop = _fitter(ridge_lambda=1e-9, fit_ap_offsets=False).fit(floor, sf)
    assert set(prop.material_deltas_db["drywall"]) == {"5", "2.4"}
    assert prop.material_deltas_db["drywall"]["2.4"] == pytest.approx(-1.0, abs=1e-6)
    assert prop.stats["points_per_band"]["2.4"] == prop.stats["points_per_band"]["5"] > 0


def test_unmapped_and_disabled_points_excluded_not_deleted():
    floor = _floor([_ap("a", 10, 20)])
    sf = _synthetic_survey(floor)
    n = len(sf.samples)
    sf.samples.append(Sample(t=0, x_ft=5, y_ft=5, bssid="de:ad:be:ef:00:01",
                             rssi_dbm=-70, band="5", source="walk-stamp:pi"))
    sf.samples.append(Sample(t=0, x_ft=5, y_ft=5, bssid=sf.targets[0].bssid,
                             rssi_dbm=-70, band="6", source="walk-stamp:pi"))
    prop = _fitter().fit(floor, sf)
    assert prop.stats["excluded_by_reason"] == {"unmapped": 1, "band_disabled": 1}
    assert len(sf.samples) == n + 2  # preserved in the survey


def test_receiver_offsets_absorb_per_sensor_gain():
    floor = _floor([_ap("a", 10, 20), _ap("b", 10, 55)])
    sf = _synthetic_survey(floor, rx_offset=-3.0, source="wlanscope:n1")
    other = _synthetic_survey(floor, rx_offset=+4.0, source="wlanscope:n2")
    sf.samples += other.samples
    prop = _fitter(ridge_lambda=1e-9, fit_ap_offsets=False).fit(floor, sf)
    assert prop.receiver_offsets_db["wlanscope:n1"] == pytest.approx(-3.0, abs=1e-6)
    assert prop.receiver_offsets_db["wlanscope:n2"] == pytest.approx(4.0, abs=1e-6)
    assert prop.material_deltas_db["concrete"]["5"] == pytest.approx(-4.0, abs=1e-6)


def test_ap_offset_recovered_when_supported():
    floor = _floor([_ap("a", 10, 20), _ap("b", 10, 55)])
    sf = _synthetic_survey(floor)
    hot = {t.bssid for t in sf.targets if t.ap_id == "a"}
    for s in sf.samples:
        if s.bssid in hot:
            s.rssi_dbm += 2.5  # AP "a" transmits 2.5 dB hotter than designed
    prop = _fitter(ridge_lambda=1e-6).fit(floor, sf)
    assert prop.ap_offsets_db["a"] - prop.ap_offsets_db["b"] == pytest.approx(2.5, abs=0.01)


# ------------------------------------------------------------ apply path


def test_calibrated_losses_floor_at_zero_and_never_mutate_catalog():
    cat = load_material_losses()
    before = json.dumps(cat, sort_keys=True)
    out = calibrated_material_losses(
        cat, {"material_deltas_db": {"glass": {"5": -50.0}, "nope": {"5": 1.0},
                                     "brick": {"5": 1.5}}})
    assert out["glass"]["5"] == 0.0
    assert out["brick"]["5"] == cat["brick"]["5"] + 1.5
    assert "nope" not in out
    assert json.dumps(cat, sort_keys=True) == before


def test_proposal_serialises_and_bundle_roundtrip(tmp_path):
    from rfbengine.bundle import load_bundle, save_bundle

    floor = _floor([_ap("a", 10, 20), _ap("b", 10, 55)])
    prop = _fitter().fit(floor, _synthetic_survey(floor))
    rf = proposal_to_rf_calibration(prop, source_floor_id="floor_1",
                                    applied_at="2026-12-30T00:00:00Z")
    assert rf["offsets_applied"] is False
    json.dumps(rf)  # JSON-ready
    proj = ProjectDesign(site_name="s", created_at="x", floors=[floor],
                         rf_calibration=rf)
    path = tmp_path / "p.wsurvey"
    save_bundle(proj, str(path))
    back = load_bundle(str(path))
    assert back.rf_calibration == rf and back.schema_version == "1.3"


def test_old_bundle_without_key_loads_uncalibrated(tmp_path):
    from rfbengine.bundle import load_bundle, save_bundle

    proj = ProjectDesign(site_name="s", created_at="x", floors=[_floor([])])
    path = tmp_path / "p.wsurvey"
    save_bundle(proj, str(path))
    import zipfile
    with zipfile.ZipFile(path) as zf:
        assert "rf_calibration" not in json.loads(zf.read("project.json"))
    assert load_bundle(str(path)).rf_calibration is None


def test_compute_signal_override_matches_applied_deltas():
    floor = _floor([_ap("a", 10, 20)])
    cat = load_material_losses()
    base = compute_signal(floor)
    assert np.array_equal(base, compute_signal(floor, material_losses=cat))
    cal = calibrated_material_losses(cat, {"material_deltas_db": {"drywall": {"5": 3.0}}})
    shifted = compute_signal(floor, material_losses=cal)
    # Cells behind exactly one drywall crossing drop by exactly 3 dB.
    assert shifted[20, 50, 0] == pytest.approx(base[20, 50, 0] - 3.0, abs=1e-4)
    assert shifted[20, 30, 0] == base[20, 30, 0]


def test_survey_engine_is_headless():
    import importlib.util
    src = importlib.util.find_spec("rfbengine.survey").origin
    text = open(src, encoding="utf-8").read()
    for banned in ("PyQt6", "urllib", "http.client", "socket", "requests"):
        assert f"import {banned}" not in text and f"from {banned}" not in text
