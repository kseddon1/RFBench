# SPDX-License-Identifier: MIT
"""Bundle I/O tests (goal spec §3, §13; docs/ARCHITECTURE.md §bundle.py).

Covers: ZIP round-trip fidelity, atomic-save crash simulation (no partial
bundle, no temp litter), image_sha256 mismatch gating, schema_version
rejection, copy-on-import with relative-only paths, and headless operation.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile

import pytest

from rfbengine import bundle as bundle_mod
from rfbengine.bundle import (
    FLOOR_PLAN_ASSET_RELPATH,
    BundleError,
    CalibrationMismatch,
    get_floor_plan_bytes,
    import_floor_plan,
    load_bundle,
    save_bundle,
)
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


def _png_bytes(seed: bytes) -> bytes:
    """Minimal deterministic 'PNG-ish' payload (bytes are opaque to the engine)."""
    return b"\x89PNG\r\n\x1a\n" + seed * 64


def _fully_populated_project() -> ProjectDesign:
    """A project exercising every floor.json field, multiple floors, and an
    imported floor plan (copy-on-import)."""
    project = ProjectDesign(
        schema_version="1.3",
        site_name="Round-trip campus",
        created_at="2026-12-26T00:00:00",
        floors=[
            FloorDesign(
                floor_id="floor_1",
                name="Ground",
                calibration=Calibration(
                    width_px=1024,
                    height_px=768,
                    feet_per_pixel=0.125,
                    image_sha256="0" * 64,  # replaced by import_floor_plan
                    origin_anchor_ft={"x": 12.0, "y": None},
                ),
                walls=[
                    Wall(id="w-1", points_ft=[[0.0, 0.0], [100.0, 0.0], [100.0, 50.0]],
                        material_id="concrete", snap="0/45/90"),
                    Wall(id="w-2", points_ft=[[0.0, 0.0], [0.0, 50.0]],
                        material_id="drywall", snap="0/45/90"),
                ],
                obstacles=[
                    Obstacle(id="ob-1", type="rack", x_ft=50.0, y_ft=25.0,
                            width_ft=4.0, height_ft=2.0, rotation_deg=45.0,
                            material_id="metal_stud", blocks_ap_placement=True),
                    Obstacle(id="ob-2", type="stairs", x_ft=10.0, y_ft=10.0,
                            width_ft=6.0, height_ft=6.0, rotation_deg=0.0,
                            material_id=None, blocks_ap_placement=False),
                ],
                ceiling_zones=[
                    CeilingZone(id="cz-1", polygon_ft=[[0.0, 0.0], [20.0, 0.0],
                                                       [20.0, 20.0], [0.0, 20.0]],
                               ceiling_height_ft=12.0, z_order=0),
                    CeilingZone(id="cz-2", polygon_ft=[[30.0, 0.0], [40.0, 0.0],
                                                       [40.0, 10.0]],
                               ceiling_height_ft=9.5, z_order=1),
                ],
                aps=[
                    APRecord(id="ap-1", name="LOBBY", enabled=True, x_ft=10.0, y_ft=10.0,
                            mounting_height_ft=9.0, rotation_deg=45.0,
                            pattern_plane="azimuth",
                            bands={
                                "2.4": BandConfig(enabled=False),
                                "5": BandConfig(enabled=True, antenna_id="ant-omni",
                                                channel=36, width_mhz=80),
                                "6": BandConfig(enabled=False),
                            },
                            tx_power_dbm=20.0, spatial_streams=2,
                            guard_interval_us=800, est_phy_mbps=1200.5,
                            channel_source="optimizer"),
                    APRecord(id="ap-2", name="6G-OFFICE", enabled=False, x_ft=60.0, y_ft=40.0,
                            mounting_height_ft=10.0, rotation_deg=0.0,
                            pattern_plane="elevation",
                            bands={
                                "2.4": BandConfig(enabled=False),
                                "5": BandConfig(enabled=False),
                                "6": BandConfig(enabled=True, antenna_id="ant-dir",
                                                channel="1", width_mhz=160),
                            },
                            tx_power_dbm=17.0, spatial_streams=1,
                            guard_interval_us=1600, est_phy_mbps=0.0,
                            channel_source="manual"),
                ],
                view_state=ViewState(zoom=1.5, pan_ft=[-3.0, 7.5],
                                    layer_visibility={"walls": True, "aps": False},
                                    floor_lock=False),
                default_ceiling_height_ft=10.0,
            ),
            FloorDesign(
                floor_id="floor_2",
                name="Upper",
                calibration=Calibration(width_px=800, height_px=600, feet_per_pixel=0.2,
                                        image_sha256="f" * 64, origin_anchor_ft=None),
                walls=[],
                obstacles=[],
                ceiling_zones=[],
                aps=[],
                view_state=ViewState(),
                default_ceiling_height_ft=9.0,
            ),
        ],
    )
    return project


# ---------------------------------------------------------------------------
# ZIP layout
# ---------------------------------------------------------------------------


def test_save_bundle_layout_matches_spec(tmp_path):
    project = _fully_populated_project()
    path = tmp_path / "site.wsurvey"
    save_bundle(project, str(path))

    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())
    assert names == {
        "project.json",
        "floors/floor_1/floor.json",
        "floors/floor_2/floor.json",
    }
    with zipfile.ZipFile(path) as zf:
        proj = json.loads(zf.read("project.json"))
    assert proj["schema_version"] == "1.3"
    assert isinstance(proj["schema_version"], str)
    assert proj["site_name"] == "Round-trip campus"
    assert proj["default_floors"] == [
        {"floor_id": "floor_1", "name": "Ground"},
        {"floor_id": "floor_2", "name": "Upper"},
    ]


# ---------------------------------------------------------------------------
# round-trip fidelity
# ---------------------------------------------------------------------------


def test_round_trip_preserves_every_floor_field(tmp_path):
    """save_bundle(load_bundle(p)) == load_bundle(p) semantically: every
    floor.json field survives (walls, obstacles, ceiling_zones, aps,
    view_state, calibration, default_ceiling_height_ft)."""
    original = _fully_populated_project()
    path = tmp_path / "site.wsurvey"
    save_bundle(original, str(path))

    loaded = load_bundle(str(path))
    assert loaded.schema_version == "1.3"
    assert loaded.site_name == original.site_name
    assert loaded.created_at == original.created_at
    assert len(loaded.floors) == 2

    for orig, got in zip(original.floors, loaded.floors):
        assert got == orig  # dataclass equality across every declared field
        assert got.floor_id == orig.floor_id
        assert got.name == orig.name
        assert got.calibration == orig.calibration
        assert got.walls == orig.walls
        assert got.obstacles == orig.obstacles
        assert got.ceiling_zones == orig.ceiling_zones
        assert got.aps == orig.aps
        assert got.view_state == orig.view_state
        assert got.default_ceiling_height_ft == orig.default_ceiling_height_ft

    # channel types preserved exactly (str for 6 GHz, int for 5 GHz)
    ap_types = {}
    for ap in loaded.floors[0].aps:
        enabled_bands = [b for b in VALID_BANDS if ap.bands[b].enabled]
        band = enabled_bands[0] if enabled_bands else "5"
        ap_types[ap.id] = type(ap.bands[band].channel).__name__
    assert ap_types == {"ap-1": "int", "ap-2": "str"}


def test_round_trip_with_imported_floor_plan_is_stable(tmp_path):
    """Round-trip through an imported PNG: save -> load -> save -> load is
    semantically identical, and the sha gate passes on every load."""
    project = _fully_populated_project()
    png = tmp_path / "plan.png"
    png.write_bytes(_png_bytes(b"floor1"))
    import_floor_plan(project, "floor_1", str(png))

    path = tmp_path / "site.wsurvey"
    save_bundle(project, str(path))
    first = load_bundle(str(path))
    assert get_floor_plan_bytes(first, "floor_1") == _png_bytes(b"floor1")

    save_bundle(first, str(path))  # re-save a loaded bundle
    second = load_bundle(str(path))
    assert second == first
    assert get_floor_plan_bytes(second, "floor_1") == _png_bytes(b"floor1")
    # floor without an imported plan stays plan-less
    assert get_floor_plan_bytes(second, "floor_2") is None


# ---------------------------------------------------------------------------
# schema_version gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_version", ["1.4", "1.2", 1.3, None, "1.3.0"])
def test_load_rejects_other_schema_versions(tmp_path, bad_version):
    path = tmp_path / "bad.wsurvey"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("project.json", json.dumps({"schema_version": bad_version}))
    with pytest.raises(BundleError, match="schema_version"):
        load_bundle(str(path))


def test_load_rejects_non_zip_and_missing_project(tmp_path):
    bogus = tmp_path / "bogus.wsurvey"
    bogus.write_bytes(b"not a zip at all")
    with pytest.raises(BundleError, match="cannot open bundle"):
        load_bundle(str(bogus))

    no_project = tmp_path / "empty.wsurvey"
    with zipfile.ZipFile(no_project, "w") as zf:
        zf.writestr("readme.txt", "hello")
    with pytest.raises(BundleError, match="missing project.json"):
        load_bundle(str(no_project))


# ---------------------------------------------------------------------------
# atomic save: crash simulation
# ---------------------------------------------------------------------------


def test_atomic_save_replace_crash_leaves_no_partial_bundle(tmp_path, monkeypatch):
    """os.replace raising mid-save must leave the target absent and no temp
    litter in the directory."""
    project = _fully_populated_project()
    path = tmp_path / "site.wsurvey"

    def exploding_replace(src, dst):
        raise RuntimeError("simulated crash during os.replace")

    monkeypatch.setattr(os, "replace", exploding_replace)
    with pytest.raises(RuntimeError, match="simulated crash"):
        save_bundle(project, str(path))

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []  # no temp files remain


def test_atomic_save_preserves_previous_good_bundle_on_crash(tmp_path, monkeypatch):
    """A crashed re-save must not corrupt or replace an existing good bundle."""
    project = _fully_populated_project()
    path = tmp_path / "site.wsurvey"
    save_bundle(project, str(path))
    before = path.read_bytes()

    monkeypatch.setattr(os, "replace", lambda src, dst: (_ for _ in ()).throw(
        RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        save_bundle(project, str(path))

    assert path.read_bytes() == before  # target unchanged
    assert [p.name for p in tmp_path.iterdir()] == ["site.wsurvey"]


def test_atomic_save_failure_during_write_leaves_no_litter(tmp_path, monkeypatch):
    """Failure anywhere in write/verify must clean up the temp file."""
    project = _fully_populated_project()
    path = tmp_path / "site.wsurvey"

    original_write = bundle_mod._write_bundle_zip

    def exploding_write(tmp_path_arg, design):
        original_write(tmp_path_arg, design)
        raise RuntimeError("write-stage crash")

    monkeypatch.setattr(bundle_mod, "_write_bundle_zip", exploding_write)
    with pytest.raises(RuntimeError, match="write-stage crash"):
        save_bundle(project, str(path))

    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# calibration integrity: image_sha256 gating
# ---------------------------------------------------------------------------


def test_tampered_floor_plan_png_raises_calibration_mismatch(tmp_path):
    project = _fully_populated_project()
    png = tmp_path / "plan.png"
    png.write_bytes(_png_bytes(b"original"))
    import_floor_plan(project, "floor_1", str(png))

    path = tmp_path / "site.wsurvey"
    save_bundle(project, str(path))

    # Tamper with the stored PNG inside the bundle (simulating corruption or
    # a replaced image that the calibration was never recomputed for).
    tampered = _png_bytes(b"TAMPERED")
    tampered_path = tmp_path / "tampered.wsurvey"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(
        tampered_path, "w", compression=zipfile.ZIP_DEFLATED
    ) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "floors/floor_1/assets/floor_plan.png":
                data = tampered
            dst.writestr(item, data)

    with pytest.raises(CalibrationMismatch) as excinfo:
        load_bundle(str(tampered_path))
    mismatches = excinfo.value.mismatches
    assert len(mismatches) == 1
    assert mismatches[0]["floor_id"] == "floor_1"
    assert mismatches[0]["expected"] == hashlib.sha256(_png_bytes(b"original")).hexdigest()
    assert mismatches[0]["actual"] == hashlib.sha256(tampered).hexdigest()


def test_untampered_bundle_passes_sha_gate(tmp_path):
    project = _fully_populated_project()
    png = tmp_path / "plan.png"
    png.write_bytes(_png_bytes(b"good"))
    import_floor_plan(project, "floor_1", str(png))
    path = tmp_path / "site.wsurvey"
    save_bundle(project, str(path))
    loaded = load_bundle(str(path))  # must not raise
    assert loaded.floors[0].calibration.image_sha256 == hashlib.sha256(
        _png_bytes(b"good")).hexdigest()


def test_missing_declared_asset_member_is_rejected(tmp_path):
    """floor.json declaring an asset whose ZIP member is absent must fail
    loudly rather than silently loading an uncalibrated floor."""
    project = _fully_populated_project()
    png = tmp_path / "plan.png"
    png.write_bytes(_png_bytes(b"x"))
    import_floor_plan(project, "floor_1", str(png))

    path = tmp_path / "site.wsurvey"
    save_bundle(project, str(path))

    broken = tmp_path / "broken.wsurvey"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(
        broken, "w", compression=zipfile.ZIP_DEFLATED
    ) as dst:
        for item in src.infolist():
            if item.filename == "floors/floor_1/assets/floor_plan.png":
                continue  # drop the PNG member, keep floor.json's declaration
            dst.writestr(item, src.read(item.filename))

    with pytest.raises(BundleError, match="missing"):
        load_bundle(str(broken))


# ---------------------------------------------------------------------------
# copy-on-import
# ---------------------------------------------------------------------------


def test_import_floor_plan_copies_bytes_and_stores_relative_path_only(tmp_path):
    project = _fully_populated_project()
    external = tmp_path / "external" / "floor_plan.png"
    external.parent.mkdir()
    external.write_bytes(_png_bytes(b"import-me"))
    before_sha = project.floors[0].calibration.image_sha256

    relpath = import_floor_plan(project, "floor_1", str(external))
    assert relpath == FLOOR_PLAN_ASSET_RELPATH == "assets/floor_plan.png"
    assert get_floor_plan_bytes(project, "floor_1") == _png_bytes(b"import-me")
    # calibration sha updated to the copied bytes
    assert project.floors[0].calibration.image_sha256 == hashlib.sha256(
        _png_bytes(b"import-me")).hexdigest()
    assert before_sha != project.floors[0].calibration.image_sha256

    path = tmp_path / "site.wsurvey"
    save_bundle(project, str(path))
    with zipfile.ZipFile(path) as zf:
        assert "floors/floor_1/assets/floor_plan.png" in zf.namelist()
        floor_json = json.loads(zf.read("floors/floor_1/floor.json"))
        # relative path only — the absolute source path never appears
        assert floor_json["floor_plan_asset"] == "assets/floor_plan.png"
        assert str(external) not in json.dumps(floor_json)
        for name in zf.namelist():
            if name.endswith(".json"):
                assert str(tmp_path) not in zf.read(name).decode("utf-8")


def test_import_floor_plan_unknown_floor_id_raises(tmp_path):
    project = _fully_populated_project()
    png = tmp_path / "plan.png"
    png.write_bytes(b"payload")
    with pytest.raises(KeyError):
        import_floor_plan(project, "floor_99", str(png))


def test_import_floor_plan_missing_file_raises(tmp_path):
    project = _fully_populated_project()
    with pytest.raises(FileNotFoundError):
        import_floor_plan(project, "floor_1", str(tmp_path / "does-not-exist.png"))


# ---------------------------------------------------------------------------
# headless guarantee
# ---------------------------------------------------------------------------


def test_bundle_module_imports_no_qt():
    import sys

    assert "PyQt6" not in sys.modules
    src = open(bundle_mod.__file__, encoding="utf-8").read()
    assert "import PyQt6" not in src and "from PyQt6" not in src
