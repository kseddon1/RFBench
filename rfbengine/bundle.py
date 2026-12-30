# SPDX-License-Identifier: MIT
"""RFBench bundle I/O — ``.wsurvey`` ZIP load/save (M1 wave 2).

Contract (docs/ARCHITECTURE.md §bundle.py; goal spec §3, §4):

- ZIP layout::

      site_design.wsurvey
      ├── project.json            # schema_version "1.3" (string), site metadata
      ├── floors/
      │   ├── floor_1/
      │   │   ├── floor.json      # calibration, walls, obstacles, ceiling_zones,
      │   │   │                   # aps, view_state, default_ceiling_height_ft
      │   │   └── assets/floor_plan.png
      │   └── floor_2/...
      ├── libraries/              # optional (not written by this module)
      ├── validation/             # optional (not written by this module)
      └── exports/                # optional (not written by this module)

- ``schema_version`` is the STRING ``"1.3"`` everywhere. :func:`load_bundle`
  rejects any other value with a clear :class:`BundleError` (migration path
  reserved for ``"1.4"`` — deliberately NOT implemented).
- Relative paths only inside ``floor.json``: an imported floor plan is
  referenced as ``"assets/floor_plan.png"`` relative to the floor directory;
  absolute paths are never stored.
- Atomic save (spec §3): write to a temp file in the SAME directory, verify
  (``zipfile.testzip`` + JSON parse of every member), then ``os.replace``.
  A failure at any stage leaves no partially written bundle and no temp litter.
- Calibration integrity (spec §3): ``width_px``, ``height_px``,
  ``feet_per_pixel``, ``image_sha256`` are persisted per floor in
  ``floor.json``. On load, the sha256 of the stored PNG is recomputed and
  compared; any mismatch raises :class:`CalibrationMismatch` so the caller
  (UI, M2) can offer recalibrate / replace / proceed-at-own-risk. The engine
  never silently reuses tensors across a calibration change.
- Copy-on-import (spec §3): :func:`import_floor_plan` copies the external
  PNG bytes into the design's in-memory asset store (written into the bundle
  ``assets/`` directory on save) and updates ``calibration.image_sha256``.

Headless: pure stdlib (zipfile/json/hashlib/os/tempfile). No Qt, no numpy
dependency beyond what floor.py already pulls in.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import zipfile
from typing import Any, Optional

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

__all__ = [
    "SCHEMA_VERSION",
    "BUNDLE_SUFFIX",
    "FLOOR_PLAN_ASSET_RELPATH",
    "BundleError",
    "CalibrationMismatch",
    "import_floor_plan",
    "load_bundle",
    "save_bundle",
    "floor_plan_asset_relpath",
    "get_floor_plan_bytes",
]

#: The only schema_version this build reads/writes. String, per spec §1/§3.
SCHEMA_VERSION: str = "1.3"

#: Canonical bundle file suffix.
BUNDLE_SUFFIX: str = ".wsurvey"

#: Relative path (inside a floor directory) where an imported floor plan PNG
#: lives, both in the ZIP layout and in ``floor.json``'s ``floor_plan_asset``
#: key. Relative paths only — never store absolute paths (spec §3).
FLOOR_PLAN_ASSET_RELPATH: str = "assets/floor_plan.png"

# Attribute names used to carry non-dataclass state (asset bytes / relative
# paths) on ProjectDesign / FloorDesign instances. Dataclasses allow extra
# attribute assignment; declared fields stay untouched so dataclass equality
# (round-trip fidelity) is unaffected.
_ASSETS_ATTR = "_floor_plan_assets"  # dict[floor_id -> bytes] on ProjectDesign
_ASSET_PATH_ATTR = "_floor_plan_asset"  # str | None on FloorDesign

_FLOOR_JSON_RE = re.compile(r"^floors/([^/]+)/floor\.json$")


class BundleError(Exception):
    """Raised for unreadable/malformed/unversioned bundles."""


class CalibrationMismatch(BundleError):
    """A floor's stored floor-plan PNG no longer matches its
    ``calibration.image_sha256`` (spec §3 integrity gate).

    ``mismatches`` is a list of dicts ``{"floor_id", "expected", "actual"}``.
    The caller decides recalibrate / replace image / proceed-at-own-risk;
    the engine must not silently reuse tensors.
    """

    def __init__(self, mismatches: list[dict[str, Any]]):
        self.mismatches: list[dict[str, Any]] = list(mismatches)
        detail = "; ".join(
            f"{m['floor_id']}: stored {m['expected']!r} != recomputed {m['actual']!r}"
            for m in self.mismatches
        )
        super().__init__(
            f"calibration image sha256 mismatch for {len(self.mismatches)} "
            f"floor(s): {detail}"
        )


# --------------------------------------------------------------------------
# serialization helpers (floor.json / project.json members)
# --------------------------------------------------------------------------


def _calibration_to_dict(cal: Calibration) -> dict[str, Any]:
    return {
        "width_px": cal.width_px,
        "height_px": cal.height_px,
        "feet_per_pixel": cal.feet_per_pixel,
        "image_sha256": cal.image_sha256,
        "origin_anchor_ft": cal.origin_anchor_ft,
    }


def _calibration_from_dict(d: dict[str, Any]) -> Calibration:
    return Calibration(
        width_px=int(d["width_px"]),
        height_px=int(d["height_px"]),
        feet_per_pixel=float(d["feet_per_pixel"]),
        image_sha256=str(d["image_sha256"]),
        origin_anchor_ft=d.get("origin_anchor_ft"),
    )


def _wall_to_dict(w: Wall) -> dict[str, Any]:
    return {
        "id": w.id,
        "points_ft": [list(map(float, p)) for p in w.points_ft],
        "material_id": w.material_id,
        "snap": w.snap,
    }


def _wall_from_dict(d: dict[str, Any]) -> Wall:
    return Wall(
        id=str(d["id"]),
        points_ft=[[float(x) for x in p] for p in d["points_ft"]],
        material_id=str(d["material_id"]),
        snap=str(d.get("snap", "0/45/90")),
    )


def _obstacle_to_dict(ob: Obstacle) -> dict[str, Any]:
    return {
        "id": ob.id,
        "type": ob.type,
        "x_ft": ob.x_ft,
        "y_ft": ob.y_ft,
        "width_ft": ob.width_ft,
        "height_ft": ob.height_ft,
        "rotation_deg": ob.rotation_deg,
        "material_id": ob.material_id,
        "blocks_ap_placement": ob.blocks_ap_placement,
    }


def _obstacle_from_dict(d: dict[str, Any]) -> Obstacle:
    return Obstacle(
        id=str(d["id"]),
        type=str(d["type"]),
        x_ft=float(d["x_ft"]),
        y_ft=float(d["y_ft"]),
        width_ft=float(d["width_ft"]),
        height_ft=float(d["height_ft"]),
        rotation_deg=float(d.get("rotation_deg", 0.0)),
        material_id=d.get("material_id"),
        blocks_ap_placement=bool(d.get("blocks_ap_placement", True)),
    )


def _zone_to_dict(z: CeilingZone) -> dict[str, Any]:
    return {
        "id": z.id,
        "polygon_ft": [list(map(float, p)) for p in z.polygon_ft],
        "ceiling_height_ft": z.ceiling_height_ft,
        # v1.5 additive field; old bundles simply lack the key (loads as "").
        "name": z.name,
        "z_order": z.z_order,
    }


def _zone_from_dict(d: dict[str, Any]) -> CeilingZone:
    return CeilingZone(
        id=str(d["id"]),
        polygon_ft=[[float(x) for x in p] for p in d["polygon_ft"]],
        ceiling_height_ft=float(d["ceiling_height_ft"]),
        name=str(d.get("name", "")),
        z_order=int(d.get("z_order", 0)),
    )


def _band_config_to_dict(bc: BandConfig) -> dict[str, Any]:
    return {
        "enabled": bc.enabled,
        "antenna_id": bc.antenna_id,
        "channel": bc.channel,  # str | int per spec §4 — preserved as-is
        "width_mhz": bc.width_mhz,
    }


def _band_config_from_dict(d: dict[str, Any], band: str) -> BandConfig:
    return BandConfig(
        enabled=bool(d.get("enabled", True)),
        antenna_id=str(d.get("antenna_id", "")),
        channel=d.get("channel", DEFAULT_CHANNEL[band]),
        width_mhz=int(d.get("width_mhz", 20)),
    )


def _ap_to_dict(ap: APRecord) -> dict[str, Any]:
    return {
        "id": ap.id,
        "name": ap.name,
        "enabled": ap.enabled,
        "x_ft": ap.x_ft,
        "y_ft": ap.y_ft,
        "mounting_height_ft": ap.mounting_height_ft,
        "rotation_deg": ap.rotation_deg,
        "pattern_plane": ap.pattern_plane,
        # Per-band radio config (v1.6+). One BandConfig per VALID_BANDS.
        "bands": {band: _band_config_to_dict(bc) for band, bc in ap.bands.items()},
        "tx_power_dbm": ap.tx_power_dbm,
        "spatial_streams": ap.spatial_streams,
        "guard_interval_us": ap.guard_interval_us,
        "est_phy_mbps": ap.est_phy_mbps,
        "channel_source": ap.channel_source,
    }


def _ap_from_dict(d: dict[str, Any]) -> APRecord:
    # Backward compatibility: old bundles (pre-v1.6) store a single
    # antenna_id / band / channel / width_mhz on the AP. Migrate to per-band:
    # the AP's band stays enabled with its antenna/channel/width; the other
    # two bands are disabled.
    bands: dict[str, BandConfig] = {}
    if "bands" in d:
        for band in VALID_BANDS:
            bc_d = d["bands"].get(band)
            if bc_d is not None:
                bands[band] = _band_config_from_dict(bc_d, band)
            else:
                bands[band] = BandConfig(enabled=False)
    else:
        single_band = str(d.get("band", "5"))
        single_ant = str(d.get("antenna_id", ""))
        single_ch = d.get("channel", DEFAULT_CHANNEL.get(single_band, 1))
        single_w = int(d.get("width_mhz", 20))
        for band in VALID_BANDS:
            if band == single_band:
                bands[band] = BandConfig(
                    enabled=True,
                    antenna_id=single_ant,
                    channel=single_ch,
                    width_mhz=single_w,
                )
            else:
                bands[band] = BandConfig(enabled=False)
    return APRecord(
        id=str(d["id"]),
        name=str(d["name"]),
        enabled=bool(d["enabled"]),
        x_ft=float(d["x_ft"]),
        y_ft=float(d["y_ft"]),
        mounting_height_ft=float(d["mounting_height_ft"]),
        rotation_deg=float(d["rotation_deg"]),
        pattern_plane=str(d["pattern_plane"]),
        bands=bands,
        tx_power_dbm=float(d["tx_power_dbm"]),
        spatial_streams=int(d["spatial_streams"]),
        guard_interval_us=int(d["guard_interval_us"]),
        est_phy_mbps=float(d.get("est_phy_mbps", 0.0)),
        channel_source=str(d.get("channel_source", "manual")),
    )


def _view_state_to_dict(vs: ViewState) -> dict[str, Any]:
    return {
        "zoom": vs.zoom,
        "pan_ft": list(vs.pan_ft),
        "layer_visibility": dict(vs.layer_visibility),
        "floor_lock": vs.floor_lock,
    }


def _view_state_from_dict(d: dict[str, Any]) -> ViewState:
    return ViewState(
        zoom=float(d.get("zoom", 1.0)),
        pan_ft=[float(x) for x in d.get("pan_ft", [0.0, 0.0])],
        layer_visibility=dict(d.get("layer_visibility", {})),
        floor_lock=bool(d.get("floor_lock", True)),
    )


def _floor_to_dict(floor: FloorDesign) -> dict[str, Any]:
    asset_relpath: Optional[str] = getattr(floor, _ASSET_PATH_ATTR, None)
    return {
        "floor_id": floor.floor_id,
        "name": floor.name,
        "calibration": _calibration_to_dict(floor.calibration),
        "walls": [_wall_to_dict(w) for w in floor.walls],
        "obstacles": [_obstacle_to_dict(ob) for ob in floor.obstacles],
        "ceiling_zones": [_zone_to_dict(z) for z in floor.ceiling_zones],
        "aps": [_ap_to_dict(ap) for ap in floor.aps],
        "view_state": _view_state_to_dict(floor.view_state),
        "default_ceiling_height_ft": floor.default_ceiling_height_ft,
        # Relative path only (spec §3): "assets/floor_plan.png" or null.
        "floor_plan_asset": asset_relpath,
    }


def _floor_from_dict(d: dict[str, Any]) -> FloorDesign:
    floor = FloorDesign(
        floor_id=str(d["floor_id"]),
        name=str(d["name"]),
        calibration=_calibration_from_dict(d["calibration"]),
        walls=[_wall_from_dict(w) for w in d.get("walls", [])],
        obstacles=[_obstacle_from_dict(o) for o in d.get("obstacles", [])],
        ceiling_zones=[_zone_from_dict(z) for z in d.get("ceiling_zones", [])],
        aps=[_ap_from_dict(a) for a in d.get("aps", [])],
        view_state=_view_state_from_dict(d.get("view_state", {})),
        default_ceiling_height_ft=float(d.get("default_ceiling_height_ft", 10.0)),
    )
    setattr(floor, _ASSET_PATH_ATTR, d.get("floor_plan_asset"))
    return floor


def _project_to_dict(project: ProjectDesign) -> dict[str, Any]:
    out: dict[str, Any] = {
        "schema_version": project.schema_version,
        "site_name": project.site_name,
        "created_at": project.created_at,
        "default_floors": [
            {"floor_id": f.floor_id, "name": f.name} for f in project.floors
        ],
    }
    # v1.7 additive-only key: absent when uncalibrated, so pre-v1.7 bundles
    # and uncalibrated saves stay byte-compatible.
    if project.rf_calibration is not None:
        out["rf_calibration"] = json.loads(json.dumps(project.rf_calibration))
    return out


def _load_rf_calibration(raw: Any) -> Optional[dict]:
    """Validate the optional v1.7 ``rf_calibration`` key (shape only)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise BundleError("project.json 'rf_calibration' must be an object")
    deltas = raw.get("material_deltas_db", {})
    if not isinstance(deltas, dict) or not all(
            isinstance(v, dict) and all(isinstance(d, (int, float)) for d in v.values())
            for v in deltas.values()):
        raise BundleError(
            "project.json 'rf_calibration.material_deltas_db' must map "
            "material_id -> {band: number}")
    return raw


def _floor_dir_sort_key(dir_name: str) -> tuple[int, int, str]:
    """Natural ordering for ``floor_N`` directories (numeric suffix first)."""
    m = re.search(r"(\d+)$", dir_name)
    if m:
        return (0, int(m.group(1)), dir_name)
    return (1, 0, dir_name)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------


def import_floor_plan(design: ProjectDesign, floor_id: str, png_path: str) -> str:
    """Copy-on-import (spec §3): copy an external floor plan PNG into the
    design's asset store and update calibration integrity.

    Reads the bytes at ``png_path``, stores them keyed by ``floor_id`` (they
    are written into ``floors/floor_N/assets/floor_plan.png`` on save), sets
    ``floor.calibration.image_sha256`` to the sha256 of the copied bytes, and
    records the RELATIVE path ``"assets/floor_plan.png"`` on the floor.
    Absolute paths are never stored anywhere.

    Returns the relative asset path (``"assets/floor_plan.png"``).
    """
    png_path = os.fspath(png_path)
    floor = next((f for f in design.floors if f.floor_id == floor_id), None)
    if floor is None:
        raise KeyError(f"no floor with floor_id {floor_id!r} in project")

    with open(png_path, "rb") as fh:
        data = fh.read()
    digest = hashlib.sha256(data).hexdigest()

    assets = getattr(design, _ASSETS_ATTR, None)
    if assets is None:
        assets = {}
        setattr(design, _ASSETS_ATTR, assets)
    assets[floor_id] = data

    floor.calibration.image_sha256 = digest
    setattr(floor, _ASSET_PATH_ATTR, FLOOR_PLAN_ASSET_RELPATH)
    return FLOOR_PLAN_ASSET_RELPATH


def floor_plan_asset_relpath(floor: FloorDesign) -> Optional[str]:
    """Relative asset path (``"assets/floor_plan.png"``) recorded on a floor
    by :func:`import_floor_plan` / :func:`load_bundle`, or ``None``."""
    return getattr(floor, _ASSET_PATH_ATTR, None)


def get_floor_plan_bytes(design: ProjectDesign, floor_id: str) -> Optional[bytes]:
    """Stored floor-plan PNG bytes for ``floor_id`` (copy-on-import store),
    or ``None`` if no plan was imported for that floor."""
    assets = getattr(design, _ASSETS_ATTR, None)
    if not assets:
        return None
    return assets.get(floor_id)


def _write_bundle_zip(tmp_path: str, design: ProjectDesign) -> None:
    """Write the full ``.wsurvey`` ZIP to ``tmp_path`` (not yet atomic)."""
    assets: dict[str, bytes] = getattr(design, _ASSETS_ATTR, None) or {}
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "project.json",
            json.dumps(_project_to_dict(design), indent=2, ensure_ascii=False),
        )
        for index, floor in enumerate(design.floors, start=1):
            dir_name = f"floors/floor_{index}"
            zf.writestr(
                f"{dir_name}/floor.json",
                json.dumps(_floor_to_dict(floor), indent=2, ensure_ascii=False),
            )
            data = assets.get(floor.floor_id)
            if data is not None:
                zf.writestr(f"{dir_name}/{FLOOR_PLAN_ASSET_RELPATH}", data)


def _verify_bundle_zip(tmp_path: str) -> None:
    """Verify a written bundle BEFORE it becomes visible at the target path:
    ZIP integrity (``testzip``) plus JSON parse of every ``.json`` member."""
    try:
        with zipfile.ZipFile(tmp_path) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise BundleError(f"bundle ZIP integrity check failed at member {bad!r}")
            for name in zf.namelist():
                if name.endswith(".json"):
                    try:
                        json.loads(zf.read(name).decode("utf-8"))
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise BundleError(f"bundle member {name!r} is not valid JSON: {exc}") from exc
    except zipfile.BadZipFile as exc:
        raise BundleError(f"written bundle is not a valid ZIP: {exc}") from exc


def save_bundle(design: ProjectDesign, path: str) -> None:
    """Atomically save ``design`` as a ``.wsurvey`` bundle at ``path``.

    Writes to a temp file in the SAME directory, verifies ZIP integrity and
    JSON-parses every member, then ``os.replace``s onto the target. Any
    failure removes the temp file and leaves the target untouched/absent —
    a partially written bundle is never observable (spec §3).
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path)) or os.curdir
    os.makedirs(directory, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(prefix=".rfbench-bundle-", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        _write_bundle_zip(tmp_path, design)
        _verify_bundle_zip(tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def load_bundle(path: str) -> ProjectDesign:
    """Load a ``.wsurvey`` bundle from ``path``.

    Validates ``schema_version == "1.3"`` (string; anything else raises
    :class:`BundleError` — the ``"1.4"`` migration path is reserved, not
    implemented), rebuilds every :class:`~rfbengine.floor.ProjectDesign`, and
    enforces calibration integrity: for each floor with a stored floor-plan
    PNG, the sha256 of the stored bytes is recomputed and compared against
    ``calibration.image_sha256``; any mismatch raises
    :class:`CalibrationMismatch` (the caller decides recalibrate/replace/
    proceed — the engine never silently reuses tensors).

    Floors without a stored PNG cannot be sha-gated; they load unconditionally.
    """
    path = os.fspath(path)
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, FileNotFoundError, OSError) as exc:
        raise BundleError(f"cannot open bundle {path!r}: {exc}") from exc

    with zf:
        names = zf.namelist()
        if "project.json" not in names:
            raise BundleError(f"bundle {path!r} is missing project.json")
        try:
            project_data = json.loads(zf.read("project.json").decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise BundleError(f"bundle member 'project.json' is not valid JSON: {exc}") from exc

        schema_version = project_data.get("schema_version")
        if schema_version != SCHEMA_VERSION:
            raise BundleError(
                f"bundle {path!r} has schema_version {schema_version!r}; this build "
                f"reads only the string {SCHEMA_VERSION!r} (migration path reserved "
                f"for '1.4', not implemented)"
            )

        floor_dirs = sorted(
            {m.group(1) for n in names if (m := _FLOOR_JSON_RE.match(n))},
            key=_floor_dir_sort_key,
        )

        floors: list[FloorDesign] = []
        assets: dict[str, bytes] = {}
        mismatches: list[dict[str, Any]] = []

        for dir_name in floor_dirs:
            member = f"floors/{dir_name}/floor.json"
            try:
                floor_data = json.loads(zf.read(member).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise BundleError(f"bundle member {member!r} is not valid JSON: {exc}") from exc
            floor = _floor_from_dict(floor_data)
            floors.append(floor)

            declared_relpath = floor_data.get("floor_plan_asset")
            asset_member = f"floors/{dir_name}/{FLOOR_PLAN_ASSET_RELPATH}"
            if declared_relpath is not None and asset_member not in names:
                raise BundleError(
                    f"bundle {path!r} floor {floor.floor_id!r} declares floor plan "
                    f"asset {declared_relpath!r} but the member is missing"
                )
            if asset_member in names:
                data = zf.read(asset_member)
                assets[floor.floor_id] = data
                setattr(floor, _ASSET_PATH_ATTR, FLOOR_PLAN_ASSET_RELPATH)
                actual = hashlib.sha256(data).hexdigest()
                if floor.calibration.image_sha256 != actual:
                    mismatches.append(
                        {
                            "floor_id": floor.floor_id,
                            "expected": floor.calibration.image_sha256,
                            "actual": actual,
                        }
                    )
            else:
                setattr(floor, _ASSET_PATH_ATTR, None)

    if mismatches:
        raise CalibrationMismatch(mismatches)

    project = ProjectDesign(
        schema_version=SCHEMA_VERSION,
        site_name=str(project_data.get("site_name", "")),
        created_at=str(project_data.get("created_at", "")),
        floors=floors,
        rf_calibration=_load_rf_calibration(project_data.get("rf_calibration")),
    )
    setattr(project, _ASSETS_ATTR, assets)
    return project
