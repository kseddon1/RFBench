# SPDX-License-Identifier: MIT
"""RF calibration from measured surveys (goal v1.7.1) — headless engine.

Closes the loop predict -> measure -> correct -> re-predict. Pure NumPy +
stdlib (+ PyYAML for config, already an RFBench dependency); NO Qt and NO
network imports — collection lives in ``rfbui/wlanscope_client.py`` and
``tools/pull_wlanscope_survey.py``.

Survey file (sidecar JSON, own ``schema_version "1.0"``)
-------------------------------------------------------
``sensors`` (wlanscope nodes: id, host, position, band, role fixed|mobile),
``targets`` (BSSID -> design AP id mapping), ``samples`` (one RSSI reading:
t, x_ft, y_ft, bssid, rssi_dbm, band, channel, source, n_frames). Feet and
dBm; origin top-left, +x right, +y down.

Fit model (pinned; see docs/MATHEMATICS.md "RF calibration fit")
----------------------------------------------------------------
Samples group into POINTS by ``(source, bssid, band, x, y)`` (position
rounded to 0.1 ft) with the median RSSI. For each calibratable point::

    r = measured - predicted = c_rx + o_ap - sum_m n_{m,b} * delta_{m,b} + eps

* ``predicted`` = nearest 1-ft cell of the point's (AP, band) slice of
  :func:`rfbengine.propagation.compute_signal` with the RAW catalog losses
  (deltas are always relative to ``data/materials.json``; re-fitting replaces
  a previous calibration, it never stacks).
* ``n_{m,b}`` = proper crossings of material ``m`` on the AP -> cell-centre
  segment, counted with the exact strict-orientation test the engine charges
  (obstacle rectangles therefore count 2 crossings, matching the engine's
  known double-count — deliberately NOT fixed here).
* ``delta > 0`` => material attenuates MORE than the catalog; corrected
  loss = ``max(0, catalog + delta)``.
* ``c_rx`` = one unpenalised intercept per receiver (``source``): absorbs
  sensor/phone receive gain. ``o_ap`` = per-AP offset (TX/antenna error).
* Ridge: minimise ``||X b - r||^2 + lambda ||P b||^2`` (P = 0 on intercepts,
  1 elsewhere) via ``numpy.linalg.lstsq`` on the augmented system.
* Guards by COLUMN EXCLUSION: a (material, band) or AP column is present
  only with >= ``min_samples`` supporting points.
* Clamp -> fix -> re-solve until no free coefficient exceeds its bound.
* Deterministic: no RNG; fixed column and point ordering.

Only material deltas are ever applied (user decision, goal R10): intercepts
and AP offsets are diagnostics.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from rfbengine.floor import VALID_BANDS, APRecord, FloorDesign
from rfbengine.propagation import (
    compute_signal,
    floor_loss_segments,
    grid_dims,
    load_material_losses,
)

__all__ = [
    "SURVEY_SCHEMA_VERSION",
    "SURVEY_DEFAULTS",
    "SENSOR_ROLES",
    "EXCLUSION_REASONS",
    "SurveyError",
    "Sensor",
    "Target",
    "Sample",
    "SurveyFile",
    "SurveyPoint",
    "PointEvaluation",
    "CalibrationProposal",
    "CalibrationFitter",
    "load_survey",
    "save_survey",
    "survey_from_dict",
    "survey_to_dict",
    "validate_survey_dict",
    "load_survey_config",
    "normalize_bssid",
    "group_points",
    "crossing_counts",
    "evaluate_points",
    "calibrated_material_losses",
    "proposal_to_rf_calibration",
]

SURVEY_SCHEMA_VERSION = "1.0"

#: Module defaults for the config.yaml ``survey`` section.
SURVEY_DEFAULTS: dict[str, Any] = {
    "min_samples": 8,
    "max_delta_db": 10.0,
    "max_ap_offset_db": 6.0,
    "ridge_lambda": 1.0,
    "fit_ap_offsets": True,
    "poll_interval_s": 2.0,
    "collection_window_s": 300.0,
    "walk_dwell_s": 3.0,
}

SENSOR_ROLES: tuple[str, ...] = ("fixed", "mobile")

#: Why a point is excluded from the fit (computed at fit time, goal R8).
EXCLUSION_REASONS: tuple[str, ...] = (
    "unmapped",        # BSSID has no target -> AP mapping (neighbor / unknown TX)
    "unknown_ap",      # mapped AP id not on this floor
    "ap_disabled",
    "band_disabled",   # AP's radio for the sample band is off
    "outside_floor",
)

#: Position rounding (ft) used to group samples into points (goal R7).
POINT_POSITION_DECIMALS = 1


class SurveyError(ValueError):
    """Malformed survey file / data; ``problems`` lists every issue found."""

    def __init__(self, message: str, problems: Optional[list[str]] = None) -> None:
        super().__init__(message)
        self.problems = list(problems or [])


def normalize_bssid(bssid: Any) -> str:
    return str(bssid).strip().lower()


# ------------------------------------------------------------------ records


@dataclass
class Sensor:
    sensor_id: str
    host: str = ""
    x_ft: Optional[float] = None
    y_ft: Optional[float] = None
    band: Optional[str] = None
    role: str = "fixed"
    #: NAME of the env var holding the node's API token (never the token).
    token_env: Optional[str] = None


@dataclass
class Target:
    bssid: str
    ap_id: Optional[str] = None
    ssid: str = ""
    note: str = ""


@dataclass
class Sample:
    t: float
    x_ft: float
    y_ft: float
    bssid: str
    rssi_dbm: float
    band: str
    channel: Optional[int] = None
    source: str = ""
    n_frames: Optional[int] = None
    antenna_id: Optional[str] = None


@dataclass
class SurveyFile:
    schema_version: str = SURVEY_SCHEMA_VERSION
    created_at: str = ""
    floor_id: str = ""
    sensors: list[Sensor] = field(default_factory=list)
    targets: list[Target] = field(default_factory=list)
    samples: list[Sample] = field(default_factory=list)

    def target_map(self) -> dict[str, str]:
        """``{bssid: ap_id}`` for mapped targets only."""
        return {normalize_bssid(t.bssid): t.ap_id for t in self.targets if t.ap_id}

    def set_target(self, bssid: str, ap_id: Optional[str], ssid: str = "") -> None:
        """Create/update the mapping for ``bssid`` (``ap_id=None`` unmaps)."""
        b = normalize_bssid(bssid)
        for t in self.targets:
            if normalize_bssid(t.bssid) == b:
                t.ap_id = ap_id or None
                if ssid and not t.ssid:
                    t.ssid = ssid
                return
        self.targets.append(Target(bssid=b, ap_id=ap_id or None, ssid=ssid))

    def sensor(self, sensor_id: str) -> Optional[Sensor]:
        return next((s for s in self.sensors if s.sensor_id == sensor_id), None)


# ----------------------------------------------------------------- file I/O


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_survey_dict(d: Any) -> list[str]:
    """Every schema problem in a raw survey dict (empty list = valid)."""
    if not isinstance(d, dict):
        return ["survey must be a JSON object"]
    problems: list[str] = []
    if d.get("schema_version") != SURVEY_SCHEMA_VERSION:
        problems.append(f"schema_version must be {SURVEY_SCHEMA_VERSION!r}, "
                        f"got {d.get('schema_version')!r}")
    bad_lists = [key for key in ("sensors", "targets", "samples")
                 if not isinstance(d.get(key, []), list)]
    problems += [f"{key!r} must be a list" for key in bad_lists]
    if bad_lists:
        return problems  # cannot iterate further
    seen: set[str] = set()
    for i, s in enumerate(d.get("sensors", [])):
        if not isinstance(s, dict) or not isinstance(s.get("sensor_id"), str) or not s["sensor_id"]:
            problems.append(f"sensors[{i}] needs a string sensor_id")
            continue
        if s["sensor_id"] in seen:
            problems.append(f"sensors[{i}] duplicate sensor_id {s['sensor_id']!r}")
        seen.add(s["sensor_id"])
        if s.get("role", "fixed") not in SENSOR_ROLES:
            problems.append(f"sensors[{i}] role must be one of {SENSOR_ROLES}")
        if s.get("band") is not None and s["band"] not in VALID_BANDS:
            problems.append(f"sensors[{i}] band must be one of {VALID_BANDS} or null")
        for k in ("x_ft", "y_ft"):
            if s.get(k) is not None and not _is_num(s[k]):
                problems.append(f"sensors[{i}].{k} must be a number or null")
        if s.get("token_env") is not None and not isinstance(s["token_env"], str):
            problems.append(f"sensors[{i}].token_env must be an env var name or null")
        if s.get("role", "fixed") == "fixed" and (s.get("x_ft") is None or s.get("y_ft") is None):
            problems.append(f"sensors[{i}] fixed sensor needs x_ft and y_ft")
    for i, t in enumerate(d.get("targets", [])):
        if not isinstance(t, dict) or not isinstance(t.get("bssid"), str) or not t["bssid"]:
            problems.append(f"targets[{i}] needs a string bssid")
        elif t.get("ap_id") is not None and not isinstance(t["ap_id"], str):
            problems.append(f"targets[{i}].ap_id must be a string or null")
    for i, s in enumerate(d.get("samples", [])):
        if not isinstance(s, dict):
            problems.append(f"samples[{i}] must be an object")
            continue
        for k in ("t", "x_ft", "y_ft", "rssi_dbm"):
            if not _is_num(s.get(k)):
                problems.append(f"samples[{i}].{k} must be a finite number")
        if not isinstance(s.get("bssid"), str) or not s.get("bssid"):
            problems.append(f"samples[{i}].bssid must be a non-empty string")
        if s.get("band") not in VALID_BANDS:
            problems.append(f"samples[{i}].band must be one of {VALID_BANDS} (required)")
        if _is_num(s.get("rssi_dbm")) and not (-130.0 <= s["rssi_dbm"] < 0.0):
            problems.append(f"samples[{i}].rssi_dbm {s['rssi_dbm']} outside [-130, 0)")
        if s.get("channel") is not None and not isinstance(s["channel"], int):
            problems.append(f"samples[{i}].channel must be an integer or null")
    return problems


def survey_from_dict(d: dict) -> SurveyFile:
    problems = validate_survey_dict(d)
    if problems:
        raise SurveyError(f"invalid survey ({len(problems)} problem(s)): {problems[0]}",
                          problems)
    return SurveyFile(
        schema_version=SURVEY_SCHEMA_VERSION,
        created_at=str(d.get("created_at", "")),
        floor_id=str(d.get("floor_id", "")),
        sensors=[Sensor(sensor_id=s["sensor_id"], host=str(s.get("host", "")),
                        x_ft=None if s.get("x_ft") is None else float(s["x_ft"]),
                        y_ft=None if s.get("y_ft") is None else float(s["y_ft"]),
                        band=s.get("band"), role=s.get("role", "fixed"),
                        token_env=s.get("token_env") or None)
                 for s in d.get("sensors", [])],
        targets=[Target(bssid=normalize_bssid(t["bssid"]), ap_id=t.get("ap_id") or None,
                        ssid=str(t.get("ssid") or ""), note=str(t.get("note") or ""))
                 for t in d.get("targets", [])],
        samples=[Sample(t=float(s["t"]), x_ft=float(s["x_ft"]), y_ft=float(s["y_ft"]),
                        bssid=normalize_bssid(s["bssid"]), rssi_dbm=float(s["rssi_dbm"]),
                        band=s["band"], channel=s.get("channel"),
                        source=str(s.get("source", "")), n_frames=s.get("n_frames"),
                        antenna_id=s.get("antenna_id"))
                 for s in d.get("samples", [])],
    )


def survey_to_dict(sf: SurveyFile) -> dict:
    def clean(rec: Any) -> dict:
        return {k: v for k, v in asdict(rec).items() if v is not None}
    return {
        "schema_version": SURVEY_SCHEMA_VERSION,
        "created_at": sf.created_at,
        "floor_id": sf.floor_id,
        "sensors": [clean(s) for s in sf.sensors],
        "targets": [asdict(t) for t in sf.targets],
        "samples": [clean(s) for s in sf.samples],
    }


def load_survey(path: Any) -> SurveyFile:
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SurveyError(f"cannot read survey {p}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SurveyError(f"survey {p} is not valid JSON: {exc}") from exc
    return survey_from_dict(data)


def save_survey(sf: SurveyFile, path: Any) -> None:
    """Validate then write atomically (tmp file + replace in the same dir)."""
    d = survey_to_dict(sf)
    problems = validate_survey_dict(d)
    if problems:
        raise SurveyError(f"refusing to save invalid survey: {problems[0]}", problems)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_survey_config(config_path: Any = "config.yaml", **overrides: Any) -> dict:
    """``survey`` config section merged over :data:`SURVEY_DEFAULTS`.

    Missing/malformed config is not fatal (module defaults), mirroring
    ``algo_opt``. Explicit ``overrides`` (not None) win.
    """
    cfg = dict(SURVEY_DEFAULTS)
    try:
        import yaml  # local: keeps import cost off the survey file path

        with open(config_path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        section = data.get("survey") if isinstance(data, dict) else None
        if isinstance(section, dict):
            for k in SURVEY_DEFAULTS:
                if k in section and section[k] is not None:
                    cfg[k] = section[k]
    except Exception:  # noqa: BLE001 — OSError/YAMLError: fall back to defaults
        pass
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["min_samples"] = int(cfg["min_samples"])
    for k in ("max_delta_db", "max_ap_offset_db", "ridge_lambda", "poll_interval_s",
              "collection_window_s", "walk_dwell_s"):
        cfg[k] = float(cfg[k])
    cfg["fit_ap_offsets"] = bool(cfg["fit_ap_offsets"])
    return cfg


# --------------------------------------------------------------- points


@dataclass(frozen=True)
class SurveyPoint:
    """Samples at one (receiver, BSSID, band, position) — one observation."""

    source: str
    bssid: str
    band: str
    x_ft: float
    y_ft: float
    rssi_dbm: float  # median of the grouped samples
    n_samples: int
    channel: Optional[int]


def group_points(samples: list[Sample]) -> list[SurveyPoint]:
    """Group samples into points (goal R7), deterministically ordered."""
    groups: dict[tuple, list[Sample]] = {}
    for s in samples:
        key = (s.source, normalize_bssid(s.bssid), s.band,
               round(float(s.x_ft), POINT_POSITION_DECIMALS),
               round(float(s.y_ft), POINT_POSITION_DECIMALS))
        groups.setdefault(key, []).append(s)
    out = []
    for key in sorted(groups):
        ss = groups[key]
        chans = sorted({s.channel for s in ss if s.channel is not None})
        out.append(SurveyPoint(
            source=key[0], bssid=key[1], band=key[2], x_ft=key[3], y_ft=key[4],
            rssi_dbm=float(statistics.median(s.rssi_dbm for s in ss)),
            n_samples=len(ss), channel=chans[0] if len(chans) == 1 else None,
        ))
    return out


# ------------------------------------------------------- material crossings


def crossing_counts(floor: FloorDesign, ap: APRecord, x_ft: float,
                    y_ft: float) -> dict[str, int]:
    """Material crossings on the AP -> (x_ft, y_ft) segment.

    Scalar mirror of the strict proper-crossing test in
    ``propagation._ap_block`` (same orientation expressions and strict
    inequalities), so a count here is exactly a crossing the engine charges.
    Obstacles contribute their 4 edges (engine double-count semantics).
    """
    ax, ay = float(ap.x_ft), float(ap.y_ft)
    dX, dY = float(x_ft) - ax, float(y_ft) - ay
    counts: dict[str, int] = {}
    for x1s, y1s, x2s, y2s, mid in floor_loss_segments(floor):
        dxs, dys = x2s - x1s, y2s - y1s
        t1 = dxs * (ay - y1s) - dys * (ax - x1s)
        if t1 == 0.0:
            continue
        s1 = dX * (y1s - ay) - dY * (x1s - ax)
        s2 = dX * (y2s - ay) - dY * (x2s - ax)
        if not (s1 * s2 < 0.0):
            continue
        t2 = (dX * (-dys) + t1) + dxs * dY
        if (t2 < 0.0) if t1 > 0.0 else (t2 > 0.0):
            counts[mid] = counts.get(mid, 0) + 1
    return counts


@dataclass
class PointEvaluation:
    point: SurveyPoint
    ap_id: Optional[str]
    excluded: Optional[str] = None   # one of EXCLUSION_REASONS, or None
    predicted_dbm: Optional[float] = None
    residual_db: Optional[float] = None  # measured - predicted
    crossings: dict[str, int] = field(default_factory=dict)
    warning: Optional[str] = None


def _radio_index(floor: FloorDesign) -> dict[tuple[str, str], int]:
    idx: dict[tuple[str, str], int] = {}
    k = 0
    for ap in floor.aps:
        if not ap.enabled:
            continue
        for band in VALID_BANDS:
            if ap.bands[band].enabled:
                idx[(ap.id, band)] = k
                k += 1
    return idx


def evaluate_points(floor: FloorDesign, points: list[SurveyPoint],
                    targets: dict[str, str],
                    material_losses: Optional[dict] = None,
                    tensor: Optional[np.ndarray] = None) -> list[PointEvaluation]:
    """Predicted RSSI, residual and crossings for each point (1-ft grid).

    Exclusions are decided from the CURRENT mapping (goal R8). ``tensor``
    may be a precomputed ``compute_signal(floor, 1.0, material_losses)``.
    """
    aps = {ap.id: ap for ap in floor.aps}
    gy, gx = grid_dims(floor, 1.0)
    evals: list[PointEvaluation] = []
    for p in points:
        ap_id = targets.get(p.bssid)
        ev = PointEvaluation(point=p, ap_id=ap_id)
        ap = aps.get(ap_id) if ap_id else None
        if not ap_id:
            ev.excluded = "unmapped"
        elif ap is None:
            ev.excluded = "unknown_ap"
        elif not ap.enabled:
            ev.excluded = "ap_disabled"
        elif not ap.bands[p.band].enabled:
            ev.excluded = "band_disabled"
        elif not (0.0 <= p.x_ft < gx and 0.0 <= p.y_ft < gy):
            ev.excluded = "outside_floor"
        evals.append(ev)
    live = [ev for ev in evals if ev.excluded is None]
    if not live:
        return evals
    if tensor is None:
        tensor = compute_signal(floor, 1.0, material_losses=material_losses)
    radio = _radio_index(floor)
    for ev in live:
        p, ap = ev.point, aps[ev.ap_id]
        j = min(int(math.floor(p.x_ft)), gx - 1)
        i = min(int(math.floor(p.y_ft)), gy - 1)
        ev.predicted_dbm = float(tensor[i, j, radio[(ap.id, p.band)]])
        ev.residual_db = p.rssi_dbm - ev.predicted_dbm
        # Crossings to the CELL CENTRE: exactly the ray the prediction used.
        ev.crossings = crossing_counts(floor, ap, j + 0.5, i + 0.5)
        cfg_ch = ap.bands[p.band].channel
        if p.channel is not None and cfg_ch is not None and int(cfg_ch) != int(p.channel):
            ev.warning = (f"measured on ch {p.channel}, AP {ap.id} configured "
                          f"for ch {cfg_ch} ({p.band} GHz)")
    return evals


# ------------------------------------------------------------------ fit


@dataclass
class CalibrationProposal:
    global_offset_db: float
    receiver_offsets_db: dict[str, float]
    ap_offsets_db: dict[str, float]
    material_deltas_db: dict[str, dict[str, float]]   # {material_id: {band: delta}}
    insufficient: list[tuple[str, str]]               # (material, band) seen but < min_samples
    support: dict[tuple[str, str], int]               # points per observed (material, band)
    clamped: list[str]
    stats: dict
    evaluations: list[PointEvaluation] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not any(d for v in self.material_deltas_db.values() for d in v.values())


def _rms(v: np.ndarray) -> float:
    return float(math.sqrt(float(np.mean(v * v)))) if v.size else 0.0


def _mae(v: np.ndarray) -> float:
    return float(np.mean(np.abs(v))) if v.size else 0.0


def _demean_by(res: np.ndarray, groups: list[str]) -> np.ndarray:
    """Subtract each receiver's mean residual (removes receive-gain offsets)."""
    out = res.astype(np.float64).copy()
    for g in sorted(set(groups)):
        m = np.array([x == g for x in groups])
        out[m] -= out[m].mean()
    return out


class CalibrationFitter:
    """Ridge fit of per-(material, band) loss deltas from survey points."""

    def __init__(self, *, config_path: Any = "config.yaml", **overrides: Any) -> None:
        self.config = load_survey_config(config_path, **overrides)

    def fit(self, floor: FloorDesign, sf: SurveyFile,
            targets: Optional[dict[str, str]] = None,
            base_losses: Optional[dict] = None) -> CalibrationProposal:
        cfg = self.config
        catalog = base_losses if base_losses is not None else load_material_losses()
        targets = {normalize_bssid(k): v for k, v in
                   (targets if targets is not None else sf.target_map()).items() if v}
        points = group_points(sf.samples)
        evals = evaluate_points(floor, points, targets, material_losses=catalog)
        live = [ev for ev in evals if ev.excluded is None]
        excluded_by: dict[str, int] = {}
        for ev in evals:
            if ev.excluded:
                excluded_by[ev.excluded] = excluded_by.get(ev.excluded, 0) + 1

        min_n = cfg["min_samples"]
        support: dict[tuple[str, str], int] = {}
        for ev in live:
            for mid, n in ev.crossings.items():
                if n > 0:
                    key = (mid, ev.point.band)
                    support[key] = support.get(key, 0) + 1
        mat_cols = sorted(k for k, n in support.items() if n >= min_n)
        insufficient = sorted(k for k, n in support.items() if n < min_n)
        ap_support: dict[str, int] = {}
        for ev in live:
            ap_support[ev.ap_id] = ap_support.get(ev.ap_id, 0) + 1
        ap_cols = (sorted(a for a, n in ap_support.items() if n >= min_n)
                   if cfg["fit_ap_offsets"] else [])
        receivers = sorted({ev.point.source for ev in live})

        stats: dict[str, Any] = {
            "n_points": len(live), "n_excluded": len(evals) - len(live),
            "excluded_by_reason": excluded_by, "n_samples": len(sf.samples),
            "points_per_band": {b: sum(1 for ev in live if ev.point.band == b)
                                for b in VALID_BANDS},
            "warnings": sorted({ev.warning for ev in live if ev.warning}),
        }
        if not live:
            stats.update(rmse_before_db=0.0, mae_before_db=0.0, rmse_fit_db=0.0,
                         mae_fit_db=0.0, rmse_applied_db=0.0, mae_applied_db=0.0)
            return CalibrationProposal(0.0, {}, {}, {}, insufficient, support, [],
                                       stats, evals)

        n_rx, n_ap = len(receivers), len(ap_cols)
        n_cols = n_rx + n_ap + len(mat_cols)
        X = np.zeros((len(live), n_cols), dtype=np.float64)
        y = np.array([ev.residual_db for ev in live], dtype=np.float64)
        rx_i = {r: k for k, r in enumerate(receivers)}
        ap_i = {a: n_rx + k for k, a in enumerate(ap_cols)}
        mat_i = {m: n_rx + n_ap + k for k, m in enumerate(mat_cols)}
        for row, ev in enumerate(live):
            X[row, rx_i[ev.point.source]] = 1.0
            if ev.ap_id in ap_i:
                X[row, ap_i[ev.ap_id]] = 1.0
            for mid, n in ev.crossings.items():
                col = mat_i.get((mid, ev.point.band))
                if col is not None:
                    X[row, col] = -float(n)  # r = ... - n * delta
        bound = np.full(n_cols, np.inf)
        bound[n_rx:n_rx + n_ap] = cfg["max_ap_offset_db"]
        bound[n_rx + n_ap:] = cfg["max_delta_db"]
        penal = np.ones(n_cols)
        penal[:n_rx] = 0.0  # intercepts unpenalised (goal R4)

        beta = np.zeros(n_cols)
        fixed = np.zeros(n_cols, dtype=bool)
        lam = math.sqrt(max(cfg["ridge_lambda"], 0.0))
        for _ in range(n_cols + 1):  # clamp -> fix -> re-solve (goal R6)
            free = np.flatnonzero(~fixed)
            r_adj = y - X[:, fixed] @ beta[fixed]
            A = np.vstack([X[:, free], lam * np.diag(penal[free])])
            b = np.concatenate([r_adj, np.zeros(free.size)])
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            beta[free] = sol
            over = free[np.abs(sol) > bound[free]]
            if over.size == 0:
                break
            beta[over] = np.sign(beta[over]) * bound[over]
            fixed[over] = True
        clamped = ([f"ap:{a}" for a in ap_cols if fixed[ap_i[a]]] +
                   [f"{m}@{b}" for (m, b) in mat_cols if fixed[mat_i[(m, b)]]])

        rx_off = {r: float(beta[rx_i[r]]) for r in receivers}
        rx_counts = [ev.point.source for ev in live]
        global_off = float(np.mean([rx_off[r] for r in rx_counts]))
        deltas: dict[str, dict[str, float]] = {}
        for (mid, band) in mat_cols:
            deltas.setdefault(mid, {})[band] = float(beta[mat_i[(mid, band)]])

        # Stats (goal R10). "before"/"applied" remove per-receiver mean offsets
        # so they compare like with like against "fit".
        before = _demean_by(y, rx_counts)
        fit_res = y - X @ beta
        applied_losses = calibrated_material_losses(
            catalog, {"material_deltas_db": deltas})
        re_evals = evaluate_points(floor, [ev.point for ev in live], targets,
                                   material_losses=applied_losses)
        applied = _demean_by(np.array([ev.residual_db for ev in re_evals]), rx_counts)
        stats.update(
            rmse_before_raw_db=_rms(y), rmse_before_db=_rms(before),
            mae_before_db=_mae(before), rmse_fit_db=_rms(fit_res),
            mae_fit_db=_mae(fit_res), rmse_applied_db=_rms(applied),
            mae_applied_db=_mae(applied),
            per_band={b: _band_stats(live, before, applied, b) for b in VALID_BANDS},
        )
        return CalibrationProposal(
            global_offset_db=global_off, receiver_offsets_db=rx_off,
            ap_offsets_db={a: float(beta[ap_i[a]]) for a in ap_cols},
            material_deltas_db=deltas, insufficient=insufficient, support=support,
            clamped=clamped, stats=stats, evaluations=evals,
        )


def _band_stats(live: list[PointEvaluation], before: np.ndarray,
                applied: np.ndarray, band: str) -> dict:
    m = np.array([ev.point.band == band for ev in live])
    return {"n_points": int(m.sum()),
            "rmse_before_db": _rms(before[m]), "rmse_applied_db": _rms(applied[m])}


# ------------------------------------------------------------- apply path


def calibrated_material_losses(catalog: dict[str, dict[str, float]],
                               rf_calibration: Optional[dict]) -> dict[str, dict[str, float]]:
    """Catalog + applied deltas, floored at 0 dB. Never mutates ``catalog``.

    Deltas for materials/bands absent from the catalog are ignored (the
    catalog is the authority on which materials exist).
    """
    out = {mid: dict(bands) for mid, bands in catalog.items()}
    if not rf_calibration:
        return out
    for mid, bands in (rf_calibration.get("material_deltas_db") or {}).items():
        if mid not in out:
            continue
        for band, delta in bands.items():
            if band in out[mid]:
                out[mid][band] = max(0.0, out[mid][band] + float(delta))
    return out


def proposal_to_rf_calibration(proposal: CalibrationProposal, *,
                               source_floor_id: str, applied_at: str) -> dict:
    """JSON-ready ``rf_calibration`` bundle value (goal §3 + R10/R11)."""
    stats = {k: v for k, v in proposal.stats.items() if k != "warnings"}
    return {
        "applied_at": applied_at,
        "source_floor_id": source_floor_id,
        "global_offset_db": round(proposal.global_offset_db, 3),
        "receiver_offsets_db": {k: round(v, 3) for k, v in proposal.receiver_offsets_db.items()},
        "ap_offsets_db": {k: round(v, 3) for k, v in proposal.ap_offsets_db.items()},
        "material_deltas_db": {m: {b: round(d, 3) for b, d in bands.items()}
                               for m, bands in proposal.material_deltas_db.items()},
        "offsets_applied": False,  # diagnostics only (goal R10)
        "stats": json.loads(json.dumps(stats)),
    }
