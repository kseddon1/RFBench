# RFBench — Wireless Survey & Predictive RF Design Tool
## Goal Specification v1.4 (Hermes handoff edition)

Derived from v1.3 with contradictions resolved, units pinned, VLM adapter interface fixed,
and implementation constraints annotated for this machine (WSL2, `DISPLAY=:0`, local Ollama,
`gemma4:26b` text model, RTX 5090 / 16 GB WSL slice). No reference is made to any abandoned
simulator project.

**Target app name:** `RFBench` — repository sub-title: *wireless design workbench*
**Language:** Python
**GUI:** PyQt6 (decision recorded in §1)
**Headless engine:** pure NumPy + stdlib; importable without PyQt6 or Ollama
**Bundle format:** `.wsurvey` ZIP, `schema_version: "1.3"` (string)
**Scope:** indoor predictive wireless design only — no outdoor/macro support (outdoor deferred to a future version)
**Date:** 2026-12-26

---

## 1. Decisions resolved before handoff

| Item | Decision | Rationale |
|---|---|---|
| GUI framework | **PyQt6** (not wxPython) | Zero-copy `numpy`↔`QImage`, `QGraphicsScene` fits canvas/tools/layers, active maintenance. Verify `QApplication` starts under WSL2 X11 (`DISPLAY=:0`) in M1; `QT_QPA_PLATFORM=offscreen` for headless CI. |
| Canonical units | **Feet** for all planar geometry and heights; **dBm** for power; **MHz** for channel width | Removes the v1.3 feet-vs-meters contradiction. Internal free-space-path-loss math converts feet→meters at the RF boundary. All `_m` fields renamed to `_ft`. |
| VLM input | **Dual-path adapter**: multimodal (PNG + text) preferred; text-only (JSON metrics) fallback | Default model: `qwen4` (multimodal), with text-only JSON fallback. `gemma4:26b` is text-only — never route the PNG render to it. Configurable in `config.yaml`. |
| Propagation model name | **Multi-wall indoor attenuation** (wall-loss table from `materials.json`) | COST-231-Hata is an outdoor macrocell model; drop the label or clearly mark it as wall-loss only. |
| Deployment scope | **Indoor only** | v1.3/v1.4 targets indoor office/warehouse/retail floor plans with walls, obstacles, and ceiling zones. Outdoor/macro path-loss (terrain, tower height, long-range cells) is explicitly out of scope and deferred to a future version. |
| Grid | **1 cell/ft** default, derived from `feet_per_pixel`; float32 tensor `(grid_y, grid_x, num_radios)` | Matches tensor row/column order to the +y-down canvas origin. |
| Performance envelope | **≤100 ms** per dirty slice for ≤ 300×300 ft floor at 1 ft/cell with ≤ 30 radios | Achieved via vectorized NumPy, wall rasterization into a cost surface, and dirty-region partial recompute. Larger floors: tiled/background compute with a "computing…" overlay. |
| `best_state` persistence | Per-floor snapshot written to `<bundle>/exports/.best_state/floor_N.json` (immutable, named by iteration) | Survives bundle close/reopen; one-click revert restores floor JSON + tensor. |
| schema_version | **String** `"1.3"` everywhere; migration path reserved for `"1.4"` | Consistent between `project.json`, bundle validation, and loader code. |
| PDF export engine | **WeasyPrint** (HTML→PDF) | Headless-safe on WSL2, no X display required for the export path. |
| Performance envelope | **≤100 ms** per dirty slice for ≤ 300×300 ft floor at 1 ft/cell with ≤ 30 radios | Vectorized NumPy, wall rasterization into a cost surface, dirty-region partial recompute. Larger floors: tiled/background compute with a "computing…" overlay. |

Open questions for you remain in §14 — answer them before handing v1.4 to Hermes, or mark them "Hermes decides."

---

## 2. Product vision & scope

Build a lightweight, high-performance desktop wireless design and predictive survey tool that prioritizes essential RF workflows over commercial bloat. Architecture: headless tensor-first RF engine separated from the PyQt6 UI and the local VLM auto-tuner, so core physics can be tested headlessly and packaged cleanly.

### Core goals
1. **Multi-floor site bundles (`.wsurvey`):** independent per-floor RF designs in a portable ZIP bundle with relative `assets/` paths.
2. **Fast 2D predictive RF:** compute a 2D multi-wall `float32` signal tensor `(grid_y, grid_x, num_radios)` per floor; sub-100 ms UI responsiveness for affected slices.
3. **Actionable analysis views:** toggle between masked signal coverage (grey-out below cutoff), co-channel interference (CCI) contention, and roaming overlap (target band 20–30%).
4. **Engine-gated VLM optimization:** headless floor render + JSON metrics → local VLM proposal → strict validator → NumPy scoring gate → apply or rollback. Before/after snapshots of every optimization iteration; one-click revert to `best_state` (pre-optimization state).
5. **Installer-ready handoffs:** combined multi-floor HTML/PDF report with per-floor snapshots and CSV schedules (`ap_schedule_all_floors.csv` with `tx_power_dbm` and `tx_power_w`).

### Non-goals (intentional v1.4 cuts)
- Floor-to-floor RF bleed/propagation (floors are isolated).
- Full 3D ray-tracing or per-client 802.11k/v/r steering engines.
- Regulatory compliance engine (static channel catalog + overlap table for warnings and CCI math only).
- Global floor-plan database (layouts stay per-project inside the bundle).
- Real AP discovery / passive survey hardware integration.
- **Outdoor / macro path-loss modeling** (terrain profiles, tower heights, long-range cells). v1.4 is indoor-only; outdoor design is deferred to a future version with its own propagation engine and bundle schema.

---

## 3. Bundle & integrity contracts (`.wsurvey`)

```
site_design.wsurvey
├── project.json            # site metadata, schema_version "1.3", global defaults
├── floors/
│   ├── floor_1/
│   │   ├── floor.json      # calibration, walls, obstacles, ceiling_zones, APs, view_state
│   │   └── assets/floor_plan.png
│   └── floor_2/
│       ├── floor.json
│       └── assets/floor_plan.png
├── libraries/              # optional snapshot of materials.json & antennas.json
├── validation/             # optional analyzer sample CSVs
└── exports/                # HTML/PDF report, CSV schedules, renders, .best_state/
```

### Rules
- **Copy-on-import:** external floor plans are copied/rasterized into `assets/` on import; never referenced by absolute path outside the bundle.
- **Atomic save:** write to a temp file in the same directory, verify (ZIP integrity + JSON parse of every member), then `os.replace`. Never leave a partially written bundle.
- **Calibration integrity:** persist `width_px`, `height_px`, `feet_per_pixel`, `image_sha256` per floor. On open, recompute `image_sha256`; mismatch blocks silent tensor reuse and opens a calibration-resolution dialog (recalibrate / replace image / proceed-at-own-risk).
- **Relative paths only:** `assets/` paths inside `floor.json`; no absolute paths stored.
- `exports/` contents may be regenerated; never part of the design identity.

---

## 4. Data model (JSON schemas)

### project.json
```json
{
  "schema_version": "1.3",
  "site_name": "string",
  "created_at": "ISO-8601",
  "default_ceiling_height_ft": number,
  "default_floors": [ { "floor_id": "string", "name": "string" } ]
}
```

### floor.json
```json
{
  "floor_id": "floor_1",
  "name": "string",
  "calibration": {
    "width_px": int,
    "height_px": int,
    "feet_per_pixel": number > 0,
    "image_sha256": "hex",
    "origin_anchor_ft": { "x": number|null, "y": number|null } | null
  },
  "walls": [ { "id", "points_ft": [[x,y],...], "material_id", "snap": "0/45/90" } ],
  "obstacles": [ { "id", "type":"stairs|elevator|rack|other", "x_ft","y_ft","width_ft","height_ft","rotation_deg":0..359,"material_id":null|string,"blocks_ap_placement":true } ],
  "ceiling_zones": [ { "id", "polygon_ft": [[x,y],...], "ceiling_height_ft", "z_order": int } ],
  "aps": [ AP record ],
  "view_state": { "zoom": number, "pan_ft": [x,y], "layer_visibility": {...}, "floor_lock": true }
}
```

### AP record
```json
{
  "id": "uuid",
  "name": "string",
  "enabled": bool,
  "x_ft": number,
  "y_ft": number,
  "mounting_height_ft": number,       // zone-locked effective height; badge/tooltip in UI
  "rotation_deg": 0..359,             // azimuth pattern rotation, horizontal plane
  "pattern_plane": "azimuth"|"elevation",
  "antenna_id": "string",
  "band": "2.4"|"5"|"6",
  "channel": "string|int",
  "width_mhz": 20|40|80|160,
  "tx_power_dbm": number,
  "spatial_streams": 1..8,
  "guard_interval_us": 400|800|1600,
  "est_phy_mbps": number,             // computed, read-only
  "channel_source": "manual"|"optimizer"|"locked"
}
```

`est_phy_mbps` is a derived PHY estimate (function of band/width/NSS/GI and predicted SNR), updated when PHY-only fields change; it never triggers an RF recompute.

---

## 5. Coordinate & unit contract

- All geometry stored canonically in **feet**, origin at the floor plan's top-left corner, `+x` right, `+y` down — matching tensor row/column order `(grid_y, grid_x)`.
- `feet_per_pixel` applied at load/calibration and at canvas hit-test boundaries.
- Optional `origin_anchor_ft` applies **only** to display readouts and CSV exports (e.g. GPS-aligned survey pins); it never affects tensor math or storage.
- Conversion constant: 1 ft = 0.3048 m, applied at the FSPL boundary and in any meter-facing display.
- `tx_power_w` (export only) = `10 ** ((tx_power_dbm - 30) / 10)`.

---

## 6. Floor geometry, obstacles & ceiling zones

- **Walls:** polylines/segments with angle snapping (`0°/45°/90°`), endpoint snap, grid snap, and `material_id` referencing `libraries/materials.json`.
- **Obstacles (`obstacles[]`):** first-class rectangles (`stairs`, `elevator`, `rack`, `other`) with `x_ft`, `y_ft`, `width_ft`, `height_ft`, optional `rotation_deg`, optional `material_id` (perimeter/box loss), `blocks_ap_placement` (default `true`).
- **Ceiling-height zones (`ceiling_zones[]`):** shaded polygons defining `ceiling_height_ft` and `z_order`.
- **Auto-lock rule:** an AP inside a ceiling zone locks its effective `mounting_height_ft` to the zone height. Overlap resolution: smallest area wins; ties broken by highest `z_order`. Outside zones: `floor.default_ceiling_height_ft`. Zone-lock state is computed, not stored; badge/tooltip in UI.
- **Readability:** desaturated translucent fills (~12–18% alpha), low-contrast slate grey-out below `min_rssi_dbm`, pill/halo backgrounds behind AP labels and validation pins.

---

## 7. Canvas tools & layer controls

### Tools
Pan/zoom (cursor-anchored wheel zoom, drag-pan, fit-to-floor), two-click scale calibration, wall drawing, rectangular obstacle drawing, ceiling-zone drawing, AP placement/drag/rotate, measure/ruler, select/erase, undo/redo (`Ctrl+Z` / `Ctrl+Y`).

### Layer toggles (`layer_visibility`)
Independent checkboxes: Base Floor Image, Walls, Ceiling-Height Zones, AP Labels/Cones, Heatmap Layers, Validation Pins. Toggling visibility never mutates stored geometry or export completeness.

### Snap / lock safety (`floor_lock`)
Calibrated floor image and scale locked by default after calibration; panning/zooming/accidental drags cannot shift stored coordinates. Hit-test tolerance 8 px.

---

## 8. AP management, RF units & channel authority

- **UI:** non-modal dock/window; `QTableView` + `QAbstractTableModel`, one row per AP; active-band radio controls; Floor switcher; `Current Floor` / `All Floors` scope.
- **Core fields:** `id`/`name`, `enabled`, `x`, `y`, `mounting_height_ft` (zone-lock badge/tooltip), `rotation_deg`, `pattern_plane`, `antenna_id`, `band`, `channel`, `width_mhz`, `tx_power_dbm`, `spatial_streams`, `guard_interval_us`, computed `est_phy_mbps`, `channel_source`.
- **Tx power unit policy:** store `tx_power_dbm` canonically; inline/bulk editing displays dBm, Watts, or both; `P_W = 10 ** ((P_dBm - 30) / 10)`.
- **Bulk edits:** single `QUndoCommand` applying height (respecting zone locks; report skip count), rotation, pattern plane, antenna, Tx power (absolute or delta), band toggle, channel width, `NSS`, `GI`, channel assignment.
- **Channel catalog:** static embedded JSON (`data/channels.json`): 2.4 GHz channels 1–14, 5 GHz UNII + DFS channels, 6 GHz UNII-5..8 (1–233); widths 20/40/80/160 MHz; overlap table for CCI contention (same channel = full, adjacent channel = partial fraction). Manual channel selection per AP always allowed; optimizer reassigns only `channel_source != "locked"` channels.

---

## 9. Dirty-flag dispatcher

| Dirty class | Triggers | Action |
|---|---|---|
| **Tensor-dirty** | geometry, obstacles, ceiling zones, antenna, `rotation_deg`, `pattern_plane`, `tx_power_dbm`, band/channel/width, AP add/remove | Recompute affected `(grid_y, grid_x, num_radios)` slices; refresh Signal, CCI, Roaming views. AP count change (`num_radios` dim) = full floor recompute. |
| **PHY-only dirty** | `spatial_streams`, `guard_interval_us` | Skip RF recompute; update `est_phy_mbps` and goodput estimates only. |

Visibility toggles and view-state changes never dirty anything.

---

## 10. VLM auto-tune loop (per floor)

1. **Render:** off-screen PNG of current heatmap layer at canvas resolution.
2. **Metrics packet:** JSON — coverage % at `min_rssi_dbm` (default −67 dBm), CCI contention score, roaming overlap %, AP count, per-AP summary (position, channel, tx power, predicted cell edge).
3. **Proposal:** local VLM returns a strict-schema proposal (AP moves, rotation changes, channel reassignments of unlocked APs, tx power deltas), capped ops/turn (≤ 3 AP moves, ≤ 1 channel reassignment, ≤ 2 power changes). Model chosen per `config.yaml` (default: `qwen4` multimodal if available, else text-only JSON path).
4. **Validator:** schema + bounds + obstacle check (no AP inside `blocks_ap_placement` obstacle) + channel-lock enforcement + catalog validity + rotation range + tx-power limits. Invalid proposals rejected before scoring.
5. **Scoring gate (NumPy, deterministic):** weighted coverage − CCI penalty + roaming-overlap target-band bonus (20–30%) − AP-count penalty.
6. **Apply / rollback:** proposal applied only if `score_new ≥ score_current + min_delta` (default 0.5%). Every iteration stored as an immutable before/after snapshot; `best_state` = highest-scoring state seen; one-click revert restores `best_state` floor JSON + tensor. Max 20 iterations or convergence (Δscore < 0.1%) stops the loop.

The optimizer never writes to the bundle until the user accepts; iteration snapshots live under `exports/.best_state/` and are exported only if the user opts in.

---

## 11. Handoff exports (`exports/`)

- **Combined HTML/PDF report:** site roll-up, calibration provenance (`image_sha256`, `feet_per_pixel`), per-floor Signal/CCI/problem snapshots (embedded PNG), AP schedules, optional VLM/validation notes.
- `ap_schedule_all_floors.csv`: one row per AP per floor with `tx_power_dbm` **and** `tx_power_w`.
- Per-floor AP CSVs; optional `validation_deltas.csv` (predicted vs measured RSSI at validation pins).
- PDF engine: headless-safe (recommendation: WeasyPrint HTML→PDF; fallback reportlab). Must work without an X display (`QT_QPA_PLATFORM=offscreen` or no Qt at all in the export path).

---

## 12. Module & interface contract (for Hermes)

Suggested repository layout:

```
RFBench/
├── rfbengine/              # headless RF engine — NO Qt, NO Ollama dependency
│   ├── __init__.py
│   ├── bundle.py           # load/save .wsurvey ZIP, atomic save, image_sha256 gating
│   ├── floor.py            # FloorDesign data model + validation
│   ├── geometry.py         # feet canonical transforms, hit-test, snap, unit conversions
│   ├── propagation.py      # tensor compute, wall rasterization, per-radio slices
│   ├── metrics.py          # coverage / CCI / roaming metrics packets
│   ├── channels.py         # static channel catalog + overlap table
│   ├── scoring.py          # NumPy scoring gate
│   ├── vlm.py              # VLMProposer interface + Ollama impl + text-only fallback
│   ├── optimizer.py        # VLM loop, best_state, rollback, iteration snapshots
│   └── export.py           # HTML / PDF / CSV export
│   tests/
├── rfbui/                  # PyQt6 GUI (optional import)
│   ├── main.py
│   ├── canvas.py           # QGraphicsView canvas, tools, layers
│   ├── apmodel.py          # QAbstractTableModel for APs
│   ├── vlm_panel.py        # optimization panel + revert
│   └── export_dialog.py
├── data/
│   ├── materials.json
│   ├── antennas.json
│   └── channels.json
├── config.yaml             # VLM model, grid resolution, cutoffs, min_delta
├── tests/                  # headless engine tests; no display required
├── pyproject.toml
└── README.md
```

Key Python interfaces Hermes should implement against:

```python
# rfbengine/propagation.py
def compute_signal(floor: FloorDesign, grid_ft_per_cell: float = 1.0) -> np.ndarray:
    """float32 tensor (grid_y, grid_x, num_radios) per floor."""
...

# rfbengine/metrics.py
def metrics_packet(tensor, aps, cutoff_dbm: float = -67.0) -> MetricsPacket:
    """coverage_pct, cci_score, roaming_overlap_pct, ap_count, per_ap summary"""
...

# rfbengine/vlm.py
class VLMProposer(ABC):
    @abstractmethod
    def propose(self, render_png: bytes, metrics: MetricsPacket,
                constraints: VLMConstraints) -> VLMProposal: ...

# rfbengine/optimizer.py
class VLMFitLoop:
    def run(self, floor, max_iterations: int = 20) -> OptimizationResult:
        """returns best_state + iteration snapshots; supports one-click revert"""
...

# rfbengine/bundle.py
def load_bundle(path: str) -> ProjectDesign: ...
def save_bundle(design: ProjectDesign, path: str) -> None:   # atomic: temp + verify + replace
```

---

## 13. Test strategy

- **Engine tests run headless:** no Qt, no display, no Ollama. Golden tensor snapshots for a known floor/wall/AP layout; verify `float32` dtype and shape `(grid_y, grid_x, num_radios)`.
- **Bundle tests:** ZIP round-trip, atomic save under simulated crash (temp files cleaned), `image_sha256` mismatch gating.
- **UI tests:** `QT_QPA_PLATFORM=offscreen`; canvas hit-test, layer toggles, dirty-flag routing, AP model add/remove/bulk-edit.
- **VLM loop tests:** mock the `VLMProposer`; verify validator rejection, scoring gate, `best_state` revert, iteration snapshot immutability. No real LLM call in CI.
- **Export tests:** HTML renders; CSV columns include both power units; PDF produced without display.

---

## 14. Milestones

- **M1 — Headless engine:** bundle I/O, data model, propagation tensor, metrics, channel catalog, headless test suite green (no display).
- **M2 — Canvas + AP table:** PyQt6 canvas, tools, layers, floor_lock, AP `QAbstractTableModel`, dirty-flag dispatcher, undo/redo.
- **M3 — VLM loop:** off-screen render, validator, NumPy scoring gate, best_state/rollback, iteration snapshots, dual-path VLM adapter.
- **M4 — Exports + packaging:** HTML/PDF report, CSVs, installer-ready handoff, `pyproject.toml`, documentation.

---

## 15. Resolved decisions (previously open)

1. **VLM model:** `qwen4` (multimodal), text-only JSON fallback. `gemma4:26b` excluded from PNG path.
2. **PDF engine:** WeasyPrint (HTML→PDF), headless-safe on WSL2.
3. **Performance envelope:** ≤100 ms per dirty slice for ≤ 300×300 ft floor at 1 ft/cell with ≤ 30 radios; larger floors use tiled/background compute with a "computing…" overlay.

---

## 16. Non-goals (intentional v1.4 cuts)

Same as v1.3: no floor-to-floor bleed, no 3D ray-tracing, no per-client 802.11k/v/r steering, no regulatory engine, no global floor-plan database, no passive-survey hardware integration. **No outdoor / macro path-loss modeling** — v1.4 is indoor-only (walls, obstacles, ceiling zones, short-range cells); outdoor terrain/tower/long-range design is deferred to a future version with its own propagation engine and bundle schema.

---

## 17. Deployment & runtime environment (WSL2/WSLg)

The app runs **inside WSL2** and displays on Windows via **WSLg** (the built-in X11/Wayland bridge). `DISPLAY=:0` is already set in this environment — no separate X server (VcXsrv, Xming) required.

### Inside-WSL2 install (one-time)

```bash
# Python GUI stack
pip install PyQt6 numpy Pillow

# WSLg / X11 platform plugin (needed for windows to appear on Windows desktop)
sudo apt-get update
sudo apt-get install -y libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
  libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-shm0 \
  libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1 libxkbcommon-x11-0

# WeasyPrint system deps (headless-safe HTML→PDF; no X display needed at export time)
sudo apt-get install -y libpango-1.0-0 libpangocairo-1.0-0 \
  libgdk-pixbuf2.0-0 libffi-dev shared-mime-info
```

### `QT_QPA_PLATFORM` guidance

| Context | Value | Notes |
|---------|-------|-------|
| Interactive use (WSLg → Windows desktop) | `xcb` (default, usually unset) | `QApplication` connects to `DISPLAY=:0`; windows render on Windows. |
| Headless CI / export engine tests | `offscreen` | No display required; used for UI tests and PDF generation without WSLg. |

Never force `offscreen` when running interactively — windows won't appear. Never run interactively without WSLg active.

### What runs where

- **RF engine (`rfbengine/`)**: pure NumPy + stdlib; no Qt, no Ollama, no display. Runs anywhere Python does.
- **PyQt6 UI (`rfbui/`)**: requires `xcb` + WSLg to open windows on Windows; `offscreen` for headless tests.
- **VLM (`qwen4` via Ollama)**: local Ollama inside WSL2 (or reachable on the host); text-only fallback if multimodal fails.
- **PDF export (WeasyPrint)**: no Qt; produces PDF from HTML without a display.

### Packaging note

`pyproject.toml` should mark PyQt6 as an optional GUI extra so the headless engine can be installed/tested without Qt on CI machines that lack WSLg.

---

## Acceptance status — goal v1.4 COMPLETE (2026-12-26)

All spec acceptance criteria verified by the orchestrator. Repo `/home/kseddon/Projects/RFBench`, branch `master`, tree clean at final commit `15652e9`. Test ladder: 131 (M1 w1) → 206 (M1) → 294 (M2) → 405 (M3) → 437 (M4) → 447 (M5 shell, user-approved addition beyond spec).

| Milestone | Scope | Tests | Commit |
|---|---|---|---|
| M1 | Engine: geometry/floor/channels/propagation/metrics/scoring/bundle | 206 | 0371840 → 80ef567 |
| M2 | Canvas/tools/layers/AP table/dirty dispatcher/undo-redo | +88 (294) | 7c2df40 |
| M3 | VLM loop: proposers/optimizer/render/panel; live Ollama dual-path smoke | +111 (405) | b69ba47 |
| M4 | Export (HTML/PDF/CSV) + packaging (extras, rfbench script) | +32 (437) | f213094 |
| M5 | Application shell: File menu, tool palette, modeless export, VLM dock | +10 (447) | 15652e9 |

Verified facts: engine Qt-free (0 grep hits); UI tests offscreen and module-Qt-free; golden tensor sha256 `ab6ebf27…`; perf envelope met (dirty-quarter median 41.3 ms ≤ 100 ms; full-floor 300×300 ft median 184.3 ms ≤ 1.0 s, 30 radios, 1 ft/cell); tx_power_w = `10**((dbm-30)/10)`; channel catalog verified against vendor docs (12 provenance URLs); live Ollama dual-path passed (qwen4 multimodal PNG path, gemma4:26b text-only, validator pre-scoring rejection, score-gate convergence + bitwise revert); WeasyPrint 70 headless PDF; WSLg xcb interactive path proven; editable install + `rfbench` console script verified. Two UI defects found in M5 verification and fixed: canvas.py two-arg `QGraphicsItem.setScale` (PyQt6 binding is single-arg) and vlm_panel.py layout set directly on the QDockWidget (Qt refuses; controls unmanaged).

Non-goals per §2/§16 intentionally excluded: floor-to-floor RF bleed, 3D ray-tracing / per-client 802.11k/v/r steering, regulatory compliance engine, global floor-plan database, real AP discovery / passive survey hardware integration, outdoor/macro path-loss modeling.