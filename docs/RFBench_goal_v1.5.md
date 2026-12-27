# RFBench — Canvas Tools, Object Properties & Interference Views

## Goal Specification v1.5 (Hermes handoff edition)

Builds on goal v1.4, which is **COMPLETE** (M1–M5, 447 tests green, committed 2026-12-26, repo `/home/kseddon/Projects/RFBench`, branch `master`, HEAD `261668e`). v1.5 adds the canvas-tool UX and property-editing layer the user asked for: distance-specified calibration, teal walls with per-wall attenuation, measure distance readout, circle APs with editable attributes, right-click property editing for every canvas object, obstacle/ceiling-zone property editors, an explicit Re-calculate, and an independent co-channel-contention (CCI) interference view alongside the signal heatmap. It also relocates the right sidebar to the **left**, groups layers / AP / VLM into one tabbed left sidebar, and adds a signal-strength slider tab that masks coverage to a target dBm range (e.g. only show coverage at or below a chosen dBm).

**Target app name:** `RFBench` — repository sub-title: *wireless design workbench*
**Language:** Python
**GUI:** PyQt6 (v1.4 decision, stands)
**Headless engine:** pure NumPy + stdlib; importable without PyQt6 or Ollama
**Bundle format:** `.wsurvey` ZIP, `schema_version: "1.3"` (string) — v1.5 changes are additive; old bundles load unchanged
**Scope:** indoor predictive wireless design only (outdoor/macro remains deferred)
**Date:** 2026-12-27

---

## 1. Decisions resolved before handoff

| Item | Decision | Rationale |
|---|---|---|
| Schema version | Stays string `"1.3"`; v1.5 adds `CeilingZone.name` (default `""`) | Additive only; existing `.wsurvey` bundles load without migration |
| Default wall color | **Teal** `QColor(15, 118, 110)` (`#0F766E`), 2 px solid pen | Distinct from the previous slate `#334155`; teal already used in-vision for the measure preview |
| Wall attenuation | Per-wall `material_id` referencing `data/materials.json`; property editor shows the per-band `loss_db` (2.4/5/6 dB) and lets the user pick a different material or enter a custom per-band override stored on the wall record | Keeps the single source of truth (materials.json) while making attenuation a selectable, per-wall property in dB |
| Wall commit | Left clicks add vertices; **Enter** finishes the polyline (already implemented — retain); double-click also finishes | Matches user workflow exactly |
| Measure | Click → hold-drag → release draws a dotted preview line; on release a text annotation shows the distance **above the line** (feet, 1 dp) and the status bar + `measurement_changed` signal are updated as today | User asked for the distance "above the line or in some way" |
| AP marker | **Small filled circle** with the AP name/number drawn **above** the circle (label halo retained for readability) | Replaces the rectangle impression of the current 3×3 ellipse+bore group |
| AP move | **SELECT tool + left-click-hold drag** moves an AP (mutates stored `x_ft`/`y_ft` in feet, undoable). AP_PLACE tool keeps click-to-place + click-on-AP-to-drag | User wants move under the select option |
| AP sidebar | AP dock moves to the **left** (from the right). It lives in one tabbed left sidebar together with the **Layers** checkboxes and the **VLM optimization panel** (tabified `QDockWidget`s on `Qt.LeftDockWidgetArea`). Adding/placing/deleting an AP refreshes it; selecting an AP on canvas highlights its row and opens the properties panel | "AP placement should also add an AP to the right sidebar" → left sidebar satisfies the intent; grouping with layers + VLM keeps all controls in one place |
| AP properties | Right-click an AP → property dialog: name, antenna (from `data/antennas.json`), output power `tx_power_dbm` (dBm), azimuth orientation `rotation_deg`, pattern_plane (azimuth/elevation), band, channel, width_mhz, mounting_height_ft, enabled | Covers antenna, output power, azimuth/elevation |
| Default AP config | New `config.yaml` section `defaults.ap` (name template `AP {n}`, antenna_id, tx_power_dbm, band, channel, width_mhz, mounting_height_ft); applied to every newly placed AP | "A way to specify a default AP configuration" |
| Obstacle properties | Right-click/select an obstacle → edit type (`stairs`/`elevator`/`rack`/`other`), `material_id` (+ per-band loss), `blocks_ap_placement` | User: "doesn't give me a way to specify what kind of obstacle it is" |
| Ceiling-zone properties | `CeilingZone` gains `name: str` ("zone area name"); right-click → edit name, `ceiling_height_ft`, `z_order` | Zone height continues to drive zone-locked AP mounting height (computed, not stored); v1.5 keeps the frozen 2-D ray-crossing propagation model — ceiling height is an attribute + mount-height lock, not a new RF math term |
| Right-click on objects | Canvas context menu on any entity (wall/obstacle/zone/AP): **Properties…** opens that entity's editor; right-click on empty canvas does nothing | "Right clicks of objects giving you access to modify their properties" |
| Re-calculate | Toolbar **Re-calculate** button forces a full-floor tensor recompute + heatmap/CCI re-render (auto-recompute on dirty edits stays) | "There isn't a re-calculate button anywhere" |
| Signal heatmap colormap | **Green → yellow → red** for strong → weak signal (cells below `min_rssi_dbm` stay slate grey-out) | "Green, yellow, red for bigger to smaller signal strength" |
| CCI interference view | New independent heatmap layer: per-cell co-channel contention from nearby enabled APs (same/adjacent channel overlap above `min_rssi_dbm`); colormap **blues → violets**, stronger contention = deeper violet | "Independently view the co-channel contention interference from nearby APs" + "Blues and violets to indicate stronger contention and interference" |
| Layer toggles | Layers checkboxes split "Heatmap Layers" into **Signal** and **CCI** checkboxes; visibility toggles never dirty anything | Spec §7 rule preserved |
| Signal-strength slider tab | New tab in the left sidebar group with two sliders: **min dBm** and **max dBm**. Applied as a display mask on the active heatmap layer(s): only cells whose RSSI falls within [min, max] render; cells outside are hidden/slate. Defaults: min = `-100` (show all weak), max = current `min_rssi_dbm` (−67) so "at or below target" coverage is shown | "Ability to only show coverage for a certain dBm value or less" → set max dBm to the target; only cells at or below it render |
| Environment | WSL2 + WSLg, `DISPLAY=:0`, `xcb` interactive; `QT_QPA_PLATFORM=offscreen` for all UI tests; venv `/home/kseddon/Projects/.venv` (Python 3.14.7, PyQt6 6.12.2); agent shells have no `DISPLAY` — export it for GUI runs | From PROJECT_PLAN.md, verified 2026-12-26 |

---

## 2. Product vision & scope

Keep RFBench a lightweight indoor predictive design tool; v1.5 is **canvas UX + property editing**, not new physics.

### In scope
1. Calibrate tool: two-click + modal "known distance (ft)" dialog → `feet_per_pixel` + floor lock.
2. Walls: teal default color; Enter/double-click finish; per-wall material + attenuation editor (per-band dB from `materials.json`, optional custom override); wall list with material properties.
3. Measure: dotted drag line + on-canvas distance annotation above the line on release.
4. APs: circle marker with name/number above; right-click property dialog (antenna, tx power dBm, azimuth `rotation_deg`, pattern_plane, band, channel, width, height, enabled); SELECT-tool drag-to-move; auto-add to the **left-sidebar** AP table with attributes; default AP config in `config.yaml`.
5. Obstacles: type + material + `blocks_ap_placement` editable via right-click properties.
6. Ceiling zones: `name`, `ceiling_height_ft`, `z_order` editable via right-click properties; zone height locks AP mounting height (existing rule).
7. **Left sidebar:** move layers, AP table, and VLM panel into one tabbed sidebar on `Qt.LeftDockWidgetArea` (was right side). Tabs: Layers, APs, VLM Optimization, Signal Strength.
8. **Signal-strength slider tab:** two sliders (min dBm, max dBm) masking the active heatmap layer(s) so only cells within [min, max] render — e.g. set max to a target dBm to show only coverage at or below that strength. Slider changes are display-only (never dirty the dispatcher).
9. Toolbar Re-calculate button; signal heatmap green→yellow→red; independent CCI interference heatmap blue→violet; layer checkboxes for Signal and CCI.
10. Undo/redo coverage for all property edits and tool actions (existing `QUndoStack`).
11. Headless + offscreen test suite stays green; no regressions of v1.4 behavior.

### Non-goals (v1.5 cuts, consistent with v1.4)
- Floor-to-floor RF bleed, 3D ray-tracing, per-client 802.11k/v/r, regulatory engine, global floor-plan database, passive-survey hardware, outdoor/macro modeling.
- Ceiling-height-driven RF math (the ray-crossing model stays frozen; height is an attribute and mount-height lock only).
- VLM auto-tune changes (optimizer untouched).

---

## 3. Data model changes

### `rfbengine/floor.py`

**`CeilingZone`** — add field:
```python
@dataclass
class CeilingZone:
    id: str
    name: str = ""                 # NEW: zone area name, default ""
    polygon_ft: list[list[float]]
    ceiling_height_ft: float
    z_order: int = 0
```
`Wall`, `Obstacle`, `APRecord` keep their v1.4 fields; property editors write into the existing fields (`material_id`, `type`, `rotation_deg`, `pattern_plane`, `tx_power_dbm`, …). No new stored fields on walls; attenuation is `material_id` → `materials.json` loss_db plus an optional per-wall custom override dict if Hermes prefers a `loss_db_override` field (document the choice).

**Validation** (`validate_floor`): extend to check `CeilingZone.name` is a string; wall `material_id` exists in `materials.json` (or override values are positive numbers); obstacle `type` in `VALID_OBSTACLE_TYPES`.

**Bundle compatibility:** fields with defaults load fine from old bundles; `image_sha256` calibration gating unchanged.

---

## 4. Canvas tool spec (`rfbui/canvas.py`)

All geometry stays in feet, origin top-left, `+x` right, `+y` down (spec §5 of v1.4). Hit tolerance 8 px.

### 4.1 Calibrate (two-click + specify distance)
- Select Calibrate → left click point 1 → left click point 2.
- On second click, show a **modal input dialog**: "Enter the known distance between these two points (ft)". User types e.g. `30`.
- `feet_per_pixel = known_ft / viewport_pixel_span`; apply + set `floor_lock = True` (existing `apply_calibration` path).
- If cancelled or invalid → status message, no change. `floor_locked` blocks recalibration until `unlock_floor()` (existing behavior).
- The existing `known_distance_provider` injection point is replaced by the dialog; keep the callable as a test seam.

### 4.2 Walls
- Default pen: teal `#0F766E`, 2 px, solid.
- Left clicks add angle-snapped vertices (0/45/90, existing snapping); **Enter** commits the polyline (existing `keyPressEvent` Return/Enter path — keep working); double-click also commits.
- Selected wall renders with the existing highlight pen.
- Context menu (right-click on a wall segment) → Properties → material picker listing every material in `data/materials.json` with its per-band loss_db (2.4 / 5 / 6 dB); optional custom per-band dBm override; apply marks the floor tensor-dirty.

### 4.3 Measure
- Left click, hold, drag → dotted preview line (existing teal dash-dot preview).
- On left release: clear preview, draw a **permanent dotted line**, and place a text item **above the line** showing `NN.N ft`. Keep `measurement_changed.emit(dist)` and the status-bar message.
- Distance text anchored above the line midpoint, screen-oriented (halo background for readability).

### 4.4 AP placement / move
- AP_PLACE click: place AP as now (defaults from `config.yaml defaults.ap` — see §6).
- Marker: small filled circle (~6 px diameter) with AP name/number label **above** the circle, halo pill behind the label; bore line retains azimuth `rotation_deg`.
- **SELECT tool + left-click-hold drag** on an AP moves it (undoable `APPositionCommand`, stored in feet, tensor-dirty). AP_PLACE click-on-AP drag is retained.
- Right-click AP → Properties dialog: name, antenna_id (catalog from `data/antennas.json`), tx_power_dbm (output power), rotation_deg (azimuth), pattern_plane (azimuth/elevation), band, channel, width_mhz, mounting_height_ft, enabled.
- Every placed AP appears in the **left-sidebar** AP table (tabbed with Layers and VLM) with all attributes; canvas selection highlights the row.

### 4.5 Obstacles
- Drag-rectangle creation unchanged (type `other`, `material_id=None` by default).
- Right-click/select obstacle → Properties: type picker, material picker (+ per-band loss), `blocks_ap_placement` toggle. Changes are undoable and tensor-dirty.

### 4.6 Ceiling zones
- Click-polygon creation unchanged (height = `default_ceiling_height_ft`, `z_order` = next index, `name=""`).
- Right-click/select zone → Properties: zone area `name`, `ceiling_height_ft`, `z_order`.
- Zone height continues to lock effective AP mounting height (existing `effective_mounting_height`, computed, not stored).

### 4.7 Select / right-click property menu
- Right-click on any canvas entity → context menu: **Properties…** (opens that entity's editor), plus **Delete** (Del key already deletes).
- Selection highlight: existing `_HIGHLIGHT_PEN` on the selected entity's stroke.
- AP list: left-sidebar AP table shows all APs with attributes (existing `APTableModel` — ensure add/remove/property-edit refresh via `entities_changed`).

---

## 5. Heatmap, CCI interference & Re-calculate

### 5.1 Signal heatmap (existing `render_heatmap`, new colormap)
- Cells ≥ `min_rssi_dbm`: **green (strong) → yellow → red (weak)**, ~15% alpha translucent.
- Cells below cutoff: slate grey-out (unchanged).
- Driven by auto-recompute on dirty edits and by the Re-calculate button.

### 5.2 CCI interference heatmap (new)
New engine function, e.g. `rfbengine/propagation.compute_cci(floor) -> np.ndarray` (float32, shape `(grid_y, grid_x)`):
- Per cell, consider enabled APs whose predicted RSSI at that cell ≥ `min_rssi_dbm`.
- Contention from AP pairs on the same channel = full overlap fraction; adjacent channel = partial fraction from `ChannelCatalog` overlap table (already exists in `data/channels.json`).
- Cell score aggregates pairwise contention among covering APs (e.g. sum of overlap fractions), range 0..1+.
- Rendered as an independent heatmap layer beneath/above signal per layer toggles: **blues → violets**, stronger contention = deeper violet.
- Layer checkboxes: "Signal" and "CCI" (replacing the single "Heatmap Layers").

### 5.3 Re-calculate button
- Toolbar button **Re-calculate**: forces full-floor `compute_signal` + `compute_cci`, re-renders active heatmap layers, status message "recalculated". Auto-recompute on edits continues unchanged.

### 5.4 Signal-strength slider mask (new left-sidebar tab)
- New **Signal Strength** tab in the left sidebar group with two sliders: **min dBm** and **max dBm**.
- Applied as a display mask on the active heatmap layer(s) (Signal and/or CCI): only cells whose RSSI falls within [min, max] are rendered; cells outside the range are hidden (slate / transparent). Slider moves are display-only — they never dirty the dispatcher or trigger recompute.
- Defaults: min = `-100` dBm (show everything weak), max = current `min_rssi_dbm` (−67 dBm). Setting **max dBm to a target value** (e.g. −75) shows only coverage at or below that strength, letting the user see exactly where the signal hits a target level.
- The slider tab reads `canvas.min_rssi_dbm` / `canvas.max_rssi_dbm` (new display-only fields on `CanvasView`, separate from the propagation cutoff) and calls `canvas.render_heatmap(...)` again on change.

---

## 6. Default AP configuration (`config.yaml`)

Add section:
```yaml
defaults:
  ap:
    name_template: "AP {n}"
    antenna_id: "omni_dipole_2dbi"
    tx_power_dbm: 20.0
    band: "5"
    channel: 36
    width_mhz: 20
    mounting_height_ft: 10.0
```
Applied by `_place_ap` for name/antenna/power/band/channel/width/height. Existing hardcoded defaults replaced by this section (keep v1.4 values as the defaults above so behavior is unchanged until edited).

---

## 7. Module & interface contract (for Hermes)

| File | Change |
|---|---|
| `rfbengine/floor.py` | `CeilingZone.name`; validation extensions |
| `rfbengine/propagation.py` | `compute_cci(floor)` — per-cell contention tensor; document model, freeze with a golden test |
| `rfbui/canvas.py` | Teal walls; measure distance label; calibrate distance dialog; select-tool AP drag; AP circle marker + label; right-click context menu → Properties; entity property editors (wall material, obstacle type/material, zone name/height, AP fields) |
| `rfbui/main.py` | **Left sidebar tab group**: move Layers, AP table, VLM panel onto `Qt.LeftDockWidgetArea` as tabified docks; add **Signal Strength** tab with min/max dBm sliders; Re-calculate toolbar button; Signal/CCI layer checkboxes; AP table refresh + selection sync; `defaults.ap` from `config.yaml`; properties dialog wiring; slider changes trigger mask re-render only (no recompute) |
| `rfbui/canvas.py` | Teal walls; measure distance label; calibrate distance dialog; select-tool AP drag; AP circle marker + label; right-click context menu → Properties; entity property editors; **new display-only `min_rssi_dbm`/`max_rssi_dbm` mask fields** + `set_signal_mask(min_dbm, max_dbm)` applied on heatmap re-render |
| `config.yaml` | Add `defaults.ap` section |
| `tests/` | Headless engine tests (CCI golden tensor); offscreen UI tests (calibrate dialog, measure label, AP move/drag, right-click properties, layer toggles, Re-calculate, **left sidebar tab group exists, slider mask hides out-of-range cells**) |

Key Python interfaces to add:

```python
# rfbengine/propagation.py
def compute_cci(floor: FloorDesign, grid_ft_per_cell: float = 1.0) -> np.ndarray:
    """float32 (grid_y, grid_x) per-cell co-channel contention score."""
    ...

# rfbui/canvas.py
class CanvasView:
    def show_entity_properties(self, kind: str, ent_id: str) -> None: ...  # right-click editor
    def set_signal_mask(self, min_dbm: float, max_dbm: float) -> None: ...  # display-only mask, no recompute
    # calibration: known-distance dialog replaces known_distance_provider usage
```

---

## 8. Test strategy

- **Engine tests headless:** no Qt/display/Ollama. CCI golden tensor (fixed floor/AP/channel layout → bitwise-identical `float32`); `compute_signal` golden unchanged (regression).
- **Bundle tests:** old v1.3 bundles load; new `CeilingZone.name` round-trips.
- **UI tests (`QT_QPA_PLATFORM=offscreen`):** calibrate dialog sets fpp + locks floor; measure label shows distance above line; teal wall pen; AP circle marker + label position; SELECT-tool drag moves AP + undo; right-click context menu opens properties; property edits persist to floor model + mark dirty; AP dock table add/remove/refresh; Signal vs CCI layer toggles; Re-calculate button forces recompute; **left sidebar tab group contains Layers / APs / VLM / Signal Strength tabs on the left dock area; signal-strength sliders hide cells outside [min, max] dBm without triggering recompute**.
- **No real LLM calls** in CI (VLM untouched).
- Full suite must stay green (v1.4: 447 tests) plus new v1.5 tests; engine stays Qt-free; no module-level Qt in engine test modules.

---

## 9. Milestones

- **M1 — Data model + defaults:** `CeilingZone.name`, validation, `config.yaml defaults.ap`, `_place_ap` reads defaults; headless tests green.
- **M2 — Canvas tool UX:** calibrate distance dialog, teal walls, measure distance label, select-tool AP drag, AP circle marker+label, right-click context menu.
- **M3 — Property editors:** wall material/attenuation, obstacle type+material, ceiling zone name/height/z_order, AP property dialog (antenna, power, azimuth, pattern plane); undoable.
- **M4 — Heatmap views + Re-calculate:** CCI tensor + view, green/yellow/red signal colormap, blue/violet CCI colormap, Signal/CCI layer checkboxes, Re-calculate button, **signal-strength min/max dBm slider mask tab**.
- **M5 — Sidebar + polish:** Move layers/AP/VLM to **left** dock area as one tabbed group (Layers, APs, VLM, Signal Strength tabs); AP dock attributes + selection sync; properties panel integration; full suite green; interactive WSLg smoke test.

---

## 10. Acceptance criteria

1. Calibrate: two clicks then a distance entry (ft) sets `feet_per_pixel` and locks the floor.
2. Walls draw in teal; Enter finishes; right-click → change material/attenuation (per-band dB visible).
3. Measure drag shows a dotted line and, after release, the distance in feet above the line.
4. AP appears as a circle with name/number above it; right-click edits antenna/tx power/azimuth/pattern plane; SELECT+drag moves it; it shows in the **left-sidebar** AP table with attributes; defaults come from `config.yaml defaults.ap`.
5. Obstacles and ceiling zones expose type/material and name/height/z_order via right-click properties; zone height locks AP mounting height.
6. Re-calculate button forces full recompute + re-render.
7. Signal heatmap renders green→yellow→red; CCI interference renders as a separate blue→violet layer; both toggle via layer checkboxes.
8. **Left sidebar:** Layers, AP table, VLM panel, and Signal Strength tabs are grouped in one tabbed sidebar on the **left** of the window (was right side).
9. **Signal-strength slider:** the Signal Strength tab shows min/max dBm sliders; setting max to a target dBm shows only coverage at or below that strength (cells outside [min, max] hidden); slider moves do not trigger a recompute.
10. Headless engine tests + offscreen UI tests pass; full suite green with no v1.4 regressions; app runs interactively on WSLg (`DISPLAY=:0`).

---

## 11. Refactor & update execution plan (step by step)

v1.5 is a **refactor on top of a complete, tested v1.4 baseline** — additive changes only, nothing deleted. Work is executed as a **mostly sequential chain** with strict single-file ownership, because `rfbui/canvas.py` and `rfbui/main.py` are shared surfaces that parallel agents would conflict on. The engine (`rfbengine/`) lands first because everything downstream depends on it.

### Pre-step — Lock the baseline

1. Confirm you are on `master` at HEAD `261668e` (v1.4 complete, 447 tests green).
2. Create a working branch, e.g. `rfbench-v15-canvas-tools`.
3. Run the full v1.4 suite headless as the regression reference:
   ```bash
   QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q
   ```
   **Expect:** 447 tests pass, engine Qt-free. Do not start v1.5 if the baseline is red.

---

### Step 2 — Engine first (headless, no Qt)

**Owner:** one agent. **Files:** `rfbengine/floor.py`, `rfbengine/propagation.py`, `config.yaml`, `tests/` (engine). **Blocks:** all downstream steps.

**`rfbengine/floor.py`**
- Add `name: str = ""` to `CeilingZone` (after `id`, before `polygon_ft`).
- Extend `validate_floor`: check `CeilingZone.name` is a string; wall `material_id` exists in `data/materials.json`; obstacle `type` in `VALID_OBSTACLE_TYPES`.

**`rfbengine/propagation.py`**
- Add `compute_cci(floor, grid_ft_per_cell=1.0) -> np.ndarray` returning float32 `(grid_y, grid_x)`.
- Model: per cell, consider enabled APs whose predicted RSSI ≥ `min_rssi_dbm`; aggregate pairwise channel-overlap fractions (same channel = 1.0, adjacent = partial from `ChannelCatalog` / `data/channels.json`). Document the chosen model in the module docstring and freeze it with a golden tensor test (same input → bitwise-identical output, like the existing `compute_signal` golden test).

**`config.yaml`**
- Add `defaults.ap` section (name template `AP {n}`, antenna_id, tx_power_dbm, band, channel, width_mhz, mounting_height_ft). Keep v1.4 values as defaults so behavior is unchanged until edited.

**Tests (headless, no Qt/display/Ollama)**
- `compute_cci` golden tensor on a fixed floor/AP/channel layout.
- `compute_signal` golden unchanged (regression).
- Bundle round-trip: old v1.3 `.wsurvey` bundles load; new `CeilingZone.name` survives save/load.

**Exit criterion:** engine tests pass, engine still Qt-free (no `PyQt6` in `rfbengine/`), no module-level Qt in engine test modules.

---

### Step 3 — Canvas + property editors (single owner)

**Owner:** one agent. **Files:** `rfbui/canvas.py`, `tests/` (offscreen UI). **Depends on:** Step 2 (engine fields). **Blocks:** Step 4 (needs canvas `selection` and `set_signal_mask` hooks).

This is the largest refactor surface. One agent owns the entire `rfbui/canvas.py` module — all canvas tool changes and all property editors — to avoid concurrent-edit conflicts on a shared file.

**Canvas tool changes**

**Calibrate** — two-click, then a modal "known distance (ft)" dialog → `feet_per_pixel = known / pixel span`, `floor_lock = True`. Keep `known_distance_provider` as a test seam; route the real path through the dialog.

**Walls** — default pen teal `#0F766E` (2 px solid). Left clicks add angle-snapped vertices (0/45/90); **Enter** or double-click commits the polyline. Right-click on a wall segment → Properties (material picker from `data/materials.json` showing per-band loss_db; optional custom per-band dB override).

**Measure** — click-hold-drag dotted preview line; on release, draw permanent dotted line + text annotation **above the line** showing `NN.N ft`. Keep `measurement_changed.emit(dist)` and status-bar message.

**AP placement / move** — small filled circle marker (~6 px) with name/number label above; bore line retains `rotation_deg`. **SELECT tool + left-drag** moves an AP (undoable `APPositionCommand`, stored in feet, tensor-dirty). AP_PLACE click-to-place retained. `_place_ap` reads defaults from `config.yaml defaults.ap`.

**Right-click context menu** — on any entity (wall/obstacle/zone/AP): **Properties…** opens that entity's editor; **Delete**; right-click on empty canvas = nothing.

**Property editors** (all undoable via `QUndoStack`, all mark tensor-dirty when geometry/RF-relevant fields change)
- **Wall:** material picker (from `materials.json`), per-band loss display, optional custom dB override.
- **Obstacle:** type picker (`stairs`/`elevator`/`rack`/`other`), material picker, `blocks_ap_placement` toggle.
- **Ceiling zone:** zone area `name`, `ceiling_height_ft`, `z_order`.
- **AP:** name, antenna_id (from `antennas.json`), tx_power_dbm, rotation_deg (azimuth), pattern_plane, band, channel, width_mhz, mounting_height_ft, enabled.

**Tests (offscreen, `QT_QPA_PLATFORM=offscreen`)**
- Calibrate dialog sets fpp + locks floor.
- Teal wall pen renders; Enter commits polyline.
- Measure label shows distance above line.
- AP circle marker + label position; SELECT+drag moves AP + undo round-trip.
- Right-click context menu opens properties; edits persist to floor model + mark dirty.

**Exit criterion:** offscreen canvas tests pass; no regressions in existing canvas tests; `rfbengine` untouched by this step.

---

### Step 4 — UI shell + left sidebar

**Owner:** one agent. **Files:** `rfbui/main.py`, `tests/` (offscreen UI). **Depends on:** Step 3 (canvas `selection` and `set_signal_mask`) and Step 2 (`compute_cci`).

**Left sidebar tab group** — move three existing right-side docks onto `Qt.LeftDockWidgetArea` as tabified docks:
- Layers (existing checkboxes)
- APs (existing `QTableView` + `APTableModel`)
- VLM Optimization (existing `OptimizationPanel`)

**New Signal Strength tab** — min/max dBm sliders wired to `CanvasView.set_signal_mask(min_dbm, max_dbm)`. Display-only mask: re-renders active heatmap layer(s); never marks the dispatcher dirty or triggers recompute. Defaults: min = −100 dBm, max = current cutoff (−67 dBm). Setting max to a target dBm shows only coverage at or below that strength.

**Re-calculate toolbar button** — forces full `compute_signal` + `compute_cci`, re-renders active layers, status message "recalculated".

**Signal/CCI layer checkboxes** — replace single "Heatmap Layers" with two toggles (Signal, CCI). Visibility-only, never dirty.

**AP table refresh + canvas selection sync** — placing/deleting/editing an AP updates the left-sidebar AP table; selecting an AP on canvas highlights its row.

**Tests (offscreen, `QT_QPA_PLATFORM=offscreen`)**
- Left sidebar contains Layers / APs / VLM Optimization / Signal Strength tabs on the left dock area.
- Signal-strength sliders hide cells outside [min, max] without triggering recompute.
- Re-calculate button forces recompute.
- AP table add/remove/refresh; canvas selection highlights the row.

**Exit criterion:** offscreen UI tests pass; `rfbengine` and `rfbui/canvas.py` untouched by this step.

---

### Step 5 — Integration & full-suite validation

Once Steps 2–4 are committed:

1. Run the complete suite headless:
   ```bash
   QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q
   ```
   **Expect:** 447 (v1.4) + new v1.5 tests, all green. No v1.4 regressions.
2. Verify engine stays Qt-free (grep: no `PyQt6` imports in `rfbengine/`; engine tests assert `"PyQt6" not in sys.modules`).
3. Interactive WSLg smoke test:
   ```bash
   DISPLAY=:0 /home/kseddon/Projects/.venv/bin/python -m rfbui.main
   ```
   Confirm: window opens; left sidebar tabs appear; calibrate two-click + distance entry works; teal walls draw; measure shows distance above line; right-click properties open; Re-calculate runs; signal-strength slider masks coverage to a target dBm.

---

### Pinning rules (prevents steps from stepping on each other)

- **`rfbengine/`** = pure NumPy + stdlib; **no Qt, no Ollama, no display.** Enforced by grep in CI.
- **`rfbui/canvas.py`** owns the scene, QGraphicsItems, hit tolerance, and all canvas-tool state. **`rfbui/main.py`** owns docks, toolbars, the single `QUndoStack`, and the left sidebar tab group. Do not duplicate ownership across steps.
- **Signal-strength slider is display-only:** it calls `CanvasView.set_signal_mask()` and re-renders; it never marks the dispatcher dirty or triggers recompute.
- **Test ownership:** Step 2 writes headless engine tests; Steps 3–4 write offscreen UI tests. No real LLM calls anywhere in CI.
- **Bundle compatibility:** `schema_version` stays string `"1.3"`; `CeilingZone.name` defaults to `""` so old `.wsurvey` bundles load without migration.

### What stays untouched

- Propagation math (`compute_signal`, FSPL, wall ray-crossing) — frozen by golden tensor test; v1.5 does not change RF physics.
- VLM optimizer (`rfbengine/optimizer.py`, `rfbui/vlm_panel.py`) — out of scope for v1.5.
- `APTableModel` — reused, not rewritten; just moved to the left sidebar and kept in sync via `entities_changed`.

---

## Acceptance status — v1.5: COMPLETE (2026-12-27)

**Branch** `rfbench-v15-canvas-tools` (off `master` @ `261668e`), commit `89c5964`.
**Suite:** 480 passed (447 v1.4 baseline + 33 new v1.5 tests: 16 engine in
`tests/test_v15_engine.py`, 17 UI in `tests/test_v15_canvas_tools.py`).
Golden `compute_signal` snapshot unchanged; schema stays string `"1.3"`;
old bundles load unchanged (zone `name` defaults `""` via `d.get`).

**Delivered:** teal 2 px wall pen + per-wall material picker (per-band loss
display); distance-specified calibration dialog (`_ask_known_distance_ft`
seam); measure drag-release with distance label above the line; AP circle
markers with name label above; SELECT-drag APs with undo restoring the true
pre-drag stored position; right-click Properties/Delete context menu for
walls, obstacles, zones, APs; zone edits never mark the RF dispatcher dirty;
independent CCI layer (`compute_cci`, additive view over frozen RSSI +
`overlap_fraction`, disabled APs excluded, deterministic pair order); signal
heatmap red→yellow→green ramp; display-only signal-strength slider mask
(hides cells, no recompute); explicit Re-calculate button; all docks moved to
the LEFT as one tabified sidebar (Layers / APs / VLM / Signal Strength);
placed-AP defaults from `config.yaml defaults.ap`; canvas AP selection
highlights the AP-table row.

**Documented choice (goal §3 line 81):** no `loss_db_override` field is added
to `Wall`. Per-wall attenuation is expressed solely through `material_id` →
`data/materials.json` loss_db. Rationale: the goal's default is "No new stored
fields on walls"; v1.5 is additive with schema `"1.3"` unchanged; a custom
override dict would need bundle-serializer + validation support and is better
added later as an explicit schema decision if users need it.

**Bugs found and fixed by the new v1.5 tests:**
`QTableView.scrollTo` requires a `QModelIndex` (was passed an int in
`main._on_canvas_selection`); `QContextMenuEvent.pos()` is already a `QPoint`
(canvas `contextMenuEvent` called `.toPoint()` on it).

**Known pre-existing issue (out of scope):** full-suite `pytest -q` offscreen
runs intermittently abort (exit 134, Qt 6.12.2 teardown race) at ~2/3 frequency;
reproduces on clean `master` (git-stash bisect), individual files all pass.

**Interactive WSLg smoke:** `DISPLAY=:0 QT_QPA_PLATFORM=xcb python -m rfbui.main`
ran clean for 12 s (timeout-killed, no errors) — same signature as the v1.4
verification. Visual confirmation of window contents is the user's step.
