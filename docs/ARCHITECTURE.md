# RFBench — ARCHITECTURE.md (module contracts)

Derived from `docs/RFBench_goal_v1.4.md` §4, §5, §8, §9, §12, §13. This file
pins the interfaces implementation must honor. Where this file and the goal
spec disagree, the goal spec wins — fix this file and log it in
PROJECT_PLAN.md's decision log.

## Hard rules (all modules)

- `rfbengine/` imports **nothing** from Qt, Ollama, or any display stack. Pure
  NumPy + stdlib + PyYAML only.
- Canonical units: **feet** for all planar geometry and heights, **dBm** for
  power, **MHz** for channel width. Conversion to meters happens only at the
  RF boundary (FSPL), using 1 ft = 0.3048 m. No `_m` field names anywhere.
- Origin: floor plan top-left, +x right, +y down; tensor order is
  `(grid_y, grid_x, num_radios)` matching canvas row/column order.
- `schema_version` is the **string** `"1.3"` in every bundle JSON.

## Repository layout (spec §12)

```
RFBench/
├── rfbengine/            # headless engine (no Qt/Ollama)
│   ├── __init__.py
│   ├── bundle.py          # M1 wave 2
│   ├── floor.py           # M1 wave 1
│   ├── geometry.py        # M1 wave 1
│   ├── propagation.py     # M1 wave 2
│   ├── metrics.py         # M1 wave 2
│   ├── channels.py        # M1 wave 1
│   ├── scoring.py         # M1 wave 2
│   ├── vlm.py             # M3
│   ├── optimizer.py       # M3
│   └── export.py          # M4
├── rfbui/                # PyQt6 GUI (M2, optional import)
├── data/                 # materials.json, antennas.json, channels.json
├── config.yaml            # M3
├── tests/                # pytest, headless
└── docs/
```

## geometry.py (M1)

```python
FT_PER_M: float = 0.3048

def ft_to_m(ft: float) -> float: ...
def m_to_ft(m: float) -> float: ...
def dbm_to_w(dbm: float) -> float:
    """Export-only conversion: 10 ** ((dbm - 30) / 10)."""
def fspl_db(distance_ft: float, freq_mhz: float) -> float:
    """Free-space path loss. Converts ft->m internally.
    FSPL_dB = 20*log10(d_m) + 20*log10(f_MHz) - 27.55.
    distance_ft <= 0 clamped to a small epsilon (document the clamp)."""
def snap_angle_deg(angle_deg: float, mode: str = "0/45/90") -> float:
    """Wall angle snapping per spec §6 (0/45/90 policy)."""
def point_in_polygon(x, y, polygon) -> bool: ...
def segments_intersect(p1, p2, p3, p4) -> bool: ...
def hit_test_distance(ax, ay, bx, by, cx, cy) -> float: ...  # point-to-segment
```

All geometry in feet unless a name says otherwise. No Qt types anywhere.

## floor.py (M1) — data model + validation

Dataclasses (frozen where sensible; validation explicit):

```python
@dataclass Calibration: width_px: int; height_px: int; feet_per_pixel: float;
    image_sha256: str; origin_anchor_ft: dict|None
@dataclass Wall: id: str; points_ft: list[list[float]]; material_id: str; snap: str
@dataclass Obstacle: id: str; type: str; x_ft: float; y_ft: float;
    width_ft: float; height_ft: float; rotation_deg: float;
    material_id: str|None; blocks_ap_placement: bool = True
@dataclass CeilingZone: id: str; polygon_ft: list[list[float]];
    ceiling_height_ft: float; z_order: int
@dataclass APRecord:  # spec §4 fields exactly:
    id, name, enabled, x_ft, y_ft, mounting_height_ft, rotation_deg,
    pattern_plane, antenna_id, band ("2.4"|"5"|"6"), channel, width_mhz,
    tx_power_dbm, spatial_streams, guard_interval_us, est_phy_mbps,
    channel_source ("manual"|"optimizer"|"locked")
@dataclass ViewState: zoom, pan_ft, layer_visibility, floor_lock
@dataclass FloorDesign: floor_id, name, calibration, walls, obstacles,
    ceiling_zones, aps, view_state, default_ceiling_height_ft
@dataclass ProjectDesign: schema_version ("1.3"), site_name, created_at, floors
```

Required functions:

```python
def effective_mounting_height(ap: APRecord, zones: list[CeilingZone],
                              default_ft: float) -> tuple[float, str|None]:
    """Zone-lock rule (spec §6): AP inside a ceiling zone locks its effective
    mounting height to the zone height. Smallest area wins; ties broken by
    highest z_order. Outside all zones: default. Computed, never stored."""
def validate_floor(floor: FloorDesign) -> list[str]:
    """Returns list of validation problems (empty = valid). Checks: required
    fields, feet_per_pixel > 0, rotation ranges, band enum, width enum,
    tx_power sane bounds, AP placement vs blocks_ap_placement obstacles."""
def validate_project(project: ProjectDesign) -> list[str]: ...
```

`est_phy_mbps` is computed elsewhere (metrics.py) and written back by callers;
floor.py only carries the field.

## channels.py (M1) — catalog + overlap

```python
@dataclass ChannelInfo: channel; band; width_mhz; dfs: bool; notes: str
class ChannelCatalog:
    @staticmethod def load(path: str) -> "ChannelCatalog": ...
    def channels_for_band(self, band: str) -> list[ChannelInfo]: ...
    def is_valid(self, band: str, channel, width_mhz: int) -> bool: ...
    def overlap_fraction(self, ch_a, width_a, ch_b, width_b) -> float:
        """CCI contention fraction (spec §8): same channel = 1.0; adjacent
        channels = partial fraction derived from the width-aware overlap table
        in data/channels.json. 0.0 when spectra do not overlap."""
```

## data/*.json (M1)

- `materials.json`: `{"materials": [{"id", "name", "loss_db": {"2.4", "5", "6"}, "notes"}]}`
  — dB per wall crossing, per band. Include at minimum: drywall, concrete,
  brick, glass, metal_stud, wood. Values are engineering estimates; cite
  typical ranges in `notes` and mark them as estimates (they are not measured).
- `antennas.json`: `{"antennas": [{"id", "name", "gain_dbi", "beamwidth_deg"|null, "sidelobe_db"|null, "notes"}]}`
- `channels.json`: static embedded catalog per spec §8 — 2.4 GHz ch 1–14,
  5 GHz UNII + DFS, 6 GHz UNII-5..8 (ch 1–233 numbering per spec), widths
  20/40/80/160, plus the overlap table for CCI math.

## propagation.py (M1 wave 2)

```python
def compute_signal(floor: FloorDesign, grid_ft_per_cell: float = 1.0) -> np.ndarray:
    """float32 tensor (grid_y, grid_x, num_radios), dBm per cell per radio.
    Model: Rssi = tx_power_dbm + antenna_gain(pattern, angle) - FSPL(d) -
    sum(wall/obstacle crossing losses, band-keyed). Document the chosen
    wall-loss algorithm in the module docstring (see PROJECT_PLAN decision
    log). Deterministic: same input -> bitwise-same output."""
def compute_signal_dirty(tensor, floor, dirty_region, ...) -> np.ndarray:
    """Partial recompute for a dirty region (spec §9 dirty-flag dispatcher)."""
```

Grid: `grid_y = ceil(height_ft / grid_ft_per_cell)`, same for x; cell (i, j)
center at `((j+0.5)*cell, (i+0.5)*cell)` feet. Disabled APs still occupy a
radio slice? — NO: only enabled APs produce slices; `num_radios` = count of
enabled APs, in floor.aps order. AP count change = full floor recompute.

## metrics.py (M1 wave 2)

```python
@dataclass PerApSummary: ap_id; position_ft; channel; tx_power_dbm; cell_edge_radius_ft
@dataclass MetricsPacket: coverage_pct; cci_score; roaming_overlap_pct;
    ap_count; per_ap: list[PerApSummary]
def metrics_packet(tensor: np.ndarray, floor: FloorDesign,
                   cutoff_dbm: float = -67.0) -> MetricsPacket: ...
def estimate_phy_mbps(band, width_mhz, spatial_streams, guard_interval_us,
                      snr_db) -> float:
    """Derived PHY estimate; never triggers RF recompute (spec §4/§9)."""
```

Semantics pinned in PROJECT_PLAN decision log: coverage = % of grid cells whose
max-over-enabled-radios signal ≥ cutoff; CCI = mean pairwise overlap fraction;
roaming overlap = % cells covered by ≥2 radios.

## scoring.py (M1 wave 2)

```python
def score(packet: MetricsPacket, weights: ScoringWeights) -> float:
    """weighted coverage - CCI penalty + roaming-target-band bonus (20-30%)
    - AP-count penalty. Deterministic; weights from config.yaml (M3) with
    sane defaults here."""
```

## bundle.py (M1 wave 2)

```python
def load_bundle(path: str) -> ProjectDesign: ...   # validates schema_version,
    # recomputes image_sha256 per floor; mismatch raises CalibrationMismatch
def save_bundle(design: ProjectDesign, path: str) -> None:
    """Atomic: write temp in same dir, verify ZIP integrity + JSON parse of
    every member, os.replace. Copy-on-import: external floor plans copied into
    assets/; only relative paths stored."""
class CalibrationMismatch(Exception): ...
```

## vlm.py / optimizer.py (M3) — interfaces pinned now

```python
class VLMProposal: ap_moves, channel_changes, power_deltas  (strict schema)
class VLMProposer(ABC):
    @abstractmethod
    def propose(self, render_png: bytes, metrics: MetricsPacket,
                constraints: VLMConstraints) -> VLMProposal: ...
class OllamaVLMProposer(VLMProposer): ...      # multimodal PNG+text
class TextOnlyVLMProposer(VLMProposer): ...    # JSON metrics fallback
class VLMFitLoop:
    def run(self, floor, max_iterations: int = 20) -> OptimizationResult
```

## config.yaml (M3) — keys pinned now

```yaml
vlm: {model: qwen4, text_model: "gemma4:26b", ollama_url: "http://localhost:11434"}
grid: {feet_per_cell: 1.0}
metrics: {min_rssi_dbm: -67.0}
optimizer: {min_delta_pct: 0.5, max_iterations: 20, convergence_pct: 0.1,
            max_ap_moves: 3, max_channel_changes: 1, max_power_changes: 2}
scoring: {coverage_weight: 1.0, cci_penalty: 0.5, roaming_bonus: 0.3, ap_penalty: 0.05}
```

## Test strategy (spec §13) → files

| Area | Test file | Notes |
|---|---|---|
| geometry/units | tests/test_geometry.py | ft↔m, FSPL anchor (40.05 dB @ 1 m/2.4 GHz), snap, hit-test |
| floor model | tests/test_floor.py | validation, zone-lock rule (smallest area, z_order tiebreak) |
| channel catalog | tests/test_channels.py | catalog load, validity, overlap fractions |
| data files | tests/test_data_files.py | schema shape of all three JSON files |
| propagation | tests/test_propagation.py | dtype float32, shape, golden snapshot, dirty slice, ≤100 ms envelope |
| metrics | tests/test_metrics.py | coverage/CCI/roaming semantics on synthetic tensor |
| scoring | tests/test_scoring.py | gate monotonicity, best_state inputs |
| bundle | tests/test_bundle.py | ZIP round-trip, atomic save crash sim, sha256 gating |
| VLM loop | tests/test_vlm_loop.py | mock proposer; validator rejection; revert (M3) |
| export | tests/test_export.py | HTML/CSV/PDF headless (M4) |
| UI | tests/test_ui_*.py | QT_QPA_PLATFORM=offscreen (M2) |

Engine tests must pass with `QT_QPA_PLATFORM=offscreen` unset and no display.

## M2 UI contracts (rfbui/) — pinned 2026-12-26

UI test bootstrap: `tests/ui_qapp.py` (orchestrator-owned) provides a session
`qapp` fixture on the offscreen platform; import as `from tests.ui_qapp import qapp`.
One QApplication per process. Interactive runs use WSLg with `DISPLAY=:0`.

### rfbui/dispatcher.py (Agent F)
```python
class DirtyDispatcher:
    """Spec §9 dirty-flag dispatcher. Tensor-dirty triggers: geometry, obstacles,
    ceiling zones, antenna, rotation_deg, pattern_plane, tx_power_dbm, band/channel/
    width, AP add/remove (-> full floor recompute, region=None). PHY-only dirty:
    spatial_streams, guard_interval_us (skip RF recompute). Visibility toggles and
    view-state changes NEVER dirty anything."""
    def mark_tensor_dirty(self, region: tuple[int, int, int, int] | None = None) -> None
        # (y0, x0, y1, x1) grid bounds, half-open; None = full floor recompute
    def mark_phy_dirty(self) -> None
    def set_callbacks(self, on_tensor, on_phy) -> None
    def flush(self) -> None  # coalesces marks from one edit transaction
```

### rfbui/apmodel.py (Agent F)
```python
class APTableModel(QAbstractTableModel):
    def __init__(self, stack: QUndoStack, dispatcher: DirtyDispatcher)
    def set_floor(self, floor: FloorDesign) -> None
    # columns per spec §8 core fields; cell edits route through dispatcher per §9;
    # mounting_height_ft is read-only when zone-locked (badge/tooltip data provided)
    def bulk_edit(self, ops: list) -> None  # ONE QUndoCommand for the whole batch
```
Bulk ops per spec §8: height (respecting zone locks, report skip count), rotation,
pattern plane, antenna, tx power (absolute or delta), band toggle, channel width,
NSS, GI, channel assignment (only channel_source != "locked").

### rfbui/canvas.py (Agent E)
```python
class CanvasView(QGraphicsView):
    # tools: PAN, CALIBRATE (two-click scale), WALL, OBSTACLE (rect), ZONE,
    #        AP_PLACE (drag/rotate), MEASURE, SELECT/ERASE
    # cursor-anchored wheel zoom, drag-pan, fit-to-floor; floor_lock after calibration
    # hit-test tolerance 8 px (canvas->feet via calibration.feet_per_pixel)
    # layer_visibility toggles item visibility only; never mutates geometry
```

### rfbui/main.py (Agent E)
MainWindow owns the single QUndoStack (Ctrl+Z / Ctrl+Y); wires canvas + AP dock
(QTableView with APTableModel), floor switcher, layer checkboxes, Current Floor /
All Floors scope. `main()` bootstrap entry respecting QT_QPA_PLATFORM.

### Agent E also owns tests/conftest.py for M2
Fix `make_ap` default `antenna_id` to a real id from data/antennas.json (currently
'ant-omni', which is not in the catalog — latent fixture bug found in wave 2).
Wave-1 tests (74) must stay green after the change. Agent F must NOT edit
conftest.py; if E's change breaks F's tests mid-run, F re-runs and reports.