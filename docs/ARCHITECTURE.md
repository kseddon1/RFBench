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

## vlm.py / optimizer.py (M3) — SUPERSEDED

The early scaffold snippet that lived here (OllamaVLMProposer /
TextOnlyVLMProposer / vlm.model / ollama_url / optimizer.convergence_pct) is
obsolete. The canonical M3 contracts are the pinned section "M3 VLM-loop
contracts — pinned 2026-12-26" below: OllamaProposer / TextOnlyProposer,
VLMProposal(ap_moves, rotation_changes, channel_reassignments, power_changes),
config keys vlm.{endpoint,multimodal_model,text_model,timeout_s} and
optimizer.{min_delta_pct,max_iterations,convergence_delta_pct}. G's
rfbengine/vlm.py additionally exports VLM-suffixed aliases
(OllamaVLMProposer = OllamaProposer, TextOnlyVLMProposer = TextOnlyProposer)
so either spelling imports; the canonical names are authoritative.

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
(M2 complete: E fixed 8 real defects in the crashed attempt's canvas.py; both
halves verified at 294 tests; the module-Qt-free rule below is now enforced.)

## M3 VLM-loop contracts — pinned 2026-12-26

Spec §10 pins the loop: render → metrics packet → VLM proposal (capped ops) →
strict validator → NumPy scoring gate → apply/rollback, best_state snapshots,
one-click revert. Engine modules stay Qt-free; Ollama access via stdlib urllib
only (NO new pip dependencies in M3).

### Shared schema — rfbengine/vlm.py (Agent G owns; H imports it, must not edit)
```python
@dataclass(frozen=True)
class VLMConstraints:
    floor_width_ft: float; floor_height_ft: float
    locked_ap_ids: frozenset            # channel_source == "locked"
    tx_bounds_dbm: tuple                # (-100.0, 60.0)
    allowed_bands: tuple                # ("2.4", "5", "6")
    max_ap_moves: int = 3; max_channel_reassignments: int = 1
    max_power_changes: int = 2; max_rotation_changes: int = 3
    # orchestrator decision: spec caps moves/channel/power only; rotations capped
    # at 3 for symmetry — recorded in PROJECT_PLAN decision log
    obstacle_rects: tuple = ()           # blocks_ap_placement obstacles (validator input)

@dataclass(frozen=True)
class VLMProposal:
    ap_moves: tuple            # ((ap_id, x_ft, y_ft), ...)
    rotation_changes: tuple    # ((ap_id, rotation_deg), ...)
    channel_reassignments: tuple  # ((ap_id, channel), ...)
    power_changes: tuple       # ((ap_id, delta_dbm), ...)
    notes: str = ""
    raw: dict = field(default_factory=dict)   # raw model JSON, audit trail

class ProposalError(Exception): ...           # over-cap / unparseable proposal

class VLMProposer(ABC):
    @abstractmethod
    def propose(self, render_png: bytes | None, metrics: MetricsPacket,
                constraints: VLMConstraints) -> VLMProposal: ...
```
- `OllamaProposer`: POST to `{endpoint}/api/generate` (G documents the endpoint
  choice), stdlib urllib, robust JSON-block extraction from model output (models
  wrap JSON in prose), over-cap proposals raise ProposalError, retry with backoff
  (2 retries) then raise. Multimodal path sends base64 PNG; `TextOnlyProposer`
  sends JSON metrics only — **gemma4:26b never receives a PNG** (spec §15).
- `load_config(path) -> dict` (yaml.safe_load). config.yaml (G owns, repo root):
```yaml
vlm: {endpoint: "http://localhost:11434", multimodal_model: "qwen4:35b-a3b-q4_K_M",
      text_model: "gemma4:26b", timeout_s: 120}
grid: {feet_per_cell: 1.0}
metrics: {min_rssi_dbm: -67.0}
optimizer: {min_delta_pct: 0.5, max_iterations: 20, convergence_delta_pct: 0.1}
```

### rfbengine/optimizer.py (Agent H owns)
```python
@dataclass(frozen=True)
class IterationRecord:
    iteration: int; score_before: float; score_after: float | None
    applied: bool; reason: str; snapshot_path: str | None

@dataclass(frozen=True)
class OptimizationResult:
    best_state_path: str | None; iterations: tuple
    score_current: float; score_best: float
    converged: bool; stopped_reason: str

class VLMFitLoop:
    def __init__(self, proposer, *, render_fn=None, config_path="config.yaml",
                 snapshot_dir=None)
    def run(self, floor: FloorDesign, max_iterations: int = 20) -> OptimizationResult
    def revert_to_best(self, floor: FloorDesign) -> FloorDesign   # one-click revert
```
Loop per spec §10: render_fn(floor)->bytes|None (None ⇒ text-only path) →
metrics_packet → proposer.propose → validate_proposal(proposal, floor, constraints,
catalog) -> list[str] (schema+bounds+obstacle point-in-polygon+channel-lock+
catalog validity+rotation range+tx bounds; rejects BEFORE scoring) → score() gate
(apply only if score_new ≥ score_current + min_delta) → apply or rollback →
immutable before/after snapshot per iteration (exports/.best_state/, named by
iteration) → best_state = highest score. Stop: max_iterations or convergence
(Δscore < 0.1%). Never writes the bundle until the user accepts.

### rfbui/render.py + rfbui/vlm_panel.py (Agent I owns)
- render.py: `render_heatmap_png(canvas_view) -> bytes` (heatmap layer at canvas
  resolution; offscreen-safe — E's grab smoke test proves the paint path).
- vlm_panel.py: OptimizationPanel(QDockWidget): run/stop with the loop in a
  QThread (never block the event loop), iteration table (iteration, score
  before/after, applied, reason), best_state revert button, config label.
  Wires VLMFitLoop + proposers from config.yaml; tests use a fake proposer.

### M3 ownership (disjoint; nobody edits outside their manifest)
- G: rfbengine/vlm.py, config.yaml, tests/test_vlm.py
- H: rfbengine/optimizer.py, tests/test_optimizer.py
- I: rfbui/render.py, rfbui/vlm_panel.py, tests/test_ui_vlm_panel.py, tests/test_ui_render.py
- Read-only for all: rfbengine/{floor,geometry,channels,propagation,metrics,scoring,bundle}.py,
  rfbui/{main,canvas,apmodel,dispatcher}.py, tests/conftest.py, tests/ui_qapp.py,
  data/**, all existing tests, PROJECT_PLAN.md, docs/**.
- H imports rfbengine.vlm (G's); I imports rfbengine.optimizer (H's). If a
  parallel agent's API deviates from these pins, REPORT — do not edit their file.
- Tests: no real LLM calls in CI (fake proposer / monkeypatched transport);
  live Ollama smoke is orchestrator-only after the milestone. UI test files must
  stay module-Qt-free (collection-time poisoning rule). Engine stays Qt-free.

## M4 export + packaging contracts — pinned 2026-12-26

Spec §11 (handoff exports), §12 (layout: rfbengine/export.py, rfbui/export_dialog.py),
§13 (export tests), §17 (packaging note: PyQt6 optional GUI extra).
WeasyPrint 70.0 IS installed in the venv and PDF generation verified headless
(8,919-byte %PDF, 2026-12-26); all pango/gdk-pixbuf system deps present.

### rfbengine/export.py (Agent J owns) — headless, Qt-free
```python
class ExportError(Exception): ...

def tx_power_w(tx_power_dbm: float) -> float   # 10 ** ((dbm - 30) / 10)
def ap_schedule_rows(project) -> list[dict]
    # one row per AP per floor: floor_id, ap_id, name, enabled, x_ft, y_ft,
    # band, channel, width_mhz, tx_power_dbm, tx_power_w, spatial_streams,
    # guard_interval_us, mounting_height_ft (EFFECTIVE, zone-aware via
    # floor.effective_mounting_height), est_phy_mbps, channel_source
def write_ap_schedule_csv(project, path) -> None    # ap_schedule_all_floors.csv
def write_floor_ap_csv(project, floor_id, path) -> None
def build_html_report(project, *, render_fn=None, vlm_notes=None,
                        min_rssi_dbm=-67.0) -> str
def write_html_report(project, path, **kw) -> None
def pdf_available() -> bool                          # weasyprint importable
def write_pdf(html: str, path) -> None                # raises ExportError w/ install hint if absent
```
- HTML report (spec §11): site roll-up (site_name, schema_version, created_at,
  floor count, default ceiling height); per-floor: calibration provenance
  (image_sha256, feet_per_pixel, px dims), embedded PNG snapshot(s) as base64
  data URIs when render_fn(floor) returns bytes (None ⇒ graceful text-only
  section, never an error), AP schedule table, metrics summary (coverage/CCI/
  roaming via metrics_packet at min_rssi_dbm), optional VLM notes section.
- render_fn: Callable[[FloorDesign], bytes | None] — injectable, same pattern as
  VLMFitLoop; export.py NEVER imports Qt or rfbui.
- PDF: WeasyPrint HTML→PDF, headless-safe. pdf_available() False ⇒ write_pdf
  raises ExportError with the pip line. No reportlab fallback in v1.4 (document).
- validation_deltas.csv: optional; J documents the trigger choice (e.g. only
  when validation pins/measured samples exist in the project).
- tests/test_export.py (J): HTML contains site name + provenance hex + data-URI
  PNG when render_fn supplied; CSV columns include BOTH tx_power_dbm and
  tx_power_w with exact values; per-floor CSV; PDF written headless (no display,
  QT_QPA_PLATFORM unset); exports never mutate the ProjectDesign; engine Qt-free.

### rfbui/export_dialog.py (Agent K owns) + packaging
- ExportDialog(QDialog): format selection (HTML/PDF/CSV), scope (current floor /
  all floors), output directory; wires render_fn via rfbui.render + a hidden
  CanvasView per floor (offscreen-safe); status label; K documents blocking vs
  deferred choice.
- K also owns pyproject.toml + README.md: PyQt6 as optional GUI extra per spec
  §17 (headless engine installable/testable without Qt), weasyprint as optional
  export extra, console entry point if sensible; README: install (headless vs
  GUI), config.yaml keys, quickstart, test commands.
- tests/test_ui_export.py (K): offscreen, module-Qt-free rule.

### M4 ownership (disjoint)
- J: rfbengine/export.py, tests/test_export.py
- K: rfbui/export_dialog.py, tests/test_ui_export.py, README.md, pyproject.toml
- Read-only for both: everything else (incl. config.yaml — FROZEN after M3,
  rfbengine/{floor,geometry,channels,propagation,metrics,scoring,bundle,vlm,
  optimizer}.py, rfbui/**, data/**, all tests, PROJECT_PLAN.md, docs/**).
- Hard rules as M3: no git, no network in tests, no pip installs (orchestrator
  pre-installed weasyprint), engine Qt-free, UI test files module-Qt-free,
  paste real pytest output. Baseline: 405 tests green.

## M5 application-shell contracts (pinned 2026-12-26, approved by kseddon)

Goal: turn the bare `main()` harness into a usable app WITHOUT touching any
component outside the ownership manifest. All components (CanvasView tools,
APTableModel, DirtyDispatcher, ExportDialog, OptimizationPanel, bundle I/O)
already exist and are tested; M5 is pure wiring + shell tests.

### Ownership (disjoint)
- Agent L owns: `rfbui/main.py` (expand), `tests/test_ui_shell.py` (new).
- Read-only for L: everything else, incl. `rfbengine/**`, other `rfbui/**`,
  `data/**`, `config.yaml` (FROZEN), all existing tests, docs, plan.
- If a component lacks an API the shell needs, L REPORTS it in `issues`
  (orchestrator adjudicates); L does not edit component files.
- Hard rules as M3/M4: no git, no network in tests, no pip installs, engine
  stays Qt-free, `tests/test_ui_shell.py` module-Qt-free (runtime binding via
  autouse fixture, mirroring tests/test_ui_export.py), paste real pytest output.
- Baseline: 437 tests green before and after; suite command
  `/home/kseddon/Projects/.venv/bin/python -m pytest tests/ -o addopts="" -q`.

### MainWindow pins (objectNames are the contract; tests/test_ui_main.py and
### tests/test_ui_export.py keep passing — do not break existing objectNames:
### main_toolbar, floor_switcher, scope, ap_table, layer_*)
- Menu bar with one `&File` menu (objectName `file_menu`) containing, in order,
  actions with these objectNames and texts:
  - `new_project_action` "&New Project" — builds an empty ProjectDesign via
    floor.py's real API (audit constructor/defaults; floor named "Floor 1"),
    then `set_project`.
  - `open_bundle_action` "&Open Bundle…" — QFileDialog filter
    "Wireless survey (*.wsurvey)"; load via rfbengine.bundle's real function
    (audit name/signature); `set_project`.
  - `save_bundle_action` "&Save Bundle" — saves to the current bundle path if
    known, else prompts Save As; atomic per bundle.py.
  - `save_bundle_as_action` "&Save Bundle As…" — always prompts.
  - `import_image_action` "&Import Floor-Plan Image…" — QFileDialog png/jpg/
    jpeg/bmp → QImage → `canvas.set_floor_image`; if no project/floor exists,
    create one (floor name = file stem). Image import is NOT an RF geometry
    change: never mark the dispatcher dirty.
  - `export_action` "&Export…" — opens ExportDialog MODELESS (setModal(False),
    show()); call `dialog.set_project(window.project)` each time it opens.
  - `quit_action` "E&xit".
- All file pickers route through module-level helpers in main.py:
  `_pick_open_bundle`, `_pick_save_bundle`, `_pick_image_file` — tests
  monkeypatch these instead of fighting QFileDialog.
- Tool palette toolbar (objectName `tool_palette`): nine checkable actions in
  Tool-enum order (pan, calibrate, wall, obstacle, zone, ap_place, measure,
  select, erase), objectNames `tool_<value>`, in a QActionGroup (exclusive,
  pan checked by default); `triggered` → `canvas.set_tool(Tool.<value>)`.
  Plus non-checkable `fit_action` "Fit" → `canvas.fit_to_floor`, and
  checkable `unlock_floor_action` "Unlock Floor" reflecting
  `canvas.floor_locked` state (best-effort sync on floor switch).
- Docks: OptimizationPanel (already a QDockWidget) docked in the RIGHT dock
  area (stacks under the AP dock). Window syncs `panel.set_floor(current_floor)`
  on every floor switch; the panel's own revert/refresh path stays as built
  (do not double-refresh). ExportDialog is modeless (not docked).
- Status bar reports bundle save/open results and export completion/failure.
- `main(argv)` and `MainWindow(project=None, dispatcher=None, recompute=None,
  parent=None)` signatures UNCHANGED. `main()` never overrides QT_QPA_PLATFORM
  (offscreen for tests, xcb interactive — spec §16/§17).

### tests/test_ui_shell.py coverage (offscreen, module-Qt-free, no network)
- File menu actions exist with pinned objectNames/texts; each action is
  connected (triggering new_project_action yields a 1-floor project in the
  floor switcher).
- Tool palette: exclusive check state tracks `canvas.tool`; clicking each tool
  action sets it.
- Save→open round-trip: save a project to a tmp .wsurvey, open it back,
  project geometry identical (use bundle's own integrity checks).
- Import image sets the floor image and does NOT invoke dispatcher callbacks
  (count unchanged).
- export_action opens the dialog with the project set; OptimizationPanel is
  docked and `engine_available` reflects config.yaml.
- Existing baseline (437) stays green — run the full suite, paste the tail.

---

## v1.6 algorithmic optimization contracts (pinned 2026-12-29)

Goal: `~/Projects/Goals/RFBench_Algorithmic_Optimization_GOAL.md` (v1.6).
Replaces the VLM tab with a deterministic simulated-annealing optimizer.
Fixed variables: AP count k and per-AP tx power. Decision variables: AP
location (snapped to valid mount candidates) and channel (per band, from the
pinned catalog). No Ollama, no LLM proposer, no PNG render in this path.

### rfbengine/algo_opt.py (headless, Qt-free)

```python
class AnnealOptimizer:
    def __init__(self, *, config_path="config.yaml", snapshot_dir=None, seed=42)
    best_state_path -> Optional[str]      # property
    best_energy -> Optional[float]         # property
    def stop(self) -> None                 # cooperative cancellation
    def run(self, floor: FloorDesign, max_iterations: Optional[int] = None) -> AnnealResult
    def revert_to_best(self, floor: FloorDesign) -> FloorDesign
```

- `AnnealIteration` fields: iteration, energy_before, energy_after, applied,
  reason, snapshot_path. `AnnealResult` fields: best_state_path, iterations
  (tuple), energy_current, energy_best, converged, stopped_reason.
- Energy (minimize): `E = lam_cov * Σ_g w_g * max(0, tau_dbm - R_i*_g)^2
  + lam_cci * Σ_g w_g * max(0, tau_sinr - SINR_g)^2` with `i*_g = argmax_i
  R_i,g`; see MATHEMATICS.md §16 for the SINR adapter.
- Moves: location swap (one enabled AP → random candidate mount within
  move_radius_ft cells), channel reassignment (one UNLOCKED AP → random
  catalog channel for its band), DSATUR-style graph-coloring repair every
  `repair_every` proposals (locations held fixed). Metropolis
  `min(1, exp(-dE/T))`, geometric cooling `T *= cooling` per
  `steps_per_temp` proposals. Stops at t_min (converged), max_iterations,
  cooperative stop(), or no_proposals_possible (all channels locked and no
  candidates — impossible on a real floor).
- Config: `algo_optimizer` section of config.yaml (lam_cov, lam_cci,
  sinr_floor_db, noise_mw, t0, cooling, steps_per_temp, t_min, repair_every,
  max_iterations, seed, optional cell_weights hook). Missing/malformed config
  → module defaults (never fatal). tau_dbm comes from `metrics.min_rssi_dbm`.
- Determinism: `numpy.random.default_rng(seed)`; identical floor + config +
  seed → bitwise-identical result (pinned by tests/test_algo_opt.py).
- Snapshots: write-once `floor_NNNN.json` under snapshot_dir (None →
  cwd-relative `exports/.best_state`), payload `{iteration, energy_before,
  energy_after, applied, reason, before, after}`, `O_CREAT|O_EXCL`, never
  overwritten. `run()` mutates the floor IN MEMORY only (APRecord identity
  preserved); the bundle is never written until the user accepts.
- Locked APs (`channel_source == "locked"`) never change channel; their
  location may still move.

### rfbui/algo_panel.py

`AlgorithmOptimizationPanel(QDockWidget)`, window title "Algorithm
Optimization". Controls: Run / Stop / Revert to best_state; iteration table
columns `("iteration", "energy_before", "energy_after", "applied", "reason")`;
SA-parameter config label (no model path). QThread worker `_LoopThread` runs
`loop.run(floor, max_iterations)` off the GUI thread; queued signals
(`run_finished`, `run_failed`, `state_reverted`, `status_message`).
`set_floor`, `engine_available`, `last_result`, `running`. Graceful
degradation: run disabled with tooltip when `rfbengine.algo_opt` is not
importable (injected `loop_factory` re-enables).

### main.py wiring (v1.6)

`rfbui/main.py` imports `AlgorithmOptimizationPanel` (NOT OptimizationPanel);
`self.algo_panel` docks in the LEFT area, tabified Layers / APs / Algorithm
Optimization / Signal Strength; `_switch_floor` syncs `algo_panel.set_floor`.
`rfbui/vlm_panel.py`, `rfbengine/vlm.py`, `rfbengine/optimizer.py` remain
importable (backward compat; tests/test_ui_vlm_panel.py, test_optimizer.py,
test_vlm.py stay green) but are unwired from the shell.

## v1.7 RF calibration contracts (pinned 2026-12-30; goal v1.7.1)

### rfbengine/survey.py (headless: NumPy + stdlib + PyYAML; no Qt, no network)
- Survey file `schema_version "1.0"`: `sensors` (sensor_id, host, x_ft, y_ft,
  band, role fixed|mobile, token_env = env-var NAME), `targets` (bssid, ap_id,
  ssid, note), `samples` (t, x_ft, y_ft, bssid, rssi_dbm, band [required],
  channel, source, n_frames, antenna_id). `load_survey` / `save_survey`
  (validated, atomic write) / `validate_survey_dict`.
- `group_points`, `crossing_counts` (mirrors the `_ap_block` crossing test),
  `evaluate_points` (exclusion reasons: unmapped, unknown_ap, ap_disabled,
  band_disabled, outside_floor).
- `CalibrationFitter(config_path=…, **overrides).fit(floor, sf, targets=None,
  base_losses=None) -> CalibrationProposal` (global_offset_db,
  receiver_offsets_db, ap_offsets_db, material_deltas_db, insufficient,
  support, clamped, stats, evaluations).
- `calibrated_material_losses(catalog, rf_calibration)`,
  `proposal_to_rf_calibration(proposal, source_floor_id=, applied_at=)`.

### Engine seams
- `compute_signal` / `compute_signal_dirty` / `compute_cci` accept
  `material_losses=None` (None = `data/materials.json`).
- `ProjectDesign.rf_calibration: Optional[dict]` ↔ optional `project.json`
  key `rf_calibration` (omitted when None).

### rfbui/wlanscope_client.py (Qt-free, stdlib urllib)
- `WlanscopeClient(host, token, fetch=None)`: `health()`, `sensor_id()`,
  `readings()` (GET /state), `bss_reading(bssid)` (GET /bss/<bssid>, None on
  404). Errors are `WlanscopeError` and never contain the token.
- `FreshReadingAccumulator`, `collect_window`, `collect_windows` (multi-node,
  per-node error isolation), `dwell_reading`, `results_to_samples`.

### rfbui/survey_panel.py — `SurveyPanel` ("RF Calibration", objectName survey_panel)
- objectNames: sensor_table, target_table, proposal_table, collect_button,
  walk_button, walk_source_combo, walk_target_combo, walk_band_combo,
  fit_button, apply_button, clear_calibration_button, stats_label,
  diagnostics_label, applied_label, measured_color_mode.
- Seams: `client_factory(host, token_env)`, `synchronous`,
  `_ask_manual_rssi`, `_pick_survey_path`.
- `request_stop()` keeps partial results; `stop_workers()` waits and discards
  them (floor switch, MainWindow.closeEvent).
- Apply/Clear: sets `project.rf_calibration`, calls
  `dispatcher.mark_tensor_dirty(None)`, emits `calibration_changed`
  (MainWindow then flushes).

### Canvas / main
- `Tool.SURVEY_STAMP` emits `survey_stamp_requested(x_ft, y_ft)`. It never
  edits the design.
- LAYERS gains `"measured"`. `set_measured_points(points, mode="rssi"|"residual")`
  is view-state only.
- `MainWindow.material_losses()` feeds `_default_recompute`.
  `win.survey_panel` is tabified after Signal Strength.

### Tools
- `tools/pull_wlanscope_survey.py --node … --token-env VAR --out … [--x --y
  --band --ap-map --window --interval]`. Exit codes: 0 ok, 2 args/survey,
  3 node unreachable/unauthorized.
