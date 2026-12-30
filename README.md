# RFBench — wireless design workbench

Lightweight, high-performance desktop wireless design and predictive survey
tool for **indoor** floor plans. Headless tensor-first RF engine (pure NumPy)
separated from the PyQt6 UI; AP placement + channel optimization is a
deterministic simulated-annealing algorithm (v1.6 — replaces the former local
VLM auto-tuner, whose modules remain importable for backward compatibility).

- **Goal specification:** `docs/RFBench_goal_v1.4.md` (handoff edition v1.4)
- **Module contracts:** `docs/ARCHITECTURE.md`
- **Mathematics reference:** `docs/MATHEMATICS.md` (heatmap model, materials, audit cross-refs)
- **Progress (single source of truth):** `PROJECT_PLAN.md`

## Layout

```
RFBench/
├── rfbengine/      # headless RF engine — NO Qt, NO Ollama dependency
├── rfbui/          # PyQt6 GUI (optional import: canvas, AP table, algorithm
│                   #   optimization panel, export dialog)
├── data/           # materials.json, antennas.json, channels.json
├── config.yaml     # SA optimizer knobs, grid resolution, RSSI cutoff, scoring
├── tests/          # pytest; engine tests headless, UI tests QT_QPA_PLATFORM=offscreen
└── docs/           # spec, architecture contracts, project plan
```

Canonical units: **feet** for all planar geometry and heights, **dBm** for
power, **MHz** for channel width. Bundle format: `.wsurvey` ZIP with
`schema_version: "1.3"` (string). Indoor only in v1.4 — no outdoor/macro
modeling.

## Install

Per spec §17, PyQt6 is an **optional GUI extra** so the headless engine can be
installed and tested on machines with no Qt / no WSLg.

```bash
cd RFBench
python -m venv .venv && source .venv/bin/activate   # or use the shared venv

# Headless engine only (no Qt): engine + its tests work with this alone
pip install -e .                # core: numpy + PyYAML

# + desktop GUI (PyQt6)
pip install -e ".[gui]"

# + PDF export (WeasyPrint HTML→PDF; headless-safe, no X display needed)
pip install -e ".[export]"

# + test tooling
pip install -e ".[dev]"

# Everything (interactive workstation)
pip install -e ".[all]"
```

WeasyPrint also needs its system libraries on Linux/WSL (one-time):

```bash
sudo apt-get install -y libpango-1.0-0 libpangocairo-1.0-0 \
  libgdk-pixbuf2.0-0 libffi-dev shared-mime-info
```

### Packaging notes

- `[project.scripts] rfbench = "rfbui.main:main"` is declared but only works
  when the `gui` extra (PyQt6) is installed — it does not affect the test
  workflow, which runs from the source tree (`python -m pytest tests/`).
- The engine (`rfbengine/`) imports nothing from Qt, Ollama, or any display
  stack: pure NumPy + stdlib + PyYAML. Enforced by grep in CI and by engine
  tests asserting `"PyQt6" not in sys.modules`.

## QT_QPA_PLATFORM (WSL2/WSLg)

| Context | Value | Notes |
|---------|-------|-------|
| Interactive use (WSLg → Windows desktop) | `xcb` (default, usually unset) | `QApplication` connects to `DISPLAY=:0`; windows render on Windows. Never force `offscreen` interactively — windows won't appear. |
| Headless CI / export tests | `offscreen` | No display required; used for all UI tests and PDF generation. |

## Quickstart

1. **Open a bundle** — load a `.wsurvey` project (`rfbengine.bundle.load_bundle`);
   floor plans are copied into the bundle's `assets/` on import (copy-on-import,
   relative paths only). Calibration integrity is gated on `image_sha256`.
2. **Draw** — in the GUI (`python -m rfbui.main` or the `rfbench` console
   script): two-click scale calibration, wall drawing (0°/45°/90° snapping),
   rectangular obstacles, ceiling-height zones, AP placement/drag/rotate,
   measure tool, undo/redo (Ctrl+Z / Ctrl+Y). Layer checkboxes toggle
   visibility only — they never mutate geometry.
3. **Optimize** — the deterministic SA optimizer (v1.6, goal §1): simulated
   annealing over AP location + channel with periodic graph-coloring channel
   repair; energy = coverage-floor deficit + co-/adjacent-channel SINR deficit;
   seeded RNG gives reproducible results; immutable per-iteration snapshots and
   one-click revert to `best_state`. Hyperparameters come from the
   `algo_optimizer` config.yaml section. (The legacy VLM auto-tune loop, spec
   §10, remains importable but is unwired from the shell.)
4. **Export** — see below.

## config.yaml keys

| Key | Default | Meaning |
|-----|---------|---------|
| `vlm.endpoint` | `http://localhost:11434` | Ollama API endpoint |
| `vlm.multimodal_model` | `qwen4:35b-a3b-q4_K_M` | model that receives the PNG render (never sent to the text-only model, spec §15) |
| `vlm.text_model` | `gemma4:26b` | text-only fallback; JSON metrics only |
| `vlm.timeout_s` | `120` | HTTP timeout for proposals |
| `grid.feet_per_cell` | `1.0` | propagation grid resolution (cells per foot) |
| `metrics.min_rssi_dbm` | `-67.0` | coverage cutoff (dBm) |
| `optimizer.min_delta_pct` | `0.5` | score-gate minimum improvement (%) |
| `optimizer.max_iterations` | `20` | VLM loop iteration cap |
| `optimizer.convergence_delta_pct` | `0.1` | convergence stop threshold (%) |
| `algo_optimizer.lam_cov` / `lam_cci` | `1.0` / `1.0` | energy-term weights (coverage / interference) |
| `algo_optimizer.sinr_floor_db` | `15.0` | SINR floor for the interference term (dB) |
| `algo_optimizer.noise_mw` | `1e-10` | SINR denominator noise floor (mW) |
| `algo_optimizer.t0` / `cooling` / `steps_per_temp` / `t_min` | `5.0` / `0.95` / `50` / `0.01` | SA temperature schedule |
| `algo_optimizer.repair_every` | `10` | graph-coloring channel repair period (proposals) |
| `algo_optimizer.max_iterations` | `200` | SA iteration cap |
| `algo_optimizer.seed` | `42` | RNG seed (determinism) |

No credentials belong in `config.yaml`.

## Tests

```bash
# Full suite, headless (engine + UI; UI runs offscreen)
QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q

# With a visible summary line (pyproject sets no addopts)
python -m pytest tests/ -o addopts="" -q
```

- Engine tests must pass with `QT_QPA_PLATFORM` unset and no display.
- UI test files stay **module-Qt-free**: pytest imports every test module at
  collection time, and engine tests assert PyQt6 is absent from `sys.modules`;
  Qt is bound at test RUN time via autouse fixtures (see
  `tests/test_ui_render.py` for the pattern).
- Interactive GUI runs use WSLg with `DISPLAY=:0` — never force `offscreen`
  interactively.

## Export (spec §11)

Handoff exports are produced by the headless engine module
`rfbengine/export.py` (Qt-free) and wired into the GUI by
`rfbui/export_dialog.py` (`ExportDialog`):

- **Combined HTML report** — site roll-up, calibration provenance
  (`image_sha256`, `feet_per_pixel`), per-floor heatmap snapshots embedded as
  base64 data-URI PNGs (when a render pipeline is supplied), AP schedule
  tables, metrics summary, optional VLM notes.
- **PDF** — WeasyPrint HTML→PDF, headless-safe (no X display). When
  WeasyPrint is absent the dialog reports the missing dependency gracefully
  instead of failing; there is no reportlab fallback in v1.4.
- **CSV schedules** — `ap_schedule_all_floors.csv` (one row per AP per floor,
  with **both** `tx_power_dbm` and `tx_power_w` columns) and per-floor CSVs.
- Exports never mutate the `ProjectDesign`; export runs synchronously on the
  calling thread (documented blocking-vs-deferred choice in
  `rfbui/export_dialog.py`).

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Kirk Seddon.
