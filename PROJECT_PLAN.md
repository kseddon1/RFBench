# RFBench — PROJECT_PLAN.md (Single Source of Truth)

Goal spec: `docs/RFBench_goal_v1.4.md` (handoff edition v1.4, 2026-12-26).
Module contracts: `docs/ARCHITECTURE.md`.

This file is the only source of current progress. Every completed sub-goal,
blockage, or decision is recorded here immediately with evidence.

## Milestone status

| Milestone | Scope | Status | Evidence |
|---|---|---|---|
| M1 | Headless engine: bundle I/O, data model, propagation tensor, metrics, channel catalog, headless tests green (no display) | IN PROGRESS | — |
| M2 | Canvas + AP table: PyQt6 canvas, tools, layers, floor_lock, QAbstractTableModel, dirty-flag dispatcher, undo/redo | NOT STARTED | — |
| M3 | VLM loop: offscreen render, validator, scoring gate, best_state/rollback, iteration snapshots, dual-path adapter | NOT STARTED | — |
| M4 | Exports + packaging: HTML/PDF report, CSVs, pyproject, docs | NOT STARTED | — |

## Environment facts (verified 2026-12-26)

- venv: `/home/kseddon/Projects/.venv` — Python 3.14.7, numpy 2.5.5, Pillow 13.0.0, PyYAML, pytest 9.2.0, PyQt6 6.12.2 (abi3 wheel, works on 3.14). weasyprint NOT yet installed (M4; needs apt pango deps).
- `DISPLAY` empty in agent shells even though WSLg is active (`/mnt/wslg` present). GUI runs (M2) must `export DISPLAY=:0` explicitly; headless tests use `QT_QPA_PLATFORM=offscreen`.
- Ollama live: `qwen4:35b-a3b-q4_K_M` (VLM default per spec §1), `gemma4:26b` (text-only fallback per spec §15).
- `WirelessScenarioSimulator/` is the abandoned project referenced by the spec — contains only an empty venv, no code. Not referenced by RFBench.
- pytest 9.2.0 installed in venv (2026-12-26). M1 test runs use it directly.

## Decision log

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-26 | Spec v1.4 accepted as-is; no open questions block the build (§1 and §15 resolve all prior opens) | Handoff edition is self-resolved |
| 2026-12-26 | Flat repo layout per spec §12; engine tests in top-level `tests/` (pytest) | Spec lists both `rfbengine/tests/` and top-level `tests/`; top-level avoids packaging surprises |
| 2026-12-26 | Performance-envelope test policy: dirty-slice ≤100 ms median (10 runs, 300×300 ft, 1 ft/cell, ≤30 radios) asserted on the dev machine; full-floor recompute budget ≤1.0 s as a guard rail | Spec §1/§15 pins ≤100 ms per dirty slice; medians avoid CI flake; record actuals here when first measured |
| 2026-12-26 | `schema_version` is the string `"1.3"` everywhere incl. `project.json` | Spec §1 |
| 2026-12-26 | FSPL formula pinned: `FSPL_dB = 20*log10(d_m) + 20*log10(f_MHz) - 27.55` (d in meters, f in MHz); ft→m conversion (1 ft = 0.3048 m) at the RF boundary only | Spec §5; formula verified against 40.05 dB @ 1 m / 2.4 GHz |
| 2026-12-26 | Wall/obstacle loss model: per-crossing dB from `materials.json` keyed by band ("2.4"/"5"/"6"); propagation agent may implement via vectorized ray-crossing count or flood-fill path accumulation, but must document the chosen model in the module docstring and freeze it with a golden tensor test | Spec §1 "multi-wall indoor attenuation"; keeps physics honest without pinning one algorithm |
| 2026-12-26 | AP azimuth pattern: `antennas.json` entries carry `gain_dbi` (max), optional `beamwidth_deg` + `sidelobe_db`; isotropic when no beamwidth. Elevation pattern recorded but not in v1.4 math | Spec §4 `pattern_plane`; 2D indoor scope (§2) |
| 2026-12-26 | CCI score semantics pinned: pairwise channel-overlap fraction (same channel = 1.0, adjacent = partial per catalog table) averaged over enabled AP pairs on the floor, 0..1 | Spec §8 overlap table, §10 metrics packet |
| 2026-12-26 | Roaming overlap = % of floor grid cells covered by ≥2 enabled radios (cutoff = `min_rssi_dbm`); target band 20–30% is a scoring bonus band, not a hard constraint | Spec §2 goal 3, §10 step 5 |

## Progress log

- 2026-12-26: Scaffold created (pyproject, .gitignore, README, PROJECT_PLAN, docs/ARCHITECTURE, package skeletons). Git baseline committed. M1 wave 1 dispatched: Agent A (floor.py + geometry.py + tests), Agent B (channels.py + data/*.json + tests).