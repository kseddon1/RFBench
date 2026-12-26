# RFBench — PROJECT_PLAN.md (Single Source of Truth)

Goal spec: `docs/RFBench_goal_v1.4.md` (handoff edition v1.4, 2026-12-26).
Module contracts: `docs/ARCHITECTURE.md`.

This file is the only source of current progress. Every completed sub-goal,
blockage, or decision is recorded here immediately with evidence.

## Milestone status

| Milestone | Scope | Status | Evidence |
|---|---|---|---|
| M1 | Headless engine: bundle I/O, data model, propagation tensor, metrics, channel catalog, headless tests green (no display) | **DONE 2026-12-26** — 206 tests green headless, no Qt/display; perf envelope met (dirty-quarter median 41.3 ms ≤ 100 ms; full-floor 300×300 median 184.3 ms ≤ 1.0 s, 30 radios, 1 ft/cell); golden tensor sha256 ab6ebf27… frozen | commits 0371840, 80592a7, wave-2 (see progress log) |
| M2 | Canvas + AP table: PyQt6 canvas, tools, layers, floor_lock, QAbstractTableModel, dirty-flag dispatcher, undo/redo | **DONE 2026-12-26** — 294 tests green (206 M1 + 88 UI: F 57, E 31), all offscreen; offscreen render smoke, byte-identical undo/redo round-trip, floor_lock immutability, zero-mark layer toggles verified; engine still Qt-free; conftest antenna fixture fixed ('ant-omni' → 'omni_dipole_2dbi') with wave-1 131 still green | commit see progress log |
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

| 2026-12-26 | Wave-1 engine-internal conventions (other modules must honor): obstacle (x_ft,y_ft) is rectangle CENTER with rotation about center; tx_power_dbm bounds [-100, 60]; GI enum {400,800,1600}; pattern_plane/channel_source enums per spec §4 | Agent A choices, spec pins field names only |
| 2026-12-26 | Channel catalog verified against vendor docs: 2.4 GHz ch1-14 (12-14 region-flagged), 5 GHz center=5000+5n (UNII-1 36-48, DFS 52-64 & 100-144, UNII-3 149-165; ch96 excluded, documented), 6 GHz ch 1,5,...,233 center=5950+5n; 2.4 GHz widths limited to [20,40] (physical); overlap_fraction = spectrum intersection / min(width_a,width_b) | Agent B, 12 provenance URLs in data/channels.json |
| 2026-12-26 | Ambiguous plain-number channel ids across bands raise ValueError instead of guessing (1 exists in 2.4 & 6 GHz; 149-165 in 5 & 6 GHz) | Agent B safety choice |
| 2026-12-26 | Wall-loss algorithm (propagation): vectorized ray-crossing count per cell; strict endpoint side test; deterministic; frozen by golden sha256 ab6ebf27… | Agent C wave-2 |
| 2026-12-26 | est_phy_mbps formula: NSS*width*log2(1+10^(snr/10)) * 0.5 planning efficiency * GI factor (1 - 0.1*log2(gi/400)); monotonic in SNR/width/NSS; never triggers RF recompute | Agent C wave-2 |
| 2026-12-26 | pytest 9.2.0: addopts="-q" suppressed the summary line in captured output; removed addopts from pyproject (use `-o addopts=""` when a summary is needed) | orchestrator fix |
| 2026-12-26 | tests/conftest.py make_ap default antenna_id 'ant-omni' is not in data/antennas.json (latent fixture bug, harmless so far); assigned to Agent E (M2) to fix with wave-1 tests kept green | found in wave 2 |
| 2026-12-26 | M2 complete (E+F): 294 tests green; E fixed 8 real defects in the crashed attempt's canvas.py (inverted isNull check, no-op AP-drag undo, calibration span in wrong units, raw QRectF preview abort, QPolygonF/QUndoStack in QtGui not QtCore/QtWidgets, two-arg setScale); conftest antenna fixed to 'omni_dipole_2dbi' with wave-1 131 green; Qt6 QPointF.toPoint() rounds (test expectations updated) | verified by orchestrator |
| 2026-12-26 | VLM proposal rotation changes capped at 3/turn (spec §10 caps AP moves ≤3, channel reassignments ≤1, power changes ≤2 but not rotations; orchestrator adds the rotation cap for symmetry) | M3 contract pin |

## Progress log

- 2026-12-26: Scaffold created (pyproject, .gitignore, README, PROJECT_PLAN, docs/ARCHITECTURE, package skeletons). Git baseline committed. M1 wave 1 dispatched: Agent A (floor.py + geometry.py + tests), Agent B (channels.py + data/*.json + tests).
- 2026-12-26: M1 wave 1 verified and committed as 80592a7 — full suite 131 passed (A: 74, B: 57), exit 0; git status matched ownership manifests exactly (no stray files); zero Qt imports in rfbengine/; zero secret-pattern hits in diff; channel/FSPL/zone-lock anchors re-verified via tests. Wave 2 dispatched: Agent C (propagation.py + metrics.py + scoring.py + tests), Agent D (bundle.py + tests/test_bundle.py).
- 2026-12-26: M1 wave 2 verified and committed — full suite 206 passed (wave-1 131 + RF core 56 + bundle 19), exit 0, independently re-run by orchestrator; git status matched manifests; zero Qt imports in engine; zero secret patterns. Perf actuals (300×300 ft, 1 ft/cell, 30 radios, WSL): dirty-quarter median 41.3 ms (min 39.0/max 137.3) ≤ 100 ms envelope MET; full-floor median 184.3 ms (min 173.0/max 322.5) ≤ 1.0 s guard MET. Golden tensor sha256 ab6ebf27… identical across OS processes. **M1 DONE.** M2 dispatched: Agent E (main.py + canvas.py + conftest antenna fix + UI tests), Agent F (apmodel.py + dispatcher.py + UI tests).
- 2026-12-26: M2 part 2 (Agent F) landed and independently verified — rfbui/dispatcher.py (172 L), rfbui/apmodel.py (840 L), tests/test_ui_dispatcher.py (171 L), tests/test_ui_apmodel.py (476 L): 57 tests pass offscreen (orchestrator re-run), engine stays Qt-free, zero secret patterns. Findings recorded: (1) QUndoStack/QUndoCommand live in PyQt6.QtGui in this build (not QtWidgets); (2) pytest imports every test module at COLLECTION time — module-level Qt imports in test_ui_* files poison the engine's 'PyQt6 not in sys.modules' headless assertions (7 tests failed); fixed via runtime Qt binding in autouse fixtures — all UI test files must stay module-Qt-free; (3) band-toggle edits are adaptive (re-validate channel/width vs ChannelCatalog, e.g. 2.4 ch1 → 5 ch36) rather than reject-on-invalid, to avoid deadlocking cross-band edits. Agent E part 1 crashed twice on subagent context-compression infra errors; re-dispatched as deleg_feef2106 and steered with both pitfalls + the QtGui finding.