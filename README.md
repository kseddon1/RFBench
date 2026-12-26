# RFBench — wireless design workbench

Lightweight, high-performance desktop wireless design and predictive survey
tool for indoor floor plans. Headless tensor-first RF engine (pure NumPy)
separated from the PyQt6 UI and the local VLM auto-tuner.

## Status

Authoritative progress lives in `PROJECT_PLAN.md` (single source of truth).
The goal specification is `docs/RFBench_goal_v1.4.md` (copy of the handoff
edition at `/home/kseddon/Projects/RFBench_goal_v1.4.md`). Module contracts
are in `docs/ARCHITECTURE.md`.

## Layout

```
RFBench/
├── rfbengine/      # headless RF engine — NO Qt, NO Ollama dependency
├── rfbui/           # PyQt6 GUI (optional import; M2)
├── data/            # materials.json, antennas.json, channels.json
├── config.yaml      # VLM model, grid, cutoffs, scoring weights (M3)
├── tests/           # headless engine tests; no display required
└── docs/            # spec, architecture contracts, project plan
```

## Quick start (headless engine)

```bash
/home/kseddon/Projects/.venv/bin/python -m pytest tests/ -q
```

The engine imports without PyQt6, Ollama, or any display server.