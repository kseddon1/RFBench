# SPDX-License-Identifier: MIT
"""RFBench antenna / material catalog accessors (headless, Qt-free).

Reads/writes the two catalog data files::

    data/antennas.json   -> {"antennas": [ {...}, ... ]}
    data/materials.json  -> {"materials": [ {...}, ... ]}

All accessors return shallow copies so callers can mutate freely without
corrupting the on-disk source until :func:`save_antennas` / :func:`save_materials`
is explicitly called.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ANTENNAS_PATH: Path = _DEFAULT_DATA_DIR / "antennas.json"
MATERIALS_PATH: Path = _DEFAULT_DATA_DIR / "materials.json"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_antennas(path: Path = ANTENNAS_PATH) -> list[dict[str, Any]]:
    """Return the antenna catalog as a list of dict copies."""
    data = _load_json(path)
    antennas = data.get("antennas", [])
    return [dict(a) for a in antennas] if isinstance(antennas, list) else []


def load_materials(path: Path = MATERIALS_PATH) -> list[dict[str, Any]]:
    """Return the material catalog as a list of dict copies."""
    data = _load_json(path)
    materials = data.get("materials", [])
    return [dict(m) for m in materials] if isinstance(materials, list) else []


def antenna_by_id(antennas: list[dict[str, Any]], antenna_id: str) -> dict[str, Any] | None:
    """Find an antenna by ``id``; None when absent."""
    for a in antennas:
        if a.get("id") == antenna_id:
            return a
    return None


def material_by_id(materials: list[dict[str, Any]], material_id: str) -> dict[str, Any] | None:
    """Find a material by ``id``; None when absent."""
    for m in materials:
        if m.get("id") == material_id:
            return m
    return None


def next_id(existing: list[dict[str, Any]], prefix: str) -> str:
    """Smallest unused ``prefix-N`` id against a list of id-bearing dicts."""
    taken = {str(e.get("id", "")) for e in existing}
    n = 1
    while f"{prefix}-{n}" in taken:
        n += 1
    return f"{prefix}-{n}"


def save_antennas(antennas: list[dict[str, Any]], path: Path = ANTENNAS_PATH) -> None:
    """Persist the antenna catalog back to its JSON file (preserves version/meta)."""
    data = _load_json(path)
    data["antennas"] = antennas
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def save_materials(materials: list[dict[str, Any]], path: Path = MATERIALS_PATH) -> None:
    """Persist the material catalog back to its JSON file (preserves version/meta)."""
    data = _load_json(path)
    data["materials"] = materials
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
