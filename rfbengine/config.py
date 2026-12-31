# SPDX-License-Identifier: MIT
"""``config.yaml`` loader (headless; PyYAML only).

Shared by the app shell (placed-AP defaults), the export dialog (grid
settings) and the algorithmic optimizer (``algo_optimizer:`` section).
"""

from __future__ import annotations

from typing import Any

import yaml

__all__ = ["load_config"]


def load_config(path: Any) -> dict:
    """Load config.yaml via ``yaml.safe_load``; returns ``{}`` when empty.

    Raises ``FileNotFoundError`` for a missing path (caller's problem to catch).
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}
