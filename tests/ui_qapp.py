# SPDX-License-Identifier: MIT
"""Shared UI test bootstrap for RFBench (orchestrator-owned; do not edit from
UI test files — ask the orchestrator if this needs to change).

Provides a single session-scoped QApplication on the offscreen platform, so
every tests/test_ui_*.py in the process shares one app instance. Import the
fixture into a test module with:

    from tests.ui_qapp import qapp

Interactive (non-test) runs must NOT use this module; they rely on WSLg with
DISPLAY=:0 (spec §17).
"""
import os

# Must be set before QApplication is constructed. offscreen = no display needed.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    """One QApplication per test process (PyQt6 allows only one)."""
    app = QApplication.instance() or QApplication([])
    yield app