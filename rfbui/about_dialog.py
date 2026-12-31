# SPDX-License-Identifier: MIT
"""File ▸ About RFBench… — version, copyright and the MIT license text.

The license text is read from the repository ``LICENSE`` file (the single
source of truth) and the version from the installed ``rfbench`` package
metadata, falling back to ``pyproject.toml``; built-in fallbacks keep the
dialog working if either file is missing (e.g. a frozen/zipped build).
"""

from __future__ import annotations

import os
import re
from typing import Optional

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QFontDatabase, QFontMetrics, QIcon
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from rfbui.toolbar_icons import toolbar_icon
from rfbui.ui_style import PANEL_QSS, button, card, hint

__all__ = ["AboutDialog", "app_version", "license_text", "COPYRIGHT"]

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LICENSE_PATH = os.path.join(_REPO_ROOT, "LICENSE")
_PYPROJECT_PATH = os.path.join(_REPO_ROOT, "pyproject.toml")

COPYRIGHT = "Copyright © 2026 Kirk Seddon"
_DESCRIPTION = "Wireless design workbench: indoor predictive RF survey and design tool."

_FALLBACK_LICENSE = """MIT License

Copyright (c) 2026 Kirk Seddon

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def app_version() -> str:
    """Installed package version, else pyproject.toml's, else "unknown"."""
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("rfbench")
        except PackageNotFoundError:
            pass
    except ImportError:  # pragma: no cover - stdlib always has it on 3.8+
        pass
    try:
        with open(_PYPROJECT_PATH, "r", encoding="utf-8") as fh:
            m = re.search(r'^version\s*=\s*"([^"]+)"', fh.read(), re.MULTILINE)
        if m:
            return m.group(1)
    except OSError:
        pass
    return "unknown"


def license_text(path: Optional[str] = None) -> str:
    """The MIT license text from ``LICENSE`` (fallback: built-in copy)."""
    try:
        with open(path or _LICENSE_PATH, "r", encoding="utf-8") as fh:
            text = fh.read().strip()
        if text:
            return text
    except OSError:
        pass
    return _FALLBACK_LICENSE.strip()


class AboutDialog(QDialog):
    """Modal About box: app name, version, copyright, MIT license text."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("about_dialog")
        self.setWindowTitle("About RFBench")
        self.setModal(True)
        self.setStyleSheet(PANEL_QSS + """
            QDialog#about_dialog { background: #f8fafc; }
            QLabel#about_icon_tile { background: #ccfbf1; border-radius: 12px; }
            QLabel#about_title { color: #0f172a; font-size: 16pt; font-weight: 700; }
            QPlainTextEdit#about_license {
                background: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px;
                color: #334155;
            }
        """)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 14, 16, 14)
        outer.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(12)
        tile = QLabel(self)
        tile.setObjectName("about_icon_tile")
        tile.setFixedSize(52, 52)
        tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tile.setPixmap(toolbar_icon("ap_place").pixmap(
            QSize(32, 32), QIcon.Mode.Normal, QIcon.State.On))
        head.addWidget(tile, 0, Qt.AlignmentFlag.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(2)
        title = QLabel("RFBench", self)
        title.setObjectName("about_title")
        text.addWidget(title)
        self.version_label = hint(f"Version {app_version()}", self)
        self.version_label.setObjectName("about_version")
        text.addWidget(self.version_label)
        text.addWidget(hint(_DESCRIPTION, self))
        head.addLayout(text, 1)
        outer.addLayout(head)

        info = card(self)
        iv = QVBoxLayout(info)
        iv.setContentsMargins(12, 10, 12, 12)
        iv.setSpacing(6)
        self.copyright_label = QLabel(COPYRIGHT, info)
        self.copyright_label.setObjectName("about_copyright")
        self.copyright_label.setStyleSheet("color: #0f172a; font-weight: 600;")
        iv.addWidget(self.copyright_label)
        iv.addWidget(hint("Released under the MIT License:", info))
        self.license_view = QPlainTextEdit(info)
        self.license_view.setObjectName("about_license")
        self.license_view.setReadOnly(True)
        self.license_view.setPlainText(license_text())
        # The license is already wrapped at 80 columns: show it line-for-line
        # (soft-wrapping on top of that leaves orphaned words).
        self.license_view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        mono = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        mono.setPointSizeF(8.5)
        self.license_view.setFont(mono)
        fm = QFontMetrics(mono)
        self.license_view.setMinimumWidth(fm.horizontalAdvance("0" * 80) + 34)
        self.license_view.setMinimumHeight(260)
        iv.addWidget(self.license_view)
        outer.addWidget(info, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close = button("Close", "primary", self)
        close.setDefault(True)
        close.clicked.connect(self.accept)
        footer.addWidget(close)
        outer.addLayout(footer)
        self.resize(self.sizeHint().width(), 540)
