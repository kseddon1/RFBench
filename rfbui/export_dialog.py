# SPDX-License-Identifier: MIT
"""RFBench M4 — export dialog wiring the headless export pipeline (spec §11).

The dialog is a thin PyQt6 shell around :mod:`rfbengine.export` (Agent J's
headless, Qt-free module). It offers:

* **Format** selection: HTML / PDF / CSV / All
* **Scope** selection: Current Floor / All Floors
* **Output directory** picker (QLineEdit + Browse via QFileDialog)
* A **status label** that surfaces errors (including the "WeasyPrint not
  installed" hint) without ever crashing the dialog.

Testability / injection
-----------------------
``ExportDialog(project=...)`` takes the :class:`~rfbengine.floor.ProjectDesign`
directly — there is no hard dependency on ``MainWindow``. The PNG snapshot
pipeline is injected via ``render_pipeline`` (``Callable[[FloorDesign],
bytes | None]``); when omitted, :func:`default_render_pipeline` builds a
hidden :class:`~rfbui.canvas.CanvasView` per floor (offscreen-safe: it only
touches the M2 canvas heatmap path and ``rfbui.render.render_heatmap_png``,
never a window) and computes the signal tensor via
``rfbengine.propagation.compute_signal``.

Blocking vs deferred (K's documented choice)
--------------------------------------------
Export runs **synchronously on the calling thread** (``run_export()`` blocks
until every requested file is written). Rationale:

* The export work is bounded and small: propagation is ≤100 ms per floor at
  the spec §1 envelope for ≤300×300 ft floors, HTML/CSV writes are fast, and
  the only genuinely slow step (WeasyPrint HTML→PDF, typically a few seconds)
  is a one-shot user action, not a repeating UI update.
* Synchronous execution keeps the dialog deterministic and trivially testable
  (no thread lifecycle, no event-loop pumping in tests).
* The unbounded-duration work in this app (the VLM optimization loop) already
  runs on a QThread in :mod:`rfbui.vlm_panel`; if PDF export ever becomes a
  latency complaint, the same worker pattern applies here. Recorded in
  PROJECT_PLAN's decision log by the orchestrator.

The Qt-free engine rule is honored: this module imports PyQt6 (it lives in
``rfbui/``), but never reaches into Qt from the engine, and engine code never
imports this module.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Callable, Optional

from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from rfbengine.floor import FloorDesign, ProjectDesign

__all__ = [
    "ExportDialog",
    "default_render_pipeline",
    "FORMATS",
    "SCOPES",
]

#: Format choices (spec §11 handoff exports).
FORMATS: tuple[str, ...] = ("HTML", "PDF", "CSV", "All")

#: Scope choices (spec §8 Current Floor / All Floors).
SCOPES: tuple[str, ...] = ("Current Floor", "All Floors")


def default_render_pipeline(floor: FloorDesign) -> Optional[bytes]:
    """Build a hidden offscreen-safe PNG snapshot of one floor's heatmap.

    Mirrors the M3 pattern in :mod:`rfbui.render`: a ``CanvasView`` created
    with ``dispatcher=None, undo_stack=None`` renders the tensor into its
    heatmap layer; ``render_heatmap_png`` reads that layer back as PNG bytes.
    Never shows a window, so it is safe under ``QT_QPA_PLATFORM=offscreen``.

    Returns ``None`` on any failure — J's ``build_html_report`` treats a
    ``None`` render as a graceful text-only section, never an error.
    """
    try:
        from rfbengine.propagation import compute_signal
        from rfbui.canvas import CanvasView
        from rfbui.render import render_heatmap_png

        cal = floor.calibration
        cv = CanvasView(dispatcher=None, undo_stack=None)
        cv.resize(max(1, cal.width_px), max(1, cal.height_px))
        cv.set_floor(floor)
        cv.reset_view()
        grid_ft_per_cell = _grid_feet_per_cell()
        tensor = compute_signal(floor, grid_ft_per_cell=grid_ft_per_cell)
        cv.render_heatmap(tensor, min_rssi_dbm=_min_rssi_dbm())
        return render_heatmap_png(cv)
    except Exception:  # noqa: BLE001 — graceful text-only section, never an error
        return None


def _load_config() -> dict:
    """Best-effort config.yaml read (frozen M3 schema); {} on any problem."""
    try:
        from rfbengine.vlm import load_config

        return load_config("config.yaml") or {}
    except Exception:  # noqa: BLE001
        return {}


def _grid_feet_per_cell() -> float:
    return float(_load_config().get("grid", {}).get("feet_per_cell", 1.0))


def _min_rssi_dbm() -> float:
    return float(_load_config().get("metrics", {}).get("min_rssi_dbm", -67.0))


class ExportDialog(QDialog):
    """Format/scope/directory picker + synchronous export runner (spec §11).

    Parameters
    ----------
    project:
        The :class:`ProjectDesign` to export. May be ``None`` at construction
        and set later via :meth:`set_project`.
    render_pipeline:
        Injectable ``Callable[[FloorDesign], bytes | None]`` producing PNG
        snapshot bytes for the HTML report (same pattern as ``VLMFitLoop``'s
        ``render_fn``). ``None`` selects :func:`default_render_pipeline`.
    parent:
        Optional Qt parent widget.
    """

    def __init__(
        self,
        project: Optional[ProjectDesign] = None,
        render_pipeline: Optional[Callable[[FloorDesign], bytes]] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("RFBench — Export")
        self.setObjectName("export_dialog")
        self._project: Optional[ProjectDesign] = project
        self._render_pipeline = render_pipeline

        # ---- format ----
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("Format:"))
        self.format_combo = QComboBox(self)
        self.format_combo.setObjectName("export_format")
        self.format_combo.addItems(list(FORMATS))
        fmt_row.addWidget(self.format_combo)
        fmt_row.addStretch(1)

        # ---- scope ----
        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel("Scope:"))
        self.scope_combo = QComboBox(self)
        self.scope_combo.setObjectName("export_scope")
        self.scope_combo.addItems(list(SCOPES))
        scope_row.addWidget(self.scope_combo)
        scope_row.addStretch(1)

        # ---- output directory ----
        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Output directory:"))
        self.dir_edit = QLineEdit(self)
        self.dir_edit.setObjectName("export_dir")
        self.browse_button = QPushButton("Browse…", self)
        self.browse_button.setObjectName("export_browse")
        self.browse_button.clicked.connect(self._browse)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(self.browse_button)

        # ---- run + status ----
        self.export_button = QPushButton("Export", self)
        self.export_button.setObjectName("export_run")
        self.export_button.clicked.connect(self.run_export)
        self.status_label = QLabel("", self)
        self.status_label.setObjectName("export_status")
        self.status_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addLayout(fmt_row)
        layout.addLayout(scope_row)
        layout.addLayout(dir_row)
        layout.addWidget(self.export_button)
        layout.addWidget(self.status_label)

    # ------------------------------------------------------------------ state

    def set_project(self, project: Optional[ProjectDesign]) -> None:
        self._project = project

    def project(self) -> Optional[ProjectDesign]:
        return self._project

    def current_floor(self) -> Optional[FloorDesign]:
        """Floor targeted by the 'Current Floor' scope (first floor, else None).

        The dialog does not own a floor switcher (that lives in ``MainWindow``);
        it exports the project's first floor as the 'current' one. Callers with
        a richer notion of 'current' can pass a single-floor project instead.
        """
        if self._project is None or not self._project.floors:
            return None
        return self._project.floors[0]

    def set_output_dir(self, path: str) -> None:
        self.dir_edit.setText(path)

    def _browse(self) -> None:
        start = self.dir_edit.text() or os.getcwd()
        path = QFileDialog.getExistingDirectory(self, "Export directory", start)
        if path:
            self.dir_edit.setText(path)

    # ------------------------------------------------------------------ export

    def run_export(self) -> list[str]:
        """Run the export synchronously; return the list of written file paths.

        Never raises: every failure (missing project, missing directory,
        missing WeasyPrint, engine ``ExportError``) is surfaced on the status
        label and the partial result list is returned.
        """
        from rfbengine import export as _export  # J's headless module, runtime import

        self.status_label.setText("")
        project = self._project
        if project is None:
            self._fail("no project loaded")
            return []
        out_dir = self.dir_edit.text().strip()
        if not out_dir:
            self._fail("no output directory selected")
            return []
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as exc:
            self._fail(f"cannot create output directory: {exc}")
            return []

        fmt = self.format_combo.currentText()
        all_floors = self.scope_combo.currentText() == "All Floors"
        scoped = project if all_floors else self._scoped_project(project)
        render_fn = self._render_pipeline or default_render_pipeline
        written: list[str] = []
        errors: list[str] = []

        want_csv = fmt in ("CSV", "All")
        want_html = fmt in ("HTML", "All")
        want_pdf = fmt in ("PDF", "All")

        html_text: Optional[str] = None
        try:
            if want_csv:
                written.extend(self._write_csv(_export, project, scoped, out_dir, all_floors))
            if want_html or want_pdf:
                min_rssi = _min_rssi_dbm()
                html_text = _export.build_html_report(
                    scoped, render_fn=render_fn, min_rssi_dbm=min_rssi
                )
                if want_html:
                    path = os.path.join(out_dir, "rfbench_report.html")
                    with open(path, "w", encoding="utf-8") as fh:
                        fh.write(html_text)
                    written.append(path)
                if want_pdf:
                    if _export.pdf_available():
                        path = os.path.join(out_dir, "rfbench_report.pdf")
                        _export.write_pdf(html_text, path)
                        written.append(path)
                    else:
                        errors.append(
                            "PDF export unavailable: WeasyPrint is not installed "
                            "(pip install weasyprint); HTML report written instead"
                            if want_html
                            else "PDF export unavailable: WeasyPrint is not installed "
                            "(pip install weasyprint)"
                        )
        except _export.ExportError as exc:
            errors.append(str(exc))
        except Exception as exc:  # noqa: BLE001 — surface, never crash the dialog
            errors.append(f"{type(exc).__name__}: {exc}")

        if written and errors:
            self.status_label.setText(
                f"wrote {len(written)} file(s); " + "; ".join(errors)
            )
        elif written:
            self.status_label.setText(
                f"exported {len(written)} file(s) to {out_dir}"
            )
        else:
            self._fail("; ".join(errors) if errors else "export produced no files")
        return written

    # ------------------------------------------------------------------ helpers

    def _write_csv(self, _export, project, scoped, out_dir: str,
                   all_floors: bool) -> list[str]:
        """CSV schedules: all-floors file and/or per-floor file for the scope.

        'All Floors' scope writes ``ap_schedule_all_floors.csv`` (one row per
        AP per floor). 'Current Floor' scope writes that floor's schedule via
        J's ``write_floor_ap_csv``.
        """
        written: list[str] = []
        if all_floors:
            path = os.path.join(out_dir, "ap_schedule_all_floors.csv")
            _export.write_ap_schedule_csv(project, path)
            written.append(path)
        else:
            floor = self.current_floor()
            if floor is None:
                raise _export.ExportError("current-floor scope but project has no floors")
            path = os.path.join(out_dir, f"ap_schedule_{floor.floor_id}.csv")
            _export.write_floor_ap_csv(project, floor.floor_id, path)
            written.append(path)
        return written

    @staticmethod
    def _scoped_project(project: ProjectDesign) -> ProjectDesign:
        """Shallow copy of ``project`` carrying only the current floor.

        Uses ``dataclasses.replace`` so the original project is never mutated
        (spec: exports never mutate the ProjectDesign). Falls back to the full
        project when the floors list is empty or the object is not a dataclass.
        """
        floors = getattr(project, "floors", None)
        if not floors:
            return project
        if dataclasses.is_dataclass(project):
            return dataclasses.replace(project, floors=[floors[0]])
        return project

    def _fail(self, message: str) -> None:
        self.status_label.setText(message)
