# SPDX-License-Identifier: MIT
"""rfbui/export_dialog.py tests (RFBench M4, Agent K): export dialog wiring.

IMPORT DISCIPLINE: this module must NOT import PyQt6 (or rfbui.export_dialog /
rfbui.canvas / tests.ui_qapp) at module level. pytest imports every test
module during COLLECTION, and engine tests in the same process assert
``"PyQt6" not in sys.modules``; a collection-time Qt import would poison them.
Qt symbols are bound lazily by the autouse ``_qt`` fixture at test RUN time
(same pattern as tests/test_ui_render.py).

``rfbengine.export`` (Agent J) is imported at test RUN time too, so a missing
or mid-flight J module cannot break collection of the whole suite.

Export runs synchronously on the calling thread — K's documented blocking
choice (see rfbui/export_dialog.py module docstring); no event-loop pumping
is needed or performed by these tests beyond QApplication.processEvents where
the canvas paint path requires it.
"""

import csv
import os

import pytest

# Qt-dependent names, bound at test RUN time (see module docstring).
ExportDialog = None
FORMATS = None
SCOPES = None


@pytest.fixture(autouse=True)
def _qt():
    """Bind Qt + rfbui.export_dialog names into this module at runtime."""
    global ExportDialog, FORMATS, SCOPES
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.export_dialog import FORMATS as _F, SCOPES as _S
    from rfbui.export_dialog import ExportDialog as _ED

    app = _QA.instance() or _QA([])
    ExportDialog, FORMATS, SCOPES = _ED, _F, _S
    yield


# --------------------------------------------------------------------- fakes


def make_floor(floor_id: str, n_aps: int = 2, make_ap=None) -> object:
    """A minimal valid FloorDesign; APs come from conftest's make_ap fixture."""
    from rfbengine.floor import APRecord, BandConfig, Calibration, FloorDesign, VALID_BANDS, ViewState

    aps = []
    for i in range(n_aps):
        if make_ap is not None:
            aps.append(make_ap(ap_id=f"{floor_id}-ap{i}", x_ft=10.0 + 10.0 * i,
                               y_ft=10.0))
        else:  # pragma: no cover - fallback keeps the helper standalone
            aps.append(APRecord(
                id=f"{floor_id}-ap{i}", name=f"AP {i}", enabled=True,
                x_ft=10.0 + 10.0 * i, y_ft=10.0, mounting_height_ft=9.0,
                rotation_deg=0.0, pattern_plane="azimuth",
                bands={b: BandConfig(enabled=(b == "5"),
                                     antenna_id=("omni_dipole_2dbi" if b == "5" else ""),
                                     channel=(36 if b == "5" else (1 if b == "2.4" else 5)),
                                     width_mhz=20) for b in VALID_BANDS},
                tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
                est_phy_mbps=0.0, channel_source="manual",
            ))
    return FloorDesign(
        floor_id=floor_id,
        name=f"Floor {floor_id}",
        calibration=Calibration(width_px=400, height_px=300,
                                feet_per_pixel=0.25,
                                image_sha256="a" * 64),
        aps=aps,
        view_state=ViewState(),
        default_ceiling_height_ft=10.0,
    )


def make_project(site_name: str = "Export Test Site", n_floors: int = 2,
                 aps_per_floor: int = 2, make_ap=None) -> object:
    from rfbengine.floor import ProjectDesign

    floors = [
        make_floor(f"floor_{i + 1}", n_aps=aps_per_floor, make_ap=make_ap)
        for i in range(n_floors)
    ]
    return ProjectDesign(
        schema_version="1.3",
        site_name=site_name,
        created_at="2026-12-26T00:00:00",
        floors=floors,
    )


def no_render(floor):  # injected render pipeline: text-only HTML, fast + hermetic
    return None


def png_render(floor):  # injected render pipeline: a tiny real PNG per floor
    from PyQt6.QtGui import QImage
    from rfbui.render import image_to_png_bytes

    img = QImage(8, 8, QImage.Format.Format_ARGB32)
    img.fill(0xFF3366CC)
    return image_to_png_bytes(img)


def pdf_available() -> bool:
    from rfbengine import export as j_export

    return j_export.pdf_available()


def read_csv_rows(path: str) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


# ------------------------------------------------------------------- contract


def test_dialog_constructs_with_fake_project():
    """Dialog builds with an injected ProjectDesign; no MainWindow needed."""
    project = make_project()
    dlg = ExportDialog(project=project, render_pipeline=no_render)
    assert dlg.project() is project
    assert dlg.format_combo.count() == len(FORMATS)
    assert dlg.scope_combo.count() == len(SCOPES)
    assert [dlg.format_combo.itemText(i) for i in
            range(dlg.format_combo.count())] == list(FORMATS)
    assert dlg.current_floor() is project.floors[0]


def test_run_export_without_project_reports_on_status_label():
    dlg = ExportDialog(project=None, render_pipeline=no_render)
    written = dlg.run_export()
    assert written == []
    assert dlg.status_label.text()  # error surfaced, dialog did not crash


def test_run_export_without_output_dir_reports_on_status_label(tmp_path):
    project = make_project()
    dlg = ExportDialog(project=project, render_pipeline=no_render)
    written = dlg.run_export()  # dir_edit is empty
    assert written == []
    assert dlg.status_label.text()


# ------------------------------------------------------- real file production


def test_export_all_formats_writes_html_csv_pdf(tmp_path, make_ap):
    """Format=All, scope=All Floors -> HTML (site name), CSV (both power
    columns), PDF (%PDF magic) land as real files in the output dir."""
    project = make_project(site_name="Site Alpha", n_floors=2,
                          aps_per_floor=2, make_ap=make_ap)
    dlg = ExportDialog(project=project, render_pipeline=no_render)
    dlg.format_combo.setCurrentText("All")
    dlg.scope_combo.setCurrentText("All Floors")
    dlg.set_output_dir(str(tmp_path))
    written = dlg.run_export()

    html_path = tmp_path / "rfbench_report.html"
    csv_path = tmp_path / "ap_schedule_all_floors.csv"
    assert str(html_path) in written and str(csv_path) in written

    # HTML contains the site name (spec §11 roll-up).
    html = html_path.read_text(encoding="utf-8")
    assert "Site Alpha" in html

    # CSV carries BOTH tx_power_dbm and tx_power_w columns. Per-band model
    # (spec §4): one row per enabled (AP, band) radio. The conftest make_ap
    # fixture enables all 3 bands, so 2 floors x 2 APs x 3 bands = 12 rows.
    rows = read_csv_rows(str(csv_path))
    header = rows[0]
    assert "tx_power_dbm" in header and "tx_power_w" in header
    assert len(rows) - 1 == 12

    # PDF: %PDF magic when WeasyPrint is present; skip-with-reason otherwise.
    pdf_path = tmp_path / "rfbench_report.pdf"
    if pdf_available():
        assert str(pdf_path) in written
        assert pdf_path.exists()
        assert pdf_path.read_bytes()[:5] == b"%PDF-"
    else:
        pytest.skip("weasyprint not installed; PDF magic check skipped")


def test_export_html_with_render_pipeline_still_writes(tmp_path, make_ap):
    """A render pipeline returning PNG bytes does not break the HTML export
    (J embeds data-URI snapshots when given bytes)."""
    project = make_project(site_name="Site Beta", n_floors=1,
                          aps_per_floor=1, make_ap=make_ap)
    dlg = ExportDialog(project=project, render_pipeline=png_render)
    dlg.format_combo.setCurrentText("HTML")
    dlg.scope_combo.setCurrentText("All Floors")
    dlg.set_output_dir(str(tmp_path))
    written = dlg.run_export()
    html_path = tmp_path / "rfbench_report.html"
    assert str(html_path) in written
    assert "Site Beta" in html_path.read_text(encoding="utf-8")


def test_export_csv_scope_row_counts(tmp_path, make_ap):
    """Scope decides CSV shape: All Floors = every AP of every floor;
    Current Floor = only the current floor's APs."""
    project = make_project(site_name="Scope Site", n_floors=2,
                          aps_per_floor=2, make_ap=make_ap)

    # All floors: 2 floors x 2 APs x 3 bands (per-band model) = 12 rows.
    dlg = ExportDialog(project=project, render_pipeline=no_render)
    dlg.format_combo.setCurrentText("CSV")
    dlg.scope_combo.setCurrentText("All Floors")
    dlg.set_output_dir(str(tmp_path / "all"))
    written = dlg.run_export()
    assert str(tmp_path / "all" / "ap_schedule_all_floors.csv") in written
    rows = read_csv_rows(str(tmp_path / "all" / "ap_schedule_all_floors.csv"))
    assert len(rows) - 1 == 12

    # Current floor: only floor_1's 2 APs x 3 bands (per-band model) = 6 rows.
    dlg2 = ExportDialog(project=project, render_pipeline=no_render)
    dlg2.format_combo.setCurrentText("CSV")
    dlg2.scope_combo.setCurrentText("Current Floor")
    dlg2.set_output_dir(str(tmp_path / "cur"))
    written2 = dlg2.run_export()
    cur_path = tmp_path / "cur" / f"ap_schedule_{project.floors[0].floor_id}.csv"
    assert str(cur_path) in written2
    rows2 = read_csv_rows(str(cur_path))
    assert len(rows2) - 1 == 6


def test_export_does_not_mutate_project(tmp_path, make_ap):
    """Exports never mutate the ProjectDesign (spec §11)."""
    project = make_project(site_name="Immutable Site", n_floors=2,
                          aps_per_floor=2, make_ap=make_ap)
    before = [(f.floor_id, len(f.aps)) for f in project.floors]
    dlg = ExportDialog(project=project, render_pipeline=no_render)
    dlg.format_combo.setCurrentText("All")
    dlg.scope_combo.setCurrentText("Current Floor")
    dlg.set_output_dir(str(tmp_path))
    dlg.run_export()
    after = [(f.floor_id, len(f.aps)) for f in project.floors]
    assert before == after


# ------------------------------------------------- graceful PDF-missing path


def test_pdf_missing_is_reported_gracefully(tmp_path, monkeypatch, make_ap):
    """monkeypatch J's pdf_available -> False: the dialog reports the missing
    WeasyPrint dependency on its status label without crashing, and writes no
    PDF."""
    from rfbengine import export as j_export

    monkeypatch.setattr(j_export, "pdf_available", lambda: False)
    project = make_project(site_name="Site Gamma", n_floors=1,
                          aps_per_floor=1, make_ap=make_ap)
    dlg = ExportDialog(project=project, render_pipeline=no_render)
    dlg.format_combo.setCurrentText("PDF")
    dlg.scope_combo.setCurrentText("All Floors")
    dlg.set_output_dir(str(tmp_path))
    written = dlg.run_export()  # must not raise

    assert not (tmp_path / "rfbench_report.pdf").exists()
    assert written == [] or not any(
        str(w).endswith(".pdf") for w in written
    )
    assert "weasyprint" in dlg.status_label.text().lower()


def test_pdf_missing_with_all_format_still_writes_html_and_csv(
        tmp_path, monkeypatch, make_ap):
    """Format=All with WeasyPrint absent: HTML + CSV still land, status says
    why PDF is missing."""
    from rfbengine import export as j_export

    monkeypatch.setattr(j_export, "pdf_available", lambda: False)
    project = make_project(site_name="Site Delta", n_floors=1,
                          aps_per_floor=2, make_ap=make_ap)
    dlg = ExportDialog(project=project, render_pipeline=no_render)
    dlg.format_combo.setCurrentText("All")
    dlg.scope_combo.setCurrentText("All Floors")
    dlg.set_output_dir(str(tmp_path))
    written = dlg.run_export()  # must not raise

    assert (tmp_path / "rfbench_report.html").exists()
    assert (tmp_path / "ap_schedule_all_floors.csv").exists()
    assert not (tmp_path / "rfbench_report.pdf").exists()
    assert "weasyprint" in dlg.status_label.text().lower()


# ------------------------------------------------ default render pipeline path


def test_default_render_pipeline_produces_png_bytes_offscreen():
    """The dialog's default render pipeline (hidden CanvasView per floor)
    yields real PNG bytes under QT_QPA_PLATFORM=offscreen."""
    from rfbui.export_dialog import default_render_pipeline

    floor = make_floor("floor_1", n_aps=1)
    data = default_render_pipeline(floor)
    assert isinstance(data, bytes)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_export_all_with_default_render_pipeline_writes_real_files(
        tmp_path, make_ap):
    """End-to-end with the DEFAULT pipeline (no injection): hidden canvas
    heatmap PNGs flow into J's HTML report."""
    project = make_project(site_name="Site Epsilon", n_floors=1,
                          aps_per_floor=2, make_ap=make_ap)
    dlg = ExportDialog(project=project)  # default render pipeline
    dlg.format_combo.setCurrentText("All")
    dlg.scope_combo.setCurrentText("All Floors")
    dlg.set_output_dir(str(tmp_path))
    written = dlg.run_export()

    assert (tmp_path / "rfbench_report.html").exists()
    assert (tmp_path / "ap_schedule_all_floors.csv").exists()
    html = (tmp_path / "rfbench_report.html").read_text(encoding="utf-8")
    assert "Site Epsilon" in html
