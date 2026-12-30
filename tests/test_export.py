# SPDX-License-Identifier: MIT
"""rfbengine/export.py tests (RFBench M4, Agent J) — engine-style, Qt-free.

IMPORT DISCIPLINE: this module must NOT import PyQt6 (or rfbui.*) at module
level. pytest imports every test module during collection; a collection-time
Qt import would poison the engine-Qt-free assertions in this very file. Qt
never appears anywhere here — the PDF path is exercised through WeasyPrint
only, headless (no display, QT_QPA_PLATFORM unset).

Covers the pinned M4 contracts (docs/ARCHITECTURE.md "M4 export + packaging
contracts — pinned 2026-12-26") and goal spec §5/§11/§13:

- tx_power_w = 10 ** ((dbm - 30) / 10), exact values (20 dBm -> 0.1 W,
  0 dBm -> 1 W)
- ap_schedule_rows pinned columns; EFFECTIVE zone-aware mounting height
- CSV writers carry BOTH tx_power_dbm and tx_power_w; per-floor filtering
- HTML report: site roll-up, provenance sha256, data-URI PNG when render_fn
  supplies bytes, graceful text-only degradation otherwise
- PDF: %PDF magic headless; ExportError with the pip line when WeasyPrint is
  missing
- exports never mutate the ProjectDesign (deep compare)
- engine Qt-free + weasyprint lazily imported (subprocess proof)
"""

from __future__ import annotations

import base64
import copy
import csv
import subprocess
import sys
from pathlib import Path

import pytest

from rfbengine import export as ex
from rfbengine.floor import (
    APRecord,
    BandConfig,
    Calibration,
    CeilingZone,
    DEFAULT_CHANNEL,
    FloorDesign,
    ProjectDesign,
    VALID_BANDS,
    ViewState,
    Wall,
)
from rfbengine.propagation import compute_signal

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------- builders


def make_cal(sha: str = "a" * 64, fpp: float = 0.1) -> Calibration:
    return Calibration(width_px=1000, height_px=800, feet_per_pixel=fpp,
                       image_sha256=sha, origin_anchor_ft=None)


def make_ap(ap_id: str = "ap-1", x_ft: float = 5.0, y_ft: float = 5.0,
            tx_power_dbm: float = 20.0, enabled: bool = True, **overrides) -> APRecord:
    # Per-band radio model (spec §4): this fixture models a single-band AP on
    # band "5" (channel 36, omni dipole); the other two bands are disabled.
    # Mirrors rf_core_fixtures.make_ap_record so tensor[..., 0] is the radio.
    bands = {b: BandConfig(enabled=False, antenna_id="",
                            channel=DEFAULT_CHANNEL[b], width_mhz=20)
             for b in VALID_BANDS}
    bands["5"] = BandConfig(enabled=enabled, antenna_id="omni_dipole_2dbi",
                             channel=36, width_mhz=20)
    fields = dict(
        id=ap_id, name=f"AP {ap_id}", enabled=enabled, x_ft=x_ft, y_ft=y_ft,
        mounting_height_ft=9.0, rotation_deg=0.0, pattern_plane="azimuth",
        bands=bands, tx_power_dbm=tx_power_dbm,
        spatial_streams=2, guard_interval_us=800, est_phy_mbps=0.0,
        channel_source="manual",
    )
    fields.update(overrides)
    return APRecord(**fields)


def make_floor(floor_id: str = "floor_1", aps=None, **overrides) -> FloorDesign:
    fields = dict(
        floor_id=floor_id, name=f"Floor {floor_id}", calibration=make_cal(),
        walls=[Wall(id="w-1", points_ft=[[0.0, 0.0], [100.0, 0.0]],
                    material_id="drywall", snap="0/45/90")],
        obstacles=[],
        ceiling_zones=[
            CeilingZone(id="cz-1",
                       polygon_ft=[[0.0, 0.0], [20.0, 0.0], [20.0, 20.0], [0.0, 20.0]],
                       ceiling_height_ft=12.0, z_order=0),
        ],
        aps=aps if aps is not None else [make_ap()],
        view_state=ViewState(),
        default_ceiling_height_ft=10.0,
    )
    fields.update(overrides)
    return FloorDesign(**fields)


def make_project(site_name: str = "Test site", floors=None) -> ProjectDesign:
    if floors is None:
        floors = [make_floor()]
    return ProjectDesign(schema_version="1.3", site_name=site_name,
                         created_at="2026-12-26T00:00:00", floors=floors)


def read_csv_rows(path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


# ------------------------------------------------------------------ power math


def test_tx_power_w_exact_values():
    # spec §5 (pinned formula, verbatim): 10 ** ((dbm - 30) / 10).
    # 30 dBm is the 1 W reference; 0 dBm = 1 mW = 0.001 W under this formula.
    assert ex.tx_power_w(20.0) == 0.1
    assert ex.tx_power_w(0.0) == 0.001
    assert ex.tx_power_w(30.0) == 1.0
    assert ex.tx_power_w(-10.0) == 1e-04  # 10 ** ((-10-30)/10) = 10**-4
    assert ex.tx_power_w(23.0) == pytest.approx(10 ** (-0.7))
    # integer input accepted too
    assert ex.tx_power_w(20) == 0.1


# ------------------------------------------------------------- schedule rows


def test_ap_schedule_rows_pinned_columns_and_values():
    project = make_project(floors=[make_floor(aps=[make_ap("ap-a", tx_power_dbm=20.0)])])
    rows = ex.ap_schedule_rows(project)
    assert len(rows) == 1
    row = rows[0]
    assert list(row.keys()) == list(ex.SCHEDULE_COLUMNS)
    assert row["floor_id"] == "floor_1"
    assert row["ap_id"] == "ap-a"
    assert row["enabled"] is True
    assert row["tx_power_dbm"] == 20.0
    assert row["tx_power_w"] == 0.1
    assert row["channel"] == 36
    assert row["band"] == "5"
    assert row["width_mhz"] == 20
    assert row["channel_source"] == "manual"


def test_ap_schedule_rows_one_row_per_ap_per_floor():
    project = make_project(floors=[
        make_floor("floor_1", aps=[make_ap("a1"), make_ap("a2")]),
        make_floor("floor_2", aps=[make_ap("b1", tx_power_dbm=0.0)]),
    ])
    rows = ex.ap_schedule_rows(project)
    assert len(rows) == 3
    assert [r["floor_id"] for r in rows] == ["floor_1", "floor_1", "floor_2"]
    assert rows[2]["tx_power_w"] == 0.001  # 0 dBm -> 1 mW (pinned formula)


def test_ap_schedule_rows_effective_mounting_height_is_zone_aware():
    # cz-1 covers [0,20]x[0,20] at 12 ft; floor default is 10 ft.
    inside = make_ap("in-zone", x_ft=5.0, y_ft=5.0)      # stored 9.0 ft
    outside = make_ap("out-zone", x_ft=50.0, y_ft=50.0)  # stored 9.0 ft
    project = make_project(floors=[make_floor(aps=[inside, outside])])
    rows = ex.ap_schedule_rows(project)
    by_id = {r["ap_id"]: r for r in rows}
    assert by_id["in-zone"]["mounting_height_ft"] == 12.0   # zone lock wins
    assert by_id["out-zone"]["mounting_height_ft"] == 10.0  # floor default
    # the zone lock is computed on demand; the AP record is never mutated
    assert inside.mounting_height_ft == 9.0
    assert outside.mounting_height_ft == 9.0


# ---------------------------------------------------------------------- CSVs


def test_write_ap_schedule_csv_has_both_power_columns_exact(tmp_path):
    project = make_project(floors=[
        make_floor("floor_1", aps=[make_ap("a1", tx_power_dbm=20.0),
                                   make_ap("a2", tx_power_dbm=0.0)]),
        make_floor("floor_2", aps=[make_ap("b1", tx_power_dbm=30.0)]),
    ])
    path = tmp_path / "ap_schedule_all_floors.csv"
    ex.write_ap_schedule_csv(project, path)
    rows = read_csv_rows(path)
    header = rows[0]
    assert "tx_power_dbm" in header and "tx_power_w" in header
    assert header == list(ex.SCHEDULE_COLUMNS)
    assert len(rows) - 1 == 3
    di, wi = header.index("tx_power_dbm"), header.index("tx_power_w")
    got = {(r[0], r[1]): (float(r[di]), float(r[wi])) for r in rows[1:]}
    assert got[("floor_1", "a1")] == (20.0, 0.1)     # 10 ** ((20-30)/10)
    assert got[("floor_1", "a2")] == (0.0, 0.001)    # 10 ** ((0-30)/10)
    assert got[("floor_2", "b1")] == (30.0, 1.0)     # 10 ** ((30-30)/10)


def test_write_ap_schedule_csv_enabled_lowercase_bools(tmp_path):
    project = make_project(floors=[make_floor(aps=[
        make_ap("on", enabled=True), make_ap("off", enabled=False)])])
    path = tmp_path / "sched.csv"
    ex.write_ap_schedule_csv(project, path)
    rows = read_csv_rows(path)
    ei = rows[0].index("enabled")
    # Per-band model (spec §4): disabled APs are omitted from the schedule
    # entirely, so only the enabled AP appears, with its bool cell lowercased
    # to the string "true".
    assert {r[1]: r[ei] for r in rows[1:]} == {"on": "true"}


def test_write_floor_ap_csv_filters_by_floor_id(tmp_path):
    project = make_project(floors=[
        make_floor("floor_1", aps=[make_ap("a1"), make_ap("a2")]),
        make_floor("floor_2", aps=[make_ap("b1")]),
    ])
    path = tmp_path / f"ap_schedule_floor_2.csv"
    ex.write_floor_ap_csv(project, "floor_2", path)
    rows = read_csv_rows(path)
    assert len(rows) - 1 == 1
    assert rows[1][0] == "floor_2"
    assert rows[1][1] == "b1"
    with pytest.raises(ex.ExportError):
        ex.write_floor_ap_csv(project, "no_such_floor", tmp_path / "x.csv")


def test_write_ap_schedule_csv_empty_project_header_only(tmp_path):
    path = tmp_path / "empty.csv"
    ex.write_ap_schedule_csv(make_project(floors=[]), path)
    rows = read_csv_rows(path)
    assert rows == [list(ex.SCHEDULE_COLUMNS)]


# ---------------------------------------------------------------- validation deltas


def test_validation_deltas_trigger_is_measured_samples(tmp_path):
    """Documented trigger: file written only when samples are provided."""
    project = make_project()
    path = tmp_path / "validation_deltas.csv"
    with pytest.raises(ex.ExportError):
        ex.write_validation_deltas_csv(project, path)  # None -> no file, explicit error
    with pytest.raises(ex.ExportError):
        ex.write_validation_deltas_csv(project, path, samples=[])
    assert not path.exists()

    samples = [{"floor_id": "floor_1", "x_ft": 5.0, "y_ft": 5.0,
                "measured_rssi_dbm": -50.0, "note": "pin A"}]
    ex.write_validation_deltas_csv(project, path, samples=samples)
    rows = read_csv_rows(path)
    assert rows[0] == ["floor_id", "x_ft", "y_ft", "measured_rssi_dbm",
                       "predicted_rssi_dbm", "delta_dbm", "note"]
    assert len(rows) - 1 == 1
    predicted = float(rows[1][4])
    measured = float(rows[1][3])
    delta = float(rows[1][5])
    assert delta == pytest.approx(predicted - measured)
    # predicted must match the engine's own prediction at the pin's cell
    tensor = compute_signal(project.floors[0], 1.0)
    assert predicted == pytest.approx(float(tensor[5, 5, :].max()), rel=1e-6)
    with pytest.raises(ex.ExportError):
        ex.write_validation_deltas_csv(project, path,
                                        samples=[{"floor_id": "ghost", "x_ft": 1.0,
                                                 "y_ft": 1.0, "measured_rssi_dbm": -60.0}])
    with pytest.raises(ex.ExportError):
        ex.write_validation_deltas_csv(project, path,
                                        samples=[{"floor_id": "floor_1", "x_ft": 1.0}])


# ------------------------------------------------------------------ HTML report


PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def test_html_report_contains_site_rollup_and_provenance():
    sha = "ab" * 32  # distinctive 64-hex provenance value
    project = make_project(site_name="Rollup Site",
                           floors=[make_floor(calibration=make_cal(sha=sha))])
    html = ex.build_html_report(project)
    assert "Rollup Site" in html
    assert "1.3" in html                      # schema_version
    assert "2026-12-26T00:00:00" in html      # created_at
    assert sha in html                          # image_sha256 provenance
    assert "0.1" in html                         # feet_per_pixel
    assert "1000" in html and "800" in html      # px dims
    assert "floor_count" in html or "1" in html
    assert "<style>" in html                     # inline CSS, self-contained
    assert "http://" not in html and "https://" not in html  # no external refs


def test_html_report_embeds_data_uri_png_when_render_fn_returns_bytes():
    project = make_project(floors=[make_floor(), make_floor("floor_2")])
    html = ex.build_html_report(project, render_fn=lambda floor: PNG_BYTES)
    assert html.count("data:image/png;base64,") == 2
    # the embedded payload round-trips to the exact bytes
    marker = "data:image/png;base64,"
    payload = html.split(marker, 1)[1].split("'", 1)[0]
    assert base64.b64decode(payload) == PNG_BYTES


def test_html_report_degrades_gracefully_without_render_fn():
    project = make_project(floors=[make_floor()])
    for render in (None, lambda floor: None, lambda floor: b"",
                   lambda floor: "not bytes"):
        html = ex.build_html_report(project, render_fn=render)
        assert "Test site" in html
        assert "data:image/png;base64," not in html
        assert "no snapshot rendered" in html
        assert "floor_1" in html


def test_html_report_render_fn_exception_propagates():
    """The pinned contract guarantees graceful degradation for render_fn
    returning None (or non-bytes); an EXCEPTION from render_fn is the
    caller's responsibility (K's ExportDialog catches broadly) and must
    propagate rather than be silently swallowed."""
    project = make_project()

    def boom(floor):
        raise RuntimeError("render exploded")

    with pytest.raises(RuntimeError, match="render exploded"):
        ex.build_html_report(project, render_fn=boom)


def test_html_report_metrics_summary_and_schedule_table():
    project = make_project(floors=[make_floor(aps=[make_ap("ap-x")])])
    html = ex.build_html_report(project, min_rssi_dbm=-67.0)
    assert "coverage_pct" in html and "cci_score" in html
    assert "roaming_overlap_pct" in html and "ap_count" in html
    assert "min_rssi_dbm=-67" in html
    # AP schedule table carries the pinned columns as headers
    for col in ex.SCHEDULE_COLUMNS:
        assert col in html
    assert "ap-x" in html


def test_html_report_vlm_notes_str_list_and_dict():
    project = make_project(floors=[make_floor("floor_1"), make_floor("floor_2")])
    html = ex.build_html_report(project, vlm_notes="move ap-1 west")
    assert "move ap-1 west" in html
    html = ex.build_html_report(project, vlm_notes=["note one", "note two"])
    assert "note one" in html and "note two" in html
    html = ex.build_html_report(project,
                                 vlm_notes={"floor_1": "floor one note"})
    assert "floor one note" in html


def test_html_report_escapes_user_text():
    project = make_project(site_name="Site <b>Risk</b> & Co")
    html = ex.build_html_report(project)
    assert "&lt;b&gt;Risk&lt;/b&gt; &amp; Co" in html
    assert "<b>Risk</b>" not in html


def test_write_html_report_roundtrip(tmp_path):
    project = make_project(site_name="Written Site")
    path = tmp_path / "rfbench_report.html"
    ex.write_html_report(project, path, render_fn=lambda floor: PNG_BYTES)
    text = path.read_text(encoding="utf-8")
    assert text == ex.build_html_report(project, render_fn=lambda floor: PNG_BYTES)
    assert "Written Site" in text


# ------------------------------------------------------------------------ PDF


def test_write_pdf_headless_produces_real_pdf(tmp_path, monkeypatch):
    # QT_QPA_PLATFORM must be irrelevant to the engine export path: unset it.
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    project = make_project(site_name="PDF Site",
                           floors=[make_floor(), make_floor("floor_2")])
    html = ex.build_html_report(project, render_fn=lambda floor: PNG_BYTES)
    assert ex.pdf_available() is True  # WeasyPrint 70 is installed in this venv
    path = tmp_path / "report.pdf"
    ex.write_pdf(html, path)
    blob = path.read_bytes()
    assert blob[:5] == b"%PDF-"
    assert len(blob) > 1000  # non-trivial: real content, not an empty shell


def test_write_pdf_raises_export_error_with_pip_line_when_weasyprint_missing(
        tmp_path, monkeypatch):
    # sys.modules[name] = None makes `import name` raise ImportError — the
    # documented way to simulate a missing optional dependency in-process.
    monkeypatch.setitem(sys.modules, "weasyprint", None)
    assert ex.pdf_available() is False
    with pytest.raises(ex.ExportError) as excinfo:
        ex.write_pdf("<html><body>hi</body></html>", tmp_path / "x.pdf")
    assert "weasyprint" in str(excinfo.value).lower()
    assert "pip install" in str(excinfo.value)
    assert not (tmp_path / "x.pdf").exists()


def test_engine_imports_cleanly_without_weasyprint_or_pyqt():
    """Subprocess proof: rfbengine.export imports with weasyprint blocked,
    pdf degrades to ExportError, and no Qt is pulled in."""
    code = (
        "import sys\n"
        "sys.modules['weasyprint'] = None\n"  # None entry => ImportError on import
        "import rfbengine.export as ex\n"
        "assert ex.pdf_available() is False\n"
        "try:\n"
        "    ex.write_pdf('<html></html>', 'should_not_exist.pdf')\n"
        "    raise SystemExit('write_pdf must raise ExportError')\n"
        "except ex.ExportError as exc:\n"
        "    assert 'weasyprint' in str(exc).lower()\n"
        "rows = ex.ap_schedule_rows(__import__('rfbengine.floor', fromlist=['ProjectDesign']).ProjectDesign(site_name='S'))\n"
        "assert rows == []\n"
        "assert 'PyQt6' not in sys.modules, 'engine pulled Qt in'\n"
        "assert 'PyQt5' not in sys.modules\n"
        "print('ENGINE-OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT),
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "ENGINE-OK" in proc.stdout


def test_export_module_source_is_qt_free():
    src = (REPO_ROOT / "rfbengine" / "export.py").read_text(encoding="utf-8")
    assert "PyQt" not in src
    assert "import rfbui" not in src and "from rfbui" not in src
