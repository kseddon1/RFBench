# SPDX-License-Identifier: MIT
"""RFBench M4 — handoff exports: HTML report, CSV schedules, PDF. Headless, Qt-free.

Contracts pinned in docs/ARCHITECTURE.md ("M4 export + packaging contracts —
pinned 2026-12-26") and goal spec §5 / §11 / §13:

- :func:`tx_power_w` implements spec §5 exactly:
  ``10 ** ((tx_power_dbm - 30) / 10)``.
- :func:`ap_schedule_rows` emits ONE row per enabled (AP, band) radio per floor
  with the pinned column order (:data:`SCHEDULE_COLUMNS`). Disabled bands and
  disabled APs are omitted. ``mounting_height_ft`` is the
  EFFECTIVE zone-aware height via ``rfbengine.floor.effective_mounting_height``
  (the zone lock is computed on demand and NEVER written back into the AP
  record — spec §6).
- The CSV writers (:func:`write_ap_schedule_csv`,
  :func:`write_floor_ap_csv`) emit BOTH ``tx_power_dbm`` and ``tx_power_w``
  columns (spec §11). Booleans are written as lowercase ``true``/``false``;
  floats use Python's shortest round-trip representation.
- :func:`build_html_report` returns a fully self-contained HTML string
  (inline CSS, base64 data-URI PNG snapshots) so it renders identically in a
  browser and through WeasyPrint. ``render_fn(floor) -> bytes | None`` is
  injectable (same pattern as the VLMFitLoop); ``None`` (or any non-bytes
  value) yields a graceful text-only floor section, never an error. This
  module NEVER imports Qt or rfbui.
- PDF path: WeasyPrint is imported LAZILY inside :func:`pdf_available` and
  :func:`write_pdf` ONLY, so ``rfbengine.export`` imports cleanly (and the
  whole engine stays importable/testable) without WeasyPrint installed. No
  reportlab fallback in v1.4 (spec §11 decision — documented, not implemented).

validation_deltas.csv trigger (CHOSEN, documented per ARCHITECTURE pin):
written ONLY when the caller supplies one or more measured-RSSI samples
(:func:`write_validation_deltas_csv``samples`` argument). The v1.4 data model
(:class:`rfbengine.floor.ProjectDesign`) stores no validation pins, so samples
are caller-provided; the spec §11 file is "optional ... predicted vs measured
RSSI at validation pins". The writer raises :class:`ExportError` when the
samples collection is empty/None (that IS the trigger contract: no samples ->
no file, explicit error instead of silent success), when a sample references an
unknown ``floor_id``, or when a sample lacks a required key. Predicted RSSI at
each pin is sampled from the nearest propagation grid cell of
``propagation.compute_signal`` (cell centers sit at ``((j + 0.5) * cell,
(i + 0.5) * cell)`` feet, spec §1 grid derivation), taking the max across the
enabled-AP radio slices; ``delta_dbm = predicted_rssi_dbm - measured_rssi_dbm``.
"""

from __future__ import annotations

import base64
import csv
from html import escape as _esc
from typing import Any, Callable, Optional, Sequence

from rfbengine.floor import (
    FloorDesign,
    ProjectDesign,
    VALID_BANDS,
    effective_mounting_height,
)
from rfbengine.metrics import metrics_packet
from rfbengine.propagation import compute_signal, grid_dims

__all__ = [
    "ExportError",
    "SCHEDULE_COLUMNS",
    "tx_power_w",
    "ap_schedule_rows",
    "write_ap_schedule_csv",
    "write_floor_ap_csv",
    "write_validation_deltas_csv",
    "build_html_report",
    "write_html_report",
    "pdf_available",
    "write_pdf",
]


class ExportError(Exception):
    """Raised for any export failure (missing dependency, bad input, bad path)."""


#: Pinned AP-schedule column order (docs/ARCHITECTURE.md M4 pins). One row per
#: AP per floor; ``mounting_height_ft`` is the EFFECTIVE zone-aware height.
SCHEDULE_COLUMNS: tuple[str, ...] = (
    "floor_id",
    "ap_id",
    "name",
    "enabled",
    "band",
    "x_ft",
    "y_ft",
    "channel",
    "width_mhz",
    "tx_power_dbm",
    "tx_power_w",
    "spatial_streams",
    "guard_interval_us",
    "mounting_height_ft",
    "est_phy_mbps",
    "channel_source",
    "antenna_id",
)


# --------------------------------------------------------------------- power math


def tx_power_w(tx_power_dbm: float) -> float:
    """Convert transmit power dBm -> watts (spec §5): ``10 ** ((dbm - 30) / 10)``.

    20 dBm -> 0.1 W, 0 dBm -> 1 W (30 dBm reference), 30 dBm -> 10 W.
    """
    return 10 ** ((float(tx_power_dbm) - 30) / 10)


# ------------------------------------------------------------------ schedule rows


def ap_schedule_rows(project: ProjectDesign) -> list[dict[str, Any]]:
    """One dict per AP per floor, pinned column order (:data:`SCHEDULE_COLUMNS`).

    Floors appear in ``project.floors`` order; APs in ``floor.aps`` order.
    ``mounting_height_ft`` is the EFFECTIVE zone-aware mounting height via
    :func:`rfbengine.floor.effective_mounting_height` — the stored
    ``APRecord.mounting_height_ft`` is never modified (spec §6: the zone lock
    is computed on demand). ``est_phy_mbps`` carries the stored value as-is
    (computed upstream by the metrics layer; export never fabricates one).
    """
    rows: list[dict[str, Any]] = []
    for floor in project.floors:
        for ap in floor.aps:
            if not ap.enabled:
                continue  # disabled AP: no radios on
            eff_ft, _zone_id = effective_mounting_height(
                ap, floor.ceiling_zones, floor.default_ceiling_height_ft
            )
            for band in VALID_BANDS:
                bc = ap.bands[band]
                if not bc.enabled:
                    continue  # disabled band: no radio on this band
                rows.append(
                    {
                        "floor_id": floor.floor_id,
                        "ap_id": ap.id,
                        "name": ap.name,
                        "enabled": True,
                        "band": band,
                        "x_ft": float(ap.x_ft),
                        "y_ft": float(ap.y_ft),
                        "channel": bc.channel,
                        "width_mhz": int(bc.width_mhz),
                        "tx_power_dbm": float(ap.tx_power_dbm),
                        "tx_power_w": tx_power_w(ap.tx_power_dbm),
                        "spatial_streams": int(ap.spatial_streams),
                        "guard_interval_us": int(ap.guard_interval_us),
                        "mounting_height_ft": float(eff_ft),
                        "est_phy_mbps": float(ap.est_phy_mbps),
                        "channel_source": ap.channel_source,
                        "antenna_id": bc.antenna_id,
                    }
                )
    return rows


def _csv_cell(value: Any) -> Any:
    """CSV-cell coercion: bools lowercase, None empty, everything else str()."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    return value


def _write_csv_rows(path: Any, columns: Sequence[str],
                    rows: Sequence[dict[str, Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(columns))
        for row in rows:
            writer.writerow([_csv_cell(row.get(col)) for col in columns])


def write_ap_schedule_csv(project: ProjectDesign, path: Any) -> None:
    """Write ``ap_schedule_all_floors.csv``: one row per AP per floor.

    Columns are :data:`SCHEDULE_COLUMNS` (pinned order) and include BOTH
    ``tx_power_dbm`` and ``tx_power_w`` (spec §11).
    """
    _write_csv_rows(path, SCHEDULE_COLUMNS, ap_schedule_rows(project))


def write_floor_ap_csv(project: ProjectDesign, floor_id: str, path: Any) -> None:
    """Write the AP schedule for a single floor, filtered by ``floor_id``.

    Raises :class:`ExportError` when no floor with ``floor_id`` exists.
    """
    if not any(floor.floor_id == floor_id for floor in project.floors):
        raise ExportError(f"unknown floor_id {floor_id!r}")
    rows = [row for row in ap_schedule_rows(project)
            if row["floor_id"] == floor_id]
    _write_csv_rows(path, SCHEDULE_COLUMNS, rows)


# ------------------------------------------------------------ validation deltas


def write_validation_deltas_csv(
    project: ProjectDesign,
    path: Any,
    samples: Optional[Sequence[Any]] = None,
    grid_ft_per_cell: float = 1.0,
) -> None:
    """Write ``validation_deltas.csv`` — predicted vs measured RSSI at pins.

    TRIGGER (documented choice, see module docstring): the file is written
    ONLY when ``samples`` is non-empty. ``samples`` is a sequence of mappings
    (a single mapping is also accepted) with required keys ``floor_id``,
    ``x_ft``, ``y_ft``, ``measured_rssi_dbm`` and optional ``note``.

    Columns: ``floor_id, x_ft, y_ft, measured_rssi_dbm, predicted_rssi_dbm,
    delta_dbm, note``. ``predicted_rssi_dbm`` is the strongest enabled-AP
    prediction at the nearest propagation grid cell of that floor;
    ``delta_dbm = predicted - measured``. When the floor has no enabled APs
    the predicted/delta cells are empty (no fabrication).

    Raises :class:`ExportError` on: empty/None samples (the trigger contract),
    a sample missing required keys, or an unknown ``floor_id``.
    """
    if samples is None:
        items: list[Any] = []
    elif isinstance(samples, dict):
        items = [samples]
    else:
        items = list(samples)
    if not items:
        raise ExportError(
            "validation_deltas.csv is written only when measured samples are "
            "provided (got none); see rfbengine/export.py module docstring"
        )

    required = ("floor_id", "x_ft", "y_ft", "measured_rssi_dbm")
    floors_by_id = {floor.floor_id: floor for floor in project.floors}
    tensors: dict[str, Any] = {}

    out_rows: list[dict[str, Any]] = []
    for sample in items:
        if not isinstance(sample, dict):
            raise ExportError(f"validation sample must be a mapping, got {sample!r}")
        missing = [key for key in required if key not in sample]
        if missing:
            raise ExportError(
                f"validation sample missing required key(s): {missing}"
            )
        floor_id = sample["floor_id"]
        floor: Optional[FloorDesign] = floors_by_id.get(floor_id)
        if floor is None:
            raise ExportError(f"unknown floor_id {floor_id!r} in validation sample")
        if floor_id not in tensors:
            tensors[floor_id] = compute_signal(floor, grid_ft_per_cell)
        tensor = tensors[floor_id]
        grid_y, grid_x = grid_dims(floor, grid_ft_per_cell)
        i = min(max(int(float(sample["y_ft"]) // grid_ft_per_cell), 0),
                max(grid_y - 1, 0))
        j = min(max(int(float(sample["x_ft"]) // grid_ft_per_cell), 0),
                max(grid_x - 1, 0))
        measured = float(sample["measured_rssi_dbm"])
        if tensor.shape[2] == 0:
            predicted: Optional[float] = None
        else:
            predicted = float(tensor[i, j, :].max())
        delta = (predicted - measured) if predicted is not None else None
        out_rows.append(
            {
                "floor_id": floor_id,
                "x_ft": float(sample["x_ft"]),
                "y_ft": float(sample["y_ft"]),
                "measured_rssi_dbm": measured,
                "predicted_rssi_dbm": predicted,
                "delta_dbm": delta,
                "note": sample.get("note", ""),
            }
        )

    columns = (
        "floor_id",
        "x_ft",
        "y_ft",
        "measured_rssi_dbm",
        "predicted_rssi_dbm",
        "delta_dbm",
        "note",
    )
    _write_csv_rows(path, columns, out_rows)


# ------------------------------------------------------------------ HTML report


def _fmt(value: Any) -> str:
    """Compact string form for HTML table cells."""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _floor_metrics_html(floor: FloorDesign, min_rssi_dbm: float) -> str:
    """Metrics summary via metrics_packet at ``min_rssi_dbm``.

    Graceful: a floor that cannot be propagated (invalid material/channel/
    antenna) renders an error note instead of failing the whole report.
    """
    try:
        tensor = compute_signal(floor)
        packet = metrics_packet(tensor, floor, cutoff_dbm=min_rssi_dbm)
    except Exception as exc:  # noqa: BLE001 — report must stay buildable
        return (
            "<p class='note'>metrics unavailable: "
            f"{_esc(type(exc).__name__)}: {_esc(str(exc))}</p>"
        )
    return (
        "<table><tr><th>coverage_pct</th><th>cci_score</th>"
        "<th>roaming_overlap_pct</th><th>ap_count</th></tr>"
        "<tr>"
        f"<td>{packet.coverage_pct:.1f}</td>"
        f"<td>{packet.cci_score:.3f}</td>"
        f"<td>{packet.roaming_overlap_pct:.1f}</td>"
        f"<td>{packet.ap_count}</td>"
        "</tr></table>"
    )


def _snapshot_html(render_fn: Optional[Callable[[FloorDesign], Any]],
                   floor: FloorDesign) -> str:
    """Embedded PNG as a base64 data URI, or a graceful text-only note."""
    data = render_fn(floor) if render_fn is not None else None
    if isinstance(data, (bytes, bytearray)) and len(data) > 0:
        b64 = base64.b64encode(bytes(data)).decode("ascii")
        return (
            "<img class='snapshot' alt='floor snapshot' "
            f"src='data:image/png;base64,{b64}'/>"
        )
    return "<p class='note'>no snapshot rendered for this floor</p>"


def _notes_html(notes: Any) -> str:
    """Render optional VLM notes: None, str, sequence of str, or floor_id map."""
    if notes is None:
        return ""
    if isinstance(notes, str):
        lines = [notes]
    elif isinstance(notes, dict):
        lines = [f"{_esc(str(key))}: {_esc(str(value))}"
                 for key, value in notes.items()]
    elif isinstance(notes, Sequence):
        lines = [_esc(str(item)) for item in notes]
    else:
        lines = [_esc(str(notes))]
    if not lines:
        return ""
    body = "".join(f"<li>{line}</li>" for line in lines)
    return f"<h3>VLM notes</h3><ul>{body}</ul>"


def build_html_report(
    project: ProjectDesign,
    *,
    render_fn: Optional[Callable[[FloorDesign], Any]] = None,
    vlm_notes: Any = None,
    min_rssi_dbm: float = -67.0,
) -> str:
    """Build the combined handoff report (spec §11) as a self-contained str.

    Site roll-up (site_name, schema_version, created_at, floor count, per-floor
    default ceiling height); per floor: calibration provenance
    (``image_sha256``, ``feet_per_pixel``, px dims), embedded PNG snapshot as a
    base64 data URI when ``render_fn(floor)`` returns bytes (``None`` =>
    graceful text-only section, never an error), AP schedule table, metrics
    summary via :func:`rfbengine.metrics.metrics_packet` at ``min_rssi_dbm``,
    and optional VLM notes. HTML is escaped throughout; CSS is inline; images
    are data URIs — no external references of any kind.
    """
    css = (
        "body{font-family:system-ui,-apple-system,'Segoe UI',Roboto,Arial,"
        "sans-serif;margin:24px;color:#16161e;background:#ffffff}"
        "h1{font-size:22px;margin:0 0 4px}"
        "h2{font-size:17px;margin:28px 0 6px;border-bottom:2px solid #d8d8e2;"
        "padding-bottom:4px}"
        "h3{font-size:14px;margin:14px 0 4px}"
        "table{border-collapse:collapse;margin:8px 0;font-size:13px}"
        "th,td{border:1px solid #c9c9d6;padding:4px 8px;text-align:left}"
        "th{background:#f2f2f8}"
        "img.snapshot{max-width:100%;border:1px solid #c9c9d6;margin:8px 0}"
        ".note{color:#5c5c6e;font-style:italic}"
    )
    parts: list[str] = [
        "<!DOCTYPE html>",
        "<html lang='en'><head><meta charset='utf-8'/>",
        "<title>", _esc(project.site_name), " — RFBench handoff report</title>",
        f"<style>{css}</style></head><body>",
        "<h1>", _esc(project.site_name), "</h1>",
        "<h2>Site roll-up</h2>",
        "<table class='rollup'>",
        f"<tr><td>site_name</td><td>{_esc(project.site_name)}</td></tr>",
        f"<tr><td>schema_version</td><td>{_esc(project.schema_version)}</td></tr>",
        f"<tr><td>created_at</td><td>{_esc(project.created_at)}</td></tr>",
        f"<tr><td>floor_count</td><td>{len(project.floors)}</td></tr>",
        "</table>",
    ]
    if project.floors:
        parts.append(
            "<table><tr><th>floor_id</th><th>name</th>"
            "<th>default_ceiling_height_ft</th><th>ap_count</th></tr>"
        )
        for floor in project.floors:
            parts.append(
                "<tr>"
                f"<td>{_esc(floor.floor_id)}</td>"
                f"<td>{_esc(floor.name)}</td>"
                f"<td>{_fmt(floor.default_ceiling_height_ft)}</td>"
                f"<td>{len(floor.aps)}</td>"
                "</tr>"
            )
        parts.append("</table>")

    notes_by_floor: dict[str, Any] = {}
    global_notes: Any = None
    if isinstance(vlm_notes, dict):
        notes_by_floor = dict(vlm_notes)
    elif vlm_notes is not None:
        global_notes = vlm_notes

    for floor in project.floors:
        parts.append(f"<h2>Floor: {_esc(floor.name)} "
                     f"<span class='note'>(floor_id: "
                     f"{_esc(floor.floor_id)})</span></h2>")
        cal = floor.calibration
        parts.append("<h3>Calibration provenance</h3><table>"
                     f"<tr><th>image_sha256</th><th>feet_per_pixel</th>"
                     "<th>width_px</th><th>height_px</th>"
                     "<th>default_ceiling_height_ft</th></tr>"
                     "<tr>"
                     f"<td>{_esc(cal.image_sha256)}</td>"
                     f"<td>{_fmt(cal.feet_per_pixel)}</td>"
                     f"<td>{_fmt(cal.width_px)}</td>"
                     f"<td>{_fmt(cal.height_px)}</td>"
                     f"<td>{_fmt(floor.default_ceiling_height_ft)}</td>"
                     "</tr></table>")
        if cal.origin_anchor_ft:
            parts.append("<p class='note'>origin_anchor_ft: "
                         f"{_esc(str(cal.origin_anchor_ft))}</p>")
        parts.append("<h3>Snapshot</h3>")
        parts.append(_snapshot_html(render_fn, floor))
        parts.append("<h3>AP schedule</h3>")
        floor_rows = [row for row in ap_schedule_rows(project)
                      if row["floor_id"] == floor.floor_id]
        if floor_rows:
            parts.append("<table><tr>"
                         + "".join(f"<th>{_esc(col)}</th>"
                                   for col in SCHEDULE_COLUMNS)
                         + "</tr>")
            for row in floor_rows:
                parts.append("<tr>" + "".join(
                    f"<td>{_esc(_fmt(row[col]))}</td>"
                    for col in SCHEDULE_COLUMNS) + "</tr>")
            parts.append("</table>")
        else:
            parts.append("<p class='note'>no APs on this floor</p>")
        parts.append(f"<h3>Metrics (min_rssi_dbm={_fmt(min_rssi_dbm)})</h3>")
        parts.append(_floor_metrics_html(floor, min_rssi_dbm))
        if floor.floor_id in notes_by_floor:
            parts.append(_notes_html(notes_by_floor[floor.floor_id]))

    if global_notes is not None:
        parts.append("<h2>VLM notes</h2>")
        parts.append(_notes_html(global_notes))

    parts.append("</body></html>")
    return "".join(parts)


def write_html_report(project: ProjectDesign, path: Any, **kw: Any) -> None:
    """Build :func:`build_html_report` (kwargs forwarded) and write it as UTF-8."""
    html_text = build_html_report(project, **kw)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html_text)


# -------------------------------------------------------------------------- PDF


def pdf_available() -> bool:
    """True when WeasyPrint can be imported (lazy — never at module import)."""
    try:
        import weasyprint  # noqa: F401
    except Exception:
        return False
    return True


def write_pdf(html: str, path: Any) -> None:
    """Render the self-contained HTML report to PDF via WeasyPrint (headless).

    Raises :class:`ExportError` with the pip install line when WeasyPrint is
    missing; other WeasyPrint failures are wrapped in :class:`ExportError` too
    so callers see one exception type. No reportlab fallback in v1.4.
    """
    if not pdf_available():
        raise ExportError(
            "PDF export requires WeasyPrint: pip install weasyprint "
            "(or: pip install 'rfbench[export]')"
        )
    try:
        from weasyprint import HTML

        HTML(string=html).write_pdf(str(path))
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(f"WeasyPrint PDF generation failed: {exc}") from exc
