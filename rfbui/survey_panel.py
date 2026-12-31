# SPDX-License-Identifier: MIT
"""RFBench v1.7 — "RF Calibration" dock (goal v1.7.1 §5, R10–R17).

Workflow: open/new survey file -> register sensors -> collect from fixed
wlanscope nodes and/or walk-stamp on the canvas -> map observed BSSIDs to
design APs -> Fit -> review the per-(material, band) proposal -> Apply.

* Network I/O only through :mod:`rfbui.wlanscope_client` (stdlib), always on
  a ``QThread`` worker; the panel stops and ``wait()``s workers on floor
  switch and shutdown (goal R16).
* Apply stores ``rf_calibration`` on the project (material deltas only, goal
  R10) and calls ``dispatcher.mark_tensor_dirty(None)``; MainWindow feeds the
  calibrated losses to ``compute_signal`` / ``compute_cci``. Metrics, export
  and the optimizer stay on the raw catalog (goal R12).
* The canvas "Measured" layer shows survey points coloured by RSSI or by the
  residual against the CURRENT (possibly calibrated) prediction.

Test seams: ``client_factory(host, token_env)``, ``synchronous = True``
(workers run inline), and the module-level :func:`_ask_manual_rssi` /
:func:`_pick_survey_path` dialogs.
"""

from __future__ import annotations

import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from PyQt6.QtCore import QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rfbengine.floor import VALID_BANDS, FloorDesign
from rfbengine.propagation import load_material_losses
from rfbengine.survey import (
    SENSOR_ROLES,
    CalibrationFitter,
    CalibrationProposal,
    Sample,
    Sensor,
    SurveyError,
    SurveyFile,
    calibrated_material_losses,
    evaluate_points,
    group_points,
    load_survey,
    load_survey_config,
    normalize_bssid,
    proposal_to_rf_calibration,
    save_survey,
)
from rfbui.ui_style import (
    PANEL_QSS,
    Tile as _Tile,
    button as _button,
    card as _card,
    divider as _divider,
    empty_state as _empty,
    field as _field,
    fit_table as _fit_table,
    hint as _hint,
    repolish as _repolish,
    section_header,
    title as _title,
)
from rfbui.wlanscope_client import (
    WlanscopeClient,
    WlanscopeError,
    collect_windows,
    dwell_reading,
    results_to_samples,
    token_from_env,
)

__all__ = ["SurveyPanel", "SENSOR_COLUMNS", "TARGET_COLUMNS", "PROPOSAL_COLUMNS",
           "MANUAL_SOURCE"]

SENSOR_COLUMNS = ("use", "sensor_id", "host", "token_env", "role", "band", "x_ft", "y_ft")
TARGET_COLUMNS = ("bssid", "ssid", "band", "channel", "median_rssi", "points", "ap")
PROPOSAL_COLUMNS = ("material", "band", "delta_db", "points", "status")
#: Walk-source combo entry for typed readings (goal R13b).
MANUAL_SOURCE = "Manual entry"
_UNMAPPED = "— unmapped —"


# ------------------------------------------------------------ presentation

_WALK_OFF_TEXT = "Start walk survey"
_WALK_ON_TEXT = "●  Walking — click the canvas where you stand"

_SURVEY_QSS = """
QLabel#applied_label[state="on"] {
    color: #065f46; background: #d1fae5; border: 1px solid #6ee7b7;
    border-radius: 6px; padding: 4px 8px; font-weight: 600;
}
QLabel#applied_label[state="off"] {
    color: #475569; background: #f1f5f9; border: 1px solid #e2e8f0;
    border-radius: 6px; padding: 4px 8px;
}
QLabel#survey_status_label {
    color: #1e3a8a; background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 6px; padding: 6px 8px;
}
QPushButton[variant="walk"] {
    background: #ffffff; color: #0f766e; font-weight: 600;
    border: 1px solid #0f766e; border-radius: 6px; padding: 6px 12px;
}
QPushButton[variant="walk"]:hover { background: #f0fdfa; }
QPushButton[variant="walk"]:checked {
    background: #f59e0b; color: #ffffff; border-color: #d97706;
}
QPushButton[variant="walk"]:disabled { color: #cbd5e1; border-color: #e2e8f0; }
"""


def _nice_time(iso: Optional[str]) -> str:
    """``2026-12-31T21:44:54+00:00`` -> ``2026-12-31 21:44 UTC`` (best effort)."""
    if not iso:
        return "?"
    try:
        dt = datetime.fromisoformat(str(iso))
    except ValueError:
        return str(iso)
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return dt.strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------- seams


def _drop_cell_widgets(table: QTableWidget) -> None:
    """Hide + schedule deletion of every cell widget before a rebuild, so
    replaced combos never linger on screen until the deferred delete runs."""
    for r in range(table.rowCount()):
        for c in range(table.columnCount()):
            w = table.cellWidget(r, c)
            if w is not None:
                w.hide()
                table.removeCellWidget(r, c)


def _ask_manual_rssi(parent, x_ft: float, y_ft: float) -> Optional[float]:
    """Modal RSSI entry for a manual walk stamp; ``None`` on cancel."""
    value, ok = QInputDialog.getDouble(
        parent, "Manual RSSI",
        f"Measured RSSI at ({x_ft:.1f}, {y_ft:.1f}) ft (dBm):",
        -65.0, -130.0, -1.0, 1)
    return float(value) if ok else None


def _pick_survey_path(parent, save: bool, start_dir: str) -> Optional[str]:
    if save:
        path, _ = QFileDialog.getSaveFileName(parent, "Survey file", start_dir,
                                              "Survey (*.survey.json *.json)")
    else:
        path, _ = QFileDialog.getOpenFileName(parent, "Open survey", start_dir,
                                              "Survey (*.survey.json *.json)")
    return path or None


def _default_client_factory(host: str, token_env: Optional[str]) -> WlanscopeClient:
    return WlanscopeClient(host, token_from_env(token_env))


# ----------------------------------------------------------------- workers


class _CollectThread(QThread):
    progress = pyqtSignal(int)
    finished_ok = pyqtSignal(object, object)  # results {sensor_id: [...]}, errors
    finished_err = pyqtSignal(str)

    def __init__(self, polls: dict, window_s: float, interval_s: float,
                 parent=None) -> None:
        super().__init__(parent)
        self._polls = polls
        self._window = window_s
        self._interval = interval_s
        self.stop_event = threading.Event()

    def run(self) -> None:  # noqa: D102 (worker thread)
        try:
            results, errors = collect_windows(
                self._polls, self._window, self._interval,
                sleep=lambda s: self.stop_event.wait(s),
                should_stop=self.stop_event.is_set, on_poll=self.progress.emit)
        except BaseException as exc:  # surfaced to the GUI, never swallowed
            self.finished_err.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished_ok.emit(results, errors)


class _DwellThread(QThread):
    finished_ok = pyqtSignal(object)  # WindowResult | None
    finished_err = pyqtSignal(str)

    def __init__(self, poll: Callable, dwell_s: float, parent=None) -> None:
        super().__init__(parent)
        self._poll = poll
        self._dwell = dwell_s
        self.stop_event = threading.Event()

    def run(self) -> None:  # noqa: D102
        try:
            res = dwell_reading(self._poll, self._dwell,
                                sleep=lambda s: self.stop_event.wait(s))
        except BaseException as exc:
            self.finished_err.emit(f"{type(exc).__name__}: {exc}")
        else:
            self.finished_ok.emit(res)


# ------------------------------------------------------------------- panel


class SurveyPanel(QDockWidget):
    """RF Calibration dock."""

    status_message = pyqtSignal(str)
    #: Emitted after Apply / Clear with the new ``rf_calibration`` (or None).
    calibration_changed = pyqtSignal(object)

    def __init__(self, parent=None, *, canvas: Any = None, dispatcher: Any = None,
                 project_getter: Optional[Callable[[], Any]] = None,
                 config_path: str = "config.yaml",
                 client_factory: Optional[Callable[[str, Optional[str]], Any]] = None,
                 bundle_dir_getter: Optional[Callable[[], Optional[str]]] = None) -> None:
        super().__init__("RF Calibration", parent)
        self.setObjectName("survey_panel")
        self._canvas = canvas
        self._dispatcher = dispatcher
        self._project_getter = project_getter or (lambda: None)
        self._config_path = config_path
        self._client_factory = client_factory or _default_client_factory
        self._bundle_dir_getter = bundle_dir_getter or (lambda: None)
        self.config = load_survey_config(config_path)
        #: Tests set True: workers run inline (no QThread start).
        self.synchronous = False
        self._floor: Optional[FloorDesign] = None
        self._survey: Optional[SurveyFile] = None
        self._survey_path: Optional[str] = None
        self._proposal: Optional[CalibrationProposal] = None
        self._collect: Optional[_CollectThread] = None
        self._dwell: Optional[_DwellThread] = None
        self._pending_stamp: Optional[tuple[float, float, str, str]] = None
        self._catalog: Optional[dict] = None
        self._build_ui()
        if canvas is not None:
            canvas.survey_stamp_requested.connect(self.on_stamp)
        self._refresh_all()

    # ------------------------------------------------------------ building

    def _build_ui(self) -> None:
        """Step-by-step card layout (same visual language as the Layers and
        Signal Strength tabs). Widget attributes / objectNames are the
        contract with MainWindow and the tests; only presentation lives here."""
        body = QWidget(self)
        body.setStyleSheet(PANEL_QSS + _SURVEY_QSS)
        lay = QVBoxLayout(body)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(6)

        intro = _hint("Measure real signal on site, then fit per-material wall "
                      "losses so the heatmap matches what you measured.", body)
        lay.addWidget(intro)

        # --- 1. survey file ---
        lay.addWidget(section_header("1 · Survey file", body))
        file_card = _card(body)
        fl = QVBoxLayout(file_card)
        fl.setContentsMargins(12, 10, 12, 10)
        fl.setSpacing(6)
        self.path_label = QLabel("(none)", file_card)
        self.path_label.setObjectName("survey_path_label")
        self.path_label.setProperty("role", "title")
        fl.addWidget(self.path_label)
        self.file_hint = _hint("", file_card)
        fl.addWidget(self.file_hint)
        frow = QHBoxLayout()
        self.new_button = _button("New…", "secondary", file_card)
        self.open_button = _button("Open…", "secondary", file_card)
        self.new_button.clicked.connect(self._on_new)
        self.open_button.clicked.connect(self._on_open)
        frow.addWidget(self.new_button)
        frow.addWidget(self.open_button)
        frow.addStretch(1)
        fl.addLayout(frow)
        lay.addWidget(file_card)

        # --- 2. collect: fixed sensors ---
        lay.addWidget(section_header("2 · Collect measurements", body))
        sens_card = _card(body)
        sl = QVBoxLayout(sens_card)
        sl.setContentsMargins(12, 10, 12, 10)
        sl.setSpacing(6)
        sl.addWidget(_title("Fixed sensors", sens_card))
        sl.addWidget(_hint("wlanscope nodes at known positions, polled over "
                           "the network.", sens_card))
        self.sensor_table = QTableWidget(0, len(SENSOR_COLUMNS), sens_card)
        self.sensor_table.setObjectName("sensor_table")
        self.sensor_table.setHorizontalHeaderLabels(
            ["Use", "Sensor", "Host[:port]", "Token env var", "Role", "Band", "X ft", "Y ft"])
        self.sensor_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.sensor_table.itemChanged.connect(self._on_sensor_item_changed)
        self.sensor_empty = _empty("No sensors yet. Add one for each wlanscope "
                                   "node you want to poll.", sens_card)
        sl.addWidget(self.sensor_empty)
        sl.addWidget(self.sensor_table)
        row = QHBoxLayout()
        self.add_sensor_button = _button("+ Add sensor", "secondary", sens_card)
        self.remove_sensor_button = _button("Remove", "secondary", sens_card)
        self.add_sensor_button.clicked.connect(self._on_add_sensor)
        self.remove_sensor_button.clicked.connect(self._on_remove_sensor)
        row.addWidget(self.add_sensor_button)
        row.addWidget(self.remove_sensor_button)
        row.addStretch(1)
        sl.addLayout(row)
        sl.addWidget(_divider(sens_card))
        crow = QHBoxLayout()
        crow.addWidget(_field("Listen for", sens_card))
        self.window_spin = QDoubleSpinBox(sens_card)
        self.window_spin.setObjectName("collect_window_spin")
        self.window_spin.setRange(2.0, 3600.0)
        self.window_spin.setDecimals(0)
        self.window_spin.setSuffix(" s")
        self.window_spin.setValue(self.config["collection_window_s"])
        crow.addWidget(self.window_spin)
        crow.addStretch(1)
        sl.addLayout(crow)
        brow = QHBoxLayout()
        self.collect_button = _button("Collect", "primary", sens_card)
        self.collect_button.setObjectName("collect_button")
        self.stop_button = _button("Stop", "secondary", sens_card)
        self.collect_button.clicked.connect(self.start_collection)
        self.stop_button.clicked.connect(self.request_stop)
        brow.addWidget(self.collect_button, 1)
        brow.addWidget(self.stop_button)
        sl.addLayout(brow)
        lay.addWidget(sens_card)

        # --- 2b. collect: walk survey ---
        walk_card = _card(body)
        wv = QVBoxLayout(walk_card)
        wv.setContentsMargins(12, 10, 12, 10)
        wv.setSpacing(6)
        wv.addWidget(_title("Walk survey", walk_card))
        wv.addWidget(_hint("Stand somewhere, click that spot on the canvas, and "
                           "a reading is recorded there.", walk_card))
        wl = QFormLayout()
        wl.setContentsMargins(0, 2, 0, 2)
        wl.setHorizontalSpacing(8)
        wl.setVerticalSpacing(6)
        self.walk_source_combo = QComboBox(walk_card)
        self.walk_source_combo.setObjectName("walk_source_combo")
        wl.addRow(_field("Source", walk_card), self.walk_source_combo)
        self.walk_target_combo = QComboBox(walk_card)
        self.walk_target_combo.setObjectName("walk_target_combo")
        self.walk_target_combo.setEditable(True)  # type a BSSID not yet heard
        self.walk_target_combo.currentIndexChanged.connect(self._sync_walk_band)
        wl.addRow(_field("Target BSSID", walk_card), self.walk_target_combo)
        for combo in (self.walk_source_combo, self.walk_target_combo):
            # Don't let a long BSSID / host entry widen the whole sidebar.
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(12)
        self.walk_band_combo = QComboBox(walk_card)
        self.walk_band_combo.setObjectName("walk_band_combo")
        for b in VALID_BANDS:
            self.walk_band_combo.addItem(f"{b} GHz", b)
        wl.addRow(_field("Band", walk_card), self.walk_band_combo)
        wv.addLayout(wl)
        self.walk_button = _button(_WALK_OFF_TEXT, "walk", walk_card)
        self.walk_button.setObjectName("walk_button")
        self.walk_button.setCheckable(True)
        self.walk_button.toggled.connect(self._on_walk_toggled)
        self.walk_button.toggled.connect(self._style_walk_button)
        wv.addWidget(self.walk_button)
        lay.addWidget(walk_card)

        # --- 3. map BSSIDs to design APs ---
        lay.addWidget(section_header("3 · Match BSSIDs to APs", body))
        tgt_card = _card(body)
        tl = QVBoxLayout(tgt_card)
        tl.setContentsMargins(12, 10, 12, 10)
        tl.setSpacing(6)
        tl.addWidget(_hint("Pick the design AP that broadcasts each observed "
                           "BSSID. Unmapped BSSIDs are ignored by the fit.", tgt_card))
        self.target_table = QTableWidget(0, len(TARGET_COLUMNS), tgt_card)
        self.target_table.setObjectName("target_table")
        self.target_table.setHorizontalHeaderLabels(
            ["BSSID", "SSID", "Band", "Ch", "Median dBm", "Points", "Design AP"])
        self.target_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.target_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.target_empty = _empty("Nothing heard yet. BSSIDs appear here after "
                                   "you collect or walk.", tgt_card)
        tl.addWidget(self.target_empty)
        tl.addWidget(self.target_table)
        lay.addWidget(tgt_card)

        # --- 4. fit & apply ---
        lay.addWidget(section_header("4 · Fit & apply", body))
        fit_card = _card(body)
        fb = QVBoxLayout(fit_card)
        fb.setContentsMargins(12, 10, 12, 10)
        fb.setSpacing(6)
        frow = QHBoxLayout()
        self.fit_button = _button("Fit", "secondary", fit_card)
        self.fit_button.setObjectName("fit_button")
        self.apply_button = _button("Apply", "primary", fit_card)
        self.apply_button.setObjectName("apply_button")
        self.fit_button.clicked.connect(self.fit)
        self.apply_button.clicked.connect(self.apply)
        frow.addWidget(self.fit_button, 1)
        frow.addWidget(self.apply_button, 1)
        fb.addLayout(frow)

        # Result tiles (filled by _refresh_proposal; hidden until a fit).
        self.fit_summary = QFrame(fit_card)
        self.fit_summary.setObjectName("fit_summary")
        tiles = QHBoxLayout(self.fit_summary)
        tiles.setContentsMargins(0, 2, 0, 2)
        tiles.setSpacing(6)
        self._tile_points = _Tile("Points", self.fit_summary)
        self._tile_before = _Tile("RMSE before", self.fit_summary)
        self._tile_after = _Tile("RMSE after", self.fit_summary)
        for t in (self._tile_points, self._tile_before, self._tile_after):
            tiles.addWidget(t, 1)
        fb.addWidget(self.fit_summary)

        self.proposal_table = QTableWidget(0, len(PROPOSAL_COLUMNS), fit_card)
        self.proposal_table.setObjectName("proposal_table")
        self.proposal_table.setHorizontalHeaderLabels(
            ["Material", "Band", "Δ loss (dB)", "Points", "Status"])
        self.proposal_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.proposal_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents)
        self.proposal_empty = _empty("Run Fit to propose a loss adjustment for "
                                     "each wall material and band.", fit_card)
        fb.addWidget(self.proposal_empty)
        fb.addWidget(self.proposal_table)
        self.stats_label = _hint("", fit_card)
        self.stats_label.setObjectName("stats_label")
        fb.addWidget(self.stats_label)
        self.diag_label = _hint("", fit_card)
        self.diag_label.setObjectName("diagnostics_label")
        fb.addWidget(self.diag_label)
        fb.addWidget(_divider(fit_card))
        arow = QHBoxLayout()
        self.applied_label = QLabel("", fit_card)
        self.applied_label.setObjectName("applied_label")
        self.applied_label.setWordWrap(True)
        self.applied_label.setProperty("state", "off")
        arow.addWidget(self.applied_label, 1)
        self.clear_cal_button = _button("Clear", "danger", fit_card)
        self.clear_cal_button.setObjectName("clear_calibration_button")
        self.clear_cal_button.setToolTip("Remove the applied calibration "
                                         "(back to raw catalog losses)")
        self.clear_cal_button.clicked.connect(self.clear_calibration)
        arow.addWidget(self.clear_cal_button, 0, Qt.AlignmentFlag.AlignTop)
        fb.addLayout(arow)
        fb.addWidget(_hint("Applied deltas drive the Signal and CCI layers only; "
                           "metrics, export and the optimizer use the raw catalog.",
                           fit_card))
        lay.addWidget(fit_card)

        # --- display: measured layer colouring ---
        lay.addWidget(section_header("Display", body))
        disp_card = _card(body)
        dl = QVBoxLayout(disp_card)
        dl.setContentsMargins(12, 10, 12, 10)
        dl.setSpacing(4)
        dl.addWidget(_field("Colour measured points by", disp_card))
        self.color_mode_combo = QComboBox(disp_card)
        self.color_mode_combo.setObjectName("measured_color_mode")
        self.color_mode_combo.addItem("RSSI", "rssi")
        self.color_mode_combo.addItem("Residual vs prediction", "residual")
        self.color_mode_combo.setItemData(
            1, "Measured − predicted dBm, with each receiver's fitted gain removed.\n"
               "Purple = stronger than predicted, orange = weaker.",
            Qt.ItemDataRole.ToolTipRole)
        self.color_mode_combo.currentIndexChanged.connect(lambda _i: self.refresh_measured())
        dl.addWidget(self.color_mode_combo)
        lay.addWidget(disp_card)

        self.status_label = QLabel("", body)
        self.status_label.setObjectName("survey_status_label")
        self.status_label.setWordWrap(True)
        self.status_label.setVisible(False)
        lay.addWidget(self.status_label)
        lay.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        self.setWidget(scroll)

    # -------------------------------------------------------- presentation

    def _style_walk_button(self, on: bool) -> None:
        self.walk_button.setText(_WALK_ON_TEXT if on else _WALK_OFF_TEXT)
        _repolish(self.walk_button)

    def _sync_chrome(self) -> None:
        """Empty states, table heights and the file hint follow the data."""
        for lab in (self.stats_label, self.diag_label):
            lab.setVisible(bool(lab.text()))
        for table, empty in ((self.sensor_table, self.sensor_empty),
                             (self.target_table, self.target_empty),
                             (self.proposal_table, self.proposal_empty)):
            _fit_table(table, empty)
        if self._survey is None:
            self.file_hint.setText("Create a survey file or open an existing one "
                                   "to start.")
        else:
            n = len(self._survey.samples)
            where = self._survey_path or "not saved yet"
            self.file_hint.setText(f"{n} sample(s) · {where}")
            self.file_hint.setToolTip(where)

    # ----------------------------------------------------------- properties

    @property
    def survey(self) -> Optional[SurveyFile]:
        return self._survey

    @property
    def survey_path(self) -> Optional[str]:
        return self._survey_path

    @property
    def proposal(self) -> Optional[CalibrationProposal]:
        return self._proposal

    @property
    def busy(self) -> bool:
        return any(t is not None and t.isRunning() for t in (self._collect, self._dwell))

    # ------------------------------------------------------------- floor/file

    def set_floor(self, floor: Optional[FloorDesign]) -> None:
        """Floor switch: stop workers; a survey for another floor is unloaded."""
        self.stop_workers()
        self._floor = floor
        self._proposal = None
        if (self._survey is not None and floor is not None and self._survey.floor_id
                and self._survey.floor_id != floor.floor_id):
            self._survey, self._survey_path = None, None
        self._refresh_all()

    def set_survey(self, sf: Optional[SurveyFile], path: Optional[str] = None) -> None:
        self._survey = sf
        self._survey_path = path
        self._proposal = None
        self._refresh_all()

    def _start_dir(self) -> str:
        d = self._bundle_dir_getter()
        return d or os.path.expanduser("~")

    def _on_new(self) -> None:
        if self._floor is None:
            return self._status("open a floor first")
        start = os.path.join(self._start_dir(), f"{self._floor.floor_id}.survey.json")
        path = _pick_survey_path(self, True, start)
        if not path:
            return
        sf = SurveyFile(created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        floor_id=self._floor.floor_id)
        self.set_survey(sf, path)
        self._autosave()

    def _on_open(self) -> None:
        path = _pick_survey_path(self, False, self._start_dir())
        if path:
            self.open_survey(path)

    def open_survey(self, path: str) -> bool:
        try:
            sf = load_survey(path)
        except SurveyError as exc:
            self._status(f"cannot open survey: {exc}")
            return False
        if self._floor is not None and sf.floor_id and sf.floor_id != self._floor.floor_id:
            self._status(f"survey is for floor {sf.floor_id!r}, current floor is "
                         f"{self._floor.floor_id!r}")
            return False
        self.set_survey(sf, path)
        self._status(f"loaded {len(sf.samples)} sample(s) from {os.path.basename(path)}")
        return True

    def _autosave(self) -> None:
        if self._survey is None or not self._survey_path:
            return
        try:
            save_survey(self._survey, self._survey_path)
        except (SurveyError, OSError) as exc:
            self._status(f"survey NOT saved: {exc}")

    # --------------------------------------------------------------- sensors

    def _on_add_sensor(self) -> None:
        if self._survey is None:
            return self._status("create or open a survey file first")
        n = len(self._survey.sensors) + 1
        while self._survey.sensor(f"node{n}") is not None:
            n += 1
        self._survey.sensors.append(Sensor(sensor_id=f"node{n}", host="", role="mobile"))
        self._autosave()
        self._refresh_all()

    def _on_remove_sensor(self) -> None:
        if self._survey is None:
            return
        row = self.sensor_table.currentRow()
        if 0 <= row < len(self._survey.sensors):
            del self._survey.sensors[row]
            self._autosave()
            self._refresh_all()

    def _on_sensor_item_changed(self, item: QTableWidgetItem) -> None:
        if self._survey is None or self._loading_sensors:
            return
        row, col = item.row(), SENSOR_COLUMNS[item.column()]
        if not (0 <= row < len(self._survey.sensors)) or col == "use":
            return
        s = self._survey.sensors[row]
        text = item.text().strip()
        if col in ("x_ft", "y_ft"):
            try:
                setattr(s, col, float(text) if text else None)
            except ValueError:
                return self._refresh_sensors()
        elif col == "sensor_id":
            if text and self._survey.sensor(text) is None:
                s.sensor_id = text
        elif col in ("host", "token_env"):
            setattr(s, col, text or ("" if col == "host" else None))
        self._autosave()
        self._refresh_walk_sources()

    def _on_sensor_combo(self, row: int, field: str, value: Any) -> None:
        if self._survey is None or not (0 <= row < len(self._survey.sensors)):
            return
        setattr(self._survey.sensors[row], field, value)
        self._autosave()
        # Do NOT rebuild the sensor table here: the emitting combo lives in it.
        self._refresh_walk_sources()
        self._refresh_buttons()

    def checked_fixed_sensors(self) -> list[Sensor]:
        if self._survey is None:
            return []
        out = []
        for row, s in enumerate(self._survey.sensors):
            item = self.sensor_table.item(row, 0)
            if (s.role == "fixed" and s.host and s.x_ft is not None and s.y_ft is not None
                    and item is not None and item.checkState() == Qt.CheckState.Checked):
                out.append(s)
        return out

    # ------------------------------------------------------------ collection

    def _make_client(self, s: Sensor):
        return self._client_factory(s.host, s.token_env)

    def start_collection(self) -> bool:
        if self.busy or self._survey is None:
            return False
        sensors = self.checked_fixed_sensors()
        if not sensors:
            self._status("no checked fixed sensor with host and position")
            return False
        polls: dict[str, Callable] = {}
        for s in sensors:
            try:
                polls[s.sensor_id] = self._make_client(s).readings
            except WlanscopeError as exc:
                self._status(f"{s.sensor_id}: {exc}")
                return False
        window = float(self.window_spin.value())
        interval = self.config["poll_interval_s"]
        thread = _CollectThread(polls, window, interval, parent=self)
        thread.progress.connect(
            lambda n: self._status(f"collecting… poll {n} "
                                   f"({len(polls)} node(s), {window:g}s window)"))
        # Deliver only while this thread is still current: stop_workers()
        # (floor switch / close) discards a late result instead of writing it
        # into whatever survey is loaded by then.
        thread.finished_ok.connect(
            lambda r, e, t=thread: self._on_collect_done(r, e) if t is self._collect else None)
        thread.finished_err.connect(
            lambda m, t=thread: self._on_worker_error("collection", m)
            if t is self._collect else None)
        self._collect = thread
        self._run_worker(thread)
        self._refresh_buttons()  # after start: busy is now True
        return True

    def _on_collect_done(self, results: dict, errors: dict) -> None:
        if self._survey is None:
            return
        now = time.time()
        added = 0
        for sensor_id, res in sorted(results.items()):
            s = self._survey.sensor(sensor_id)
            if s is None:
                continue
            samples = results_to_samples(res, x_ft=s.x_ft, y_ft=s.y_ft,
                                         source=f"wlanscope:{sensor_id}", t=now,
                                         band_filter=s.band)
            self._survey.samples.extend(samples)
            added += len(samples)
            for r in res:
                if r.band is not None:
                    self._ensure_target(r.bssid, r.ssid)
        self._autosave()
        msg = f"collected {added} sample(s)"
        if errors:
            msg += "; failed: " + "; ".join(f"{k}: {v}" for k, v in sorted(errors.items()))
        self._status(msg)
        self._collect = None
        self._refresh_all()

    def _on_worker_error(self, what: str, message: str) -> None:
        self._status(f"{what} failed: {message}")
        self._collect = None if what == "collection" else self._collect
        self._dwell = None if what == "walk stamp" else self._dwell
        self._pending_stamp = None
        self._refresh_buttons()

    def _run_worker(self, thread: QThread) -> None:
        if self.synchronous:
            thread.run()
        else:
            thread.start()

    def request_stop(self) -> None:
        """Stop button: end the window early; partial results ARE kept."""
        for t in (self._collect, self._dwell):
            if t is not None:
                t.stop_event.set()
        self._status("stopping… (partial window will be saved)")

    def stop_workers(self) -> None:
        """Stop + wait and DISCARD results (floor switch / shutdown; goal R16)."""
        for t in (self._collect, self._dwell):
            if t is not None:
                t.stop_event.set()
                if t.isRunning():
                    t.wait(10_000)
        self._collect = None
        self._dwell = None
        self._pending_stamp = None
        self._refresh_buttons()

    # ---------------------------------------------------------------- walk

    def _on_walk_toggled(self, on: bool) -> None:
        if self._canvas is None:
            return
        from rfbui.canvas import Tool

        if on:
            self._canvas.set_tool(Tool.SURVEY_STAMP)
            self._status("walk mode: click the canvas where you are standing")
        elif self._canvas.tool == Tool.SURVEY_STAMP:
            self._canvas.set_tool(Tool.PAN)

    def _walk_target(self) -> Optional[str]:
        data = self.walk_target_combo.currentData()
        text = data if data else self.walk_target_combo.currentText().strip()
        return normalize_bssid(text) if text else None

    def _sync_walk_band(self, _index: int = 0) -> None:
        b = self._walk_target()
        bands = self._observed_bands().get(b) if b else None
        if not bands and b and self._survey is not None and self._floor is not None:
            # Not heard yet: fall back to the mapped AP's enabled radio(s).
            ap_id = self._survey.target_map().get(b)
            ap = next((a for a in self._floor.aps if a.id == ap_id), None)
            if ap is not None:
                bands = {x for x in VALID_BANDS if ap.bands[x].enabled}
        if bands and len(bands) == 1:
            idx = self.walk_band_combo.findData(next(iter(bands)))
            if idx >= 0:
                self.walk_band_combo.setCurrentIndex(idx)

    def on_stamp(self, x_ft: float, y_ft: float) -> None:
        """Canvas SURVEY_STAMP click -> one sample at (x_ft, y_ft)."""
        if self._survey is None:
            return self._status("create or open a survey file first")
        if self.busy:
            return self._status("still measuring the previous stamp…")
        bssid = self._walk_target()
        if not bssid:
            return self._status("choose a target BSSID for walk mode")
        band = self.walk_band_combo.currentData()
        source = self.walk_source_combo.currentData()
        if source == MANUAL_SOURCE:
            rssi = _ask_manual_rssi(self, x_ft, y_ft)
            if rssi is None:
                return
            self._add_stamp(x_ft, y_ft, bssid, band, rssi, "manual", None, None)
            return
        sensor = self._survey.sensor(source) if source else None
        if sensor is None or not sensor.host:
            return self._status("walk source needs a mobile sensor with a host")
        try:
            client = self._make_client(sensor)
        except WlanscopeError as exc:
            return self._status(f"{sensor.sensor_id}: {exc}")
        self._pending_stamp = (x_ft, y_ft, bssid, sensor.sensor_id)
        thread = _DwellThread(lambda: client.bss_reading(bssid),
                              self.config["walk_dwell_s"], parent=self)
        thread.finished_ok.connect(
            lambda r, t=thread: self._on_dwell_done(r) if t is self._dwell else None)
        thread.finished_err.connect(
            lambda m, t=thread: self._on_worker_error("walk stamp", m)
            if t is self._dwell else None)
        self._dwell = thread
        self._status(f"measuring {bssid} for {self.config['walk_dwell_s']:g}s…")
        self._run_worker(thread)
        self._refresh_buttons()

    def _on_dwell_done(self, result: Any) -> None:
        pending, self._pending_stamp, self._dwell = self._pending_stamp, None, None
        if pending is None:
            return
        x, y, bssid, sensor_id = pending
        if result is None:
            self._status(f"{bssid} not heard during the dwell — no sample added")
            return self._refresh_buttons()
        band = result.band or self.walk_band_combo.currentData()
        self._add_stamp(x, y, bssid, band, result.rssi_dbm, f"walk:{sensor_id}",
                        result.channel, result.n_frames, ssid=result.ssid)

    def _add_stamp(self, x: float, y: float, bssid: str, band: str, rssi: float,
                   source: str, channel: Optional[int], n_frames: Optional[int],
                   ssid: str = "") -> None:
        self._survey.samples.append(Sample(
            t=time.time(), x_ft=float(x), y_ft=float(y), bssid=bssid,
            rssi_dbm=float(rssi), band=band, channel=channel, source=source,
            n_frames=n_frames))
        self._ensure_target(bssid, ssid)
        self._autosave()
        self._status(f"stamped {rssi:.1f} dBm for {bssid} at ({x:.1f}, {y:.1f}) ft")
        self._refresh_all()

    def _ensure_target(self, bssid: str, ssid: str = "") -> None:
        b = normalize_bssid(bssid)
        if not any(normalize_bssid(t.bssid) == b for t in self._survey.targets):
            self._survey.set_target(b, None, ssid=ssid)

    # --------------------------------------------------------------- mapping

    def set_target_ap(self, bssid: str, ap_id: Optional[str]) -> None:
        if self._survey is None:
            return
        self._survey.set_target(bssid, ap_id)
        self._proposal = None  # mapping changed: proposal is stale
        self._autosave()
        # Do NOT rebuild the target table here: the emitting combo lives in it.
        self._refresh_walk_targets()
        self._refresh_proposal()
        self._refresh_buttons()
        self.refresh_measured()

    # ------------------------------------------------------------------ fit

    def can_fit(self) -> tuple[bool, str]:
        if self._floor is None:
            return False, "no floor open"
        if self._survey is None:
            return False, "no survey file loaded"
        mapped = self._survey.target_map()
        if not any(normalize_bssid(s.bssid) in mapped for s in self._survey.samples):
            return False, "map at least one observed BSSID to a design AP"
        return True, ""

    def fit(self) -> Optional[CalibrationProposal]:
        ok, why = self.can_fit()
        if not ok:
            self._status(why)
            return None
        try:
            prop = CalibrationFitter(config_path=self._config_path).fit(
                self._floor, self._survey)
        except ValueError as exc:
            self._status(f"fit failed: {exc}")
            return None
        self._proposal = prop
        self._status(f"fit on {prop.stats['n_points']} point(s)")
        self._refresh_all()
        return prop

    def apply(self) -> bool:
        project = self._project_getter()
        if self._proposal is None or project is None or self._floor is None:
            self._status("fit first")
            return False
        if self._proposal.is_empty():
            self._status("nothing to apply: every (material, band) has insufficient points")
            return False
        project.rf_calibration = proposal_to_rf_calibration(
            self._proposal, source_floor_id=self._floor.floor_id,
            applied_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self._after_calibration_change(project)
        self._status("calibration applied (material deltas only)")
        return True

    def clear_calibration(self) -> None:
        project = self._project_getter()
        if project is None or project.rf_calibration is None:
            return
        project.rf_calibration = None
        self._after_calibration_change(project)
        self._status("calibration cleared (raw catalog losses)")

    def _after_calibration_change(self, project: Any) -> None:
        if self._dispatcher is not None:
            self._dispatcher.mark_tensor_dirty(None)
        self.calibration_changed.emit(project.rf_calibration)
        self._refresh_all()

    def current_material_losses(self) -> Optional[dict]:
        """Losses the heatmap uses now (catalog + applied deltas), or None."""
        project = self._project_getter()
        cal = getattr(project, "rf_calibration", None) if project is not None else None
        if not cal:
            return None
        if self._catalog is None:
            self._catalog = load_material_losses()
        return calibrated_material_losses(self._catalog, cal)

    # --------------------------------------------------------------- refresh

    _loading_sensors = False

    def _refresh_all(self) -> None:
        self._refresh_sensors()
        self._refresh_walk_sources()
        self._refresh_targets()
        self._refresh_proposal()
        self._refresh_buttons()
        self.refresh_measured()
        self.path_label.setText(os.path.basename(self._survey_path) if self._survey_path
                                else ("(unsaved)" if self._survey else "(none)"))
        self._sync_chrome()

    def _refresh_sensors(self) -> None:
        self._loading_sensors = True
        try:
            sensors = self._survey.sensors if self._survey else []
            prev_checked = {}
            for row in range(self.sensor_table.rowCount()):
                it = self.sensor_table.item(row, 1)
                use = self.sensor_table.item(row, 0)
                if it is not None and use is not None:
                    prev_checked[it.text()] = use.checkState() == Qt.CheckState.Checked
            _drop_cell_widgets(self.sensor_table)
            self.sensor_table.setRowCount(len(sensors))
            for row, s in enumerate(sensors):
                use = QTableWidgetItem()
                use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                use.setCheckState(Qt.CheckState.Checked if prev_checked.get(s.sensor_id, True)
                                  else Qt.CheckState.Unchecked)
                self.sensor_table.setItem(row, 0, use)
                for col, val in (("sensor_id", s.sensor_id), ("host", s.host),
                                 ("token_env", s.token_env or ""),
                                 ("x_ft", "" if s.x_ft is None else f"{s.x_ft:g}"),
                                 ("y_ft", "" if s.y_ft is None else f"{s.y_ft:g}")):
                    self.sensor_table.setItem(row, SENSOR_COLUMNS.index(col),
                                              QTableWidgetItem(val))
                role = QComboBox()
                role.addItems(list(SENSOR_ROLES))
                role.setCurrentText(s.role)
                role.currentTextChanged.connect(
                    lambda v, r=row: self._on_sensor_combo(r, "role", v))
                self.sensor_table.setCellWidget(row, SENSOR_COLUMNS.index("role"), role)
                band = QComboBox()
                band.addItem("any", None)
                for b in VALID_BANDS:
                    band.addItem(b, b)
                band.setCurrentIndex(max(0, band.findData(s.band)))
                band.currentIndexChanged.connect(
                    lambda _i, r=row, w=band: self._on_sensor_combo(r, "band", w.currentData()))
                self.sensor_table.setCellWidget(row, SENSOR_COLUMNS.index("band"), band)
        finally:
            self._loading_sensors = False
        self._sync_chrome()

    def _refresh_walk_sources(self) -> None:
        # Keep the user's choice, unless "Manual entry" was only selected
        # because no mobile sensor existed yet.
        cur = (self.walk_source_combo.currentData()
               if self.walk_source_combo.count() > 1 else None)
        self.walk_source_combo.blockSignals(True)
        self.walk_source_combo.clear()
        for s in (self._survey.sensors if self._survey else []):
            if s.role == "mobile":
                self.walk_source_combo.addItem(f"{s.sensor_id} ({s.host or 'no host'})",
                                               s.sensor_id)
        self.walk_source_combo.addItem(MANUAL_SOURCE, MANUAL_SOURCE)
        idx = self.walk_source_combo.findData(cur)
        self.walk_source_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.walk_source_combo.blockSignals(False)

    def _observed_bands(self) -> dict[str, set]:
        out: dict[str, set] = {}
        for s in (self._survey.samples if self._survey else []):
            out.setdefault(normalize_bssid(s.bssid), set()).add(s.band)
        return out

    def _refresh_targets(self) -> None:
        sf = self._survey
        targets = sf.targets if sf else []
        points = group_points(sf.samples) if sf else []
        by_bssid: dict[str, list] = {}
        for p in points:
            by_bssid.setdefault(p.bssid, []).append(p)
        ap_ids = [ap.id for ap in self._floor.aps] if self._floor else []
        _drop_cell_widgets(self.target_table)
        self.target_table.setRowCount(len(targets))
        for row, t in enumerate(targets):
            pts = by_bssid.get(normalize_bssid(t.bssid), [])
            bands = sorted({p.band for p in pts})
            chans = sorted({p.channel for p in pts if p.channel is not None})
            med = (sorted(p.rssi_dbm for p in pts)[len(pts) // 2] if pts else None)
            vals = (t.bssid, t.ssid, ", ".join(bands), ", ".join(map(str, chans)),
                    "" if med is None else f"{med:.1f}", str(len(pts)))
            for col, v in enumerate(vals):
                self.target_table.setItem(row, col, QTableWidgetItem(v))
            combo = QComboBox()
            combo.addItem(_UNMAPPED, None)
            for a in ap_ids:
                combo.addItem(a, a)
            if t.ap_id and combo.findData(t.ap_id) < 0:
                combo.addItem(f"{t.ap_id} (not on floor)", t.ap_id)
            combo.setCurrentIndex(max(0, combo.findData(t.ap_id)))
            combo.currentIndexChanged.connect(
                lambda _i, b=t.bssid, w=combo: self.set_target_ap(b, w.currentData()))
            self.target_table.setCellWidget(row, TARGET_COLUMNS.index("ap"), combo)
        self._refresh_walk_targets()
        self._sync_chrome()

    def _refresh_walk_targets(self) -> None:
        """Walk target choices: every known BSSID (mapped first)."""
        targets = self._survey.targets if self._survey else []
        cur = self._walk_target()
        self.walk_target_combo.blockSignals(True)
        self.walk_target_combo.clear()
        for t in sorted(targets, key=lambda t: (t.ap_id is None, t.bssid)):
            label = f"{t.bssid}" + (f" → {t.ap_id}" if t.ap_id else "") + \
                    (f" ({t.ssid})" if t.ssid else "")
            self.walk_target_combo.addItem(label, normalize_bssid(t.bssid))
        if cur:
            idx = self.walk_target_combo.findData(cur)
            if idx >= 0:
                self.walk_target_combo.setCurrentIndex(idx)
            else:
                self.walk_target_combo.setEditText(cur)
        self.walk_target_combo.blockSignals(False)
        self._sync_walk_band()

    def _refresh_proposal(self) -> None:
        prop = self._proposal
        rows: list[tuple] = []
        if prop is not None:
            fitted = {(m, b): d for m, bands in prop.material_deltas_db.items()
                      for b, d in bands.items()}
            clamped = set(prop.clamped)
            for key in sorted(set(fitted) | set(prop.insufficient)):
                m, b = key
                n = prop.support.get(key, 0)
                if key in fitted:
                    status = "clamped" if f"{m}@{b}" in clamped else "fitted"
                    rows.append((m, b, f"{fitted[key]:+.2f}", str(n), status))
                else:
                    rows.append((m, b, "0.00", str(n),
                                 f"insufficient samples (< {self.config['min_samples']})"))
        self.proposal_table.setRowCount(len(rows))
        for r, vals in enumerate(rows):
            for c, v in enumerate(vals):
                self.proposal_table.setItem(r, c, QTableWidgetItem(v))
        self.fit_summary.setVisible(prop is not None)
        if prop is None:
            self.stats_label.setText("")
            self.diag_label.setText("")
        else:
            st = prop.stats
            before, after = st["rmse_before_db"], st["rmse_applied_db"]
            self._tile_points.set(str(st["n_points"]))
            self._tile_before.set(f"{before:.1f} dB")
            self._tile_after.set(f"{after:.1f} dB",
                                 "good" if after < before - 0.05
                                 else "bad" if after > before + 0.05 else "")
            excl = ", ".join(f"{k} {v}" for k, v in sorted(st["excluded_by_reason"].items()))
            self.stats_label.setText(
                f"{st['n_points']} point(s) fitted"
                + (f", excluded: {excl}" if excl else "")
                + f". RMSE before {st['rmse_before_db']:.2f} dB → applied "
                  f"{st['rmse_applied_db']:.2f} dB (full model {st['rmse_fit_db']:.2f}); "
                  f"MAE {st['mae_before_db']:.2f} → {st['mae_applied_db']:.2f} dB.")
            diag = [f"receiver {k}: {v + 0.0:+.1f} dB" for k, v in sorted(prop.receiver_offsets_db.items())]
            diag += [f"AP {k}: {round(v, 1) + 0.0:+.1f} dB" for k, v in sorted(prop.ap_offsets_db.items())]
            warn = st.get("warnings") or []
            self.diag_label.setText(
                ("Offsets (diagnostic, not applied): " + "; ".join(diag) if diag else "")
                + (("\n⚠ " + "\n⚠ ".join(warn)) if warn else ""))
        project = self._project_getter()
        cal = getattr(project, "rf_calibration", None) if project is not None else None
        if cal:
            n = sum(len(v) for v in cal.get("material_deltas_db", {}).values())
            self.applied_label.setText(
                f"✓ Applied: {n} material×band delta(s) from floor "
                f"{cal.get('source_floor_id', '?')} · {_nice_time(cal.get('applied_at'))}")
            self.applied_label.setProperty("state", "on")
        else:
            self.applied_label.setText("Applied: none (raw catalog losses).")
            self.applied_label.setProperty("state", "off")
        _repolish(self.applied_label)
        self._sync_chrome()

    def _refresh_buttons(self) -> None:
        busy = self.busy
        have = self._survey is not None
        for w in (self.add_sensor_button, self.remove_sensor_button):
            w.setEnabled(have and not busy)
        fixed = bool(self.checked_fixed_sensors()) if have else False
        self.collect_button.setEnabled(have and fixed and not busy)
        self.collect_button.setToolTip(
            "" if fixed else "needs a checked fixed sensor with host and X/Y")
        self.stop_button.setEnabled(busy)
        ok, why = self.can_fit()
        self.fit_button.setEnabled(ok and not busy)
        self.fit_button.setToolTip(why)
        can_apply = self._proposal is not None and not self._proposal.is_empty()
        self.apply_button.setEnabled(can_apply)
        self.apply_button.setToolTip("" if can_apply else "fit with enough points first")
        project = self._project_getter()
        self.clear_cal_button.setEnabled(
            project is not None and getattr(project, "rf_calibration", None) is not None)
        self.walk_button.setEnabled(have and self._canvas is not None)

    def receiver_offsets(self) -> dict[str, float]:
        """Per-receiver gain offsets from the latest fit, else the applied
        calibration (used to de-bias the residual display)."""
        if self._proposal is not None:
            return dict(self._proposal.receiver_offsets_db)
        project = self._project_getter()
        cal = getattr(project, "rf_calibration", None) if project is not None else None
        return dict((cal or {}).get("receiver_offsets_db") or {})

    def measured_point_dicts(self) -> list[dict]:
        """Survey points for the canvas layer, with residuals vs the CURRENT
        prediction (calibrated when a calibration is applied), minus the
        fitted receiver gain of each point's source when one is known."""
        if self._survey is None or self._floor is None:
            return []
        rx = self.receiver_offsets()
        points = group_points(self._survey.samples)
        evals = None
        if self.color_mode_combo.currentData() == "residual":
            try:
                evals = evaluate_points(self._floor, points, self._survey.target_map(),
                                        material_losses=self.current_material_losses())
            except ValueError:
                evals = None
        out = []
        for k, p in enumerate(points):
            ev = evals[k] if evals is not None else None
            res = ev.residual_db if ev else None
            if res is not None:
                res -= rx.get(p.source, 0.0)
            out.append({"x_ft": p.x_ft, "y_ft": p.y_ft, "rssi_dbm": p.rssi_dbm,
                        "residual_db": res,
                        "predicted_dbm": ev.predicted_dbm if ev else None,
                        "label": f"{p.bssid} {p.band} GHz ({p.source})"
                                 + (f" — {ev.excluded}" if ev and ev.excluded else "")})
        return out

    def refresh_measured(self) -> None:
        if self._canvas is None:
            return
        self._canvas.set_measured_points(self.measured_point_dicts(),
                                         self.color_mode_combo.currentData() or "rssi")

    def _status(self, msg: str) -> None:
        self.status_label.setText(msg)
        self.status_label.setVisible(bool(msg))
        self.status_message.emit(msg)
