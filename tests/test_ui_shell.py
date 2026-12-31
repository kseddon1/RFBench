# SPDX-License-Identifier: MIT
"""RFBench M5 application-shell tests (tests/test_ui_shell.py, Agent L).

IMPORT DISCIPLINE: this module must NOT import PyQt6 at module level —
pytest imports every test module at COLLECTION time, and engine tests in
the same process assert ``"PyQt6" not in sys.modules``; a module-level Qt
import would poison them. Qt + rfbui symbols bind at test RUN time via the
autouse ``_qt`` fixture (same pattern as tests/test_ui_export.py /
tests/test_ui_main.py).

Covered per the pinned M5 contract:
- File menu actions exist with pinned objectNames/texts, in order; triggering
  new_project_action yields a 1-floor project in the floor switcher.
- Tool palette: nine checkable actions in exclusive QActionGroup; check state
  tracks ``canvas.tool``; clicking each tool action sets it.
- Save→open bundle round-trip through rfbengine.bundle (picker helpers are
  monkeypatched, never QFileDialog).
- Import Floor-Plan Image sets the floor image and does NOT invoke dispatcher
  callbacks (count unchanged).
- export_action opens a MODELESS ExportDialog with the project set;
  AntennaManagerPanel and WallObstacleManagerPanel are docked in the LEFT area
  (v1.6+: replaces the removed Algorithm Optimization tab).
"""

import os

import pytest

# Qt-dependent names, bound at test RUN time (see module docstring).
Qt = None
QApplication = None
QDockWidget = None
MainWindow = None
Tool = None
DirtyDispatcher = None
AntennaManagerPanel = None
WallObstacleManagerPanel = None
QAction = None
main_module = None  # rfbui.main — target for picker-helper monkeypatching


@pytest.fixture(autouse=True)
def _qt():
    """Bind Qt + rfbui names into this module at runtime."""
    global Qt, QApplication, QDockWidget, MainWindow, Tool
    global DirtyDispatcher, AntennaManagerPanel, WallObstacleManagerPanel, QAction, main_module
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import Qt as _Qt
    from PyQt6.QtGui import QAction as _QA2
    from PyQt6.QtWidgets import QApplication as _QA
    from PyQt6.QtWidgets import QDockWidget as _QDW
    from rfbui.canvas import Tool as _T
    from rfbui.dispatcher import DirtyDispatcher as _DD
    from rfbui.main import MainWindow as _MW
    from rfbui.antenna_panel import AntennaManagerPanel as _AMP
    from rfbui.wall_obstacle_panel import WallObstacleManagerPanel as _WOMP
    import rfbui.main as _mm

    app = _QA.instance() or _QA([])
    Qt, QApplication, QDockWidget = _Qt, _QA, _QDW
    MainWindow, Tool = _MW, _T
    DirtyDispatcher = _DD
    AntennaManagerPanel, WallObstacleManagerPanel = _AMP, _WOMP
    QAction, main_module = _QA2, _mm
    yield


# ------------------------------------------------------------------- helpers


def find_action(window, object_name):
    """Locate a QAction by objectName anywhere in the window's children."""
    for action in window.findChildren(QAction):
        if action.objectName() == object_name:
            return action
    raise AssertionError(f"no action with objectName {object_name!r}")


def file_menu_actions(window):
    """The &File menu's actions (separators excluded)."""
    menus = window.menuBar().actions()
    assert len(menus) == 1, "contract: one &File menu"
    menu = menus[0].menu()
    assert menu is not None
    assert menu.objectName() == "file_menu"
    return [a for a in menu.actions() if not a.isSeparator()]


def make_png(path, size=(8, 8), color=(51, 102, 204)):
    """Tiny real PNG via Pillow (installed); returns the path string."""
    from PIL import Image

    Image.new("RGB", size, color).save(str(path), format="PNG")
    return str(path)


def make_floor(floor_id="f1", name="Floor 1"):
    from rfbengine.floor import Calibration, FloorDesign, ViewState

    return FloorDesign(
        floor_id=floor_id, name=name,
        calibration=Calibration(width_px=400, height_px=300,
                                feet_per_pixel=0.25, image_sha256="a" * 64),
        view_state=ViewState(),
    )


def make_project(*floors):
    from rfbengine.floor import ProjectDesign

    floors = floors or (make_floor(),)
    return ProjectDesign(site_name="Shell Test Site", floors=list(floors))


def counter_callbacks(marks):
    """Register observation callbacks on a dispatcher AFTER MainWindow wiring."""
    marks["tensor"] = []
    marks["phy"] = 0
    marks["d"].set_callbacks(
        lambda region: marks["tensor"].append(region),
        lambda: marks.__setitem__("phy", marks["phy"] + 1),
    )


# --------------------------------------------------------------- File menu


def test_file_menu_actions_exist_with_pinned_objectnames_and_texts():
    win = MainWindow()
    win.show()
    actions = file_menu_actions(win)
    expected = [
        ("new_project_action", "&New Project"),
        ("open_bundle_action", "&Open Bundle…"),
        ("save_bundle_action", "&Save Bundle"),
        ("save_bundle_as_action", "&Save Bundle As…"),
        ("import_image_action", "&Import Floor-Plan Image…"),
        ("export_action", "&Export…"),
        ("about_action", "&About RFBench…"),
        ("quit_action", "E&xit"),
    ]
    actual = [(a.objectName(), a.text()) for a in actions]
    assert actual == expected
    win.close()


def test_about_dialog_shows_version_copyright_and_mit_license(monkeypatch):
    from PyQt6.QtWidgets import QDialog
    from rfbui.about_dialog import AboutDialog, app_version

    shown = []
    monkeypatch.setattr(QDialog, "exec", lambda self: (shown.append(self), 1)[1])
    win = MainWindow()
    find_action(win, "about_action").trigger()
    assert len(shown) == 1 and isinstance(shown[0], AboutDialog)
    dlg = shown[0]
    assert dlg.copyright_label.text() == "Copyright © 2026 Kirk Seddon"
    assert dlg.version_label.text() == f"Version {app_version()}"
    assert app_version() != "unknown"
    text = dlg.license_view.toPlainText()
    assert text.startswith("MIT License")
    assert "Copyright (c) 2026 Kirk Seddon" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text
    # The dialog shows the repository LICENSE file verbatim.
    import os
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "LICENSE"),
              encoding="utf-8") as fh:
        assert text == fh.read().strip()
    win.close()


def test_new_project_action_yields_one_floor_project():
    win = MainWindow()
    win.show()
    assert win.project is None
    find_action(win, "new_project_action").trigger()
    QApplication.instance().processEvents()
    assert win.project is not None
    assert len(win.project.floors) == 1
    assert win.floor_combo.count() == 1
    assert win.current_floor.name == "Floor 1"
    win.close()


def test_open_bundle_cancel_keeps_state_and_reports(monkeypatch):
    win = MainWindow()
    monkeypatch.setattr(main_module, "_pick_open_bundle",
                        lambda parent=None: "")
    find_action(win, "open_bundle_action").trigger()
    QApplication.instance().processEvents()
    assert win.project is None
    assert "cancel" in win.statusBar().currentMessage().lower()
    win.close()


def test_save_with_no_project_reports_nothing_to_save():
    win = MainWindow()
    win.show()
    find_action(win, "save_bundle_action").trigger()
    QApplication.instance().processEvents()
    assert "nothing to save" in win.statusBar().currentMessage().lower()
    win.close()


# ------------------------------------------------- save → open round-trip


def test_save_open_bundle_round_trip(tmp_path, monkeypatch):
    """Save via the shell's picker, open it back; geometry identical through
    bundle.py's own integrity checks (load_bundle enforces schema + sha)."""
    from rfbengine.floor import APRecord, BandConfig, VALID_BANDS

    source = make_project(make_floor("f1", "Floor 1"), make_floor("f2", "Floor 2"))
    source.floors[0].aps.append(APRecord(
        id="ap-x", name="AP X", enabled=True, x_ft=5.0, y_ft=5.0,
        mounting_height_ft=9.0, rotation_deg=0.0, pattern_plane="azimuth",
        bands={b: BandConfig(enabled=(b == "5"),
                             antenna_id=("omni_dipole_2dbi" if b == "5" else ""),
                             channel=(36 if b == "5" else (1 if b == "2.4" else 5)),
                             width_mhz=20) for b in VALID_BANDS},
        tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
        est_phy_mbps=0.0, channel_source="manual",
    ))
    bundle = str(tmp_path / "roundtrip.wsurvey")

    win = MainWindow(project=source)
    win.show()
    monkeypatch.setattr(main_module, "_pick_save_bundle",
                        lambda parent=None, suggested="": bundle)
    find_action(win, "save_bundle_as_action").trigger()
    QApplication.instance().processEvents()
    assert os.path.exists(bundle)
    assert win.bundle_path == bundle
    win.close()

    # Open it back in a fresh window; Save Bundle (no As) reuses the path.
    win2 = MainWindow()
    monkeypatch.setattr(main_module, "_pick_open_bundle",
                        lambda parent=None: bundle)
    find_action(win2, "open_bundle_action").trigger()
    QApplication.instance().processEvents()

    loaded = win2.project
    assert loaded is not None
    assert loaded.schema_version == "1.3"
    assert loaded.site_name == source.site_name
    assert len(loaded.floors) == 2
    for got, want in zip(loaded.floors, source.floors):
        assert got.floor_id == want.floor_id
        assert got.name == want.name
        assert got.calibration.width_px == want.calibration.width_px
        assert got.calibration.feet_per_pixel == want.calibration.feet_per_pixel
        assert [(w.id, w.points_ft) for w in got.walls] == [
            (w.id, w.points_ft) for w in want.walls
        ]
        assert len(got.aps) == len(want.aps)
    assert win2.floor_combo.count() == 2
    win2.close()

    # Save Bundle with a known bundle_path must not prompt (picker would
    # return "" if it were called and the path was unknown).
    monkeypatch.setattr(main_module, "_pick_save_bundle",
                        lambda parent=None, suggested="": "")
    find_action(win2, "save_bundle_action").trigger()
    QApplication.instance().processEvents()
    assert "cancel" not in win2.statusBar().currentMessage().lower()
    win2.close()


# ------------------------------------------------------------- tool palette


def test_tool_palette_exclusive_group_tracks_canvas_tool():
    win = MainWindow()
    win.show()
    order = [t.value for t in Tool]  # pan, calibrate, wall, obstacle, zone,
    # ap_place, measure, select, erase, survey_stamp (v1.7, appended last)
    assert order == ["pan", "calibrate", "wall", "obstacle", "zone",
                     "ap_place", "measure", "select", "erase", "survey_stamp"]
    actions = [find_action(win, f"tool_{v}") for v in order]
    assert all(a.isCheckable() for a in actions)

    # pan checked by default and tracks canvas.tool
    assert win.canvas.tool == Tool.PAN
    assert actions[0].isChecked()

    # clicking each tool action sets canvas.tool and exclusivity holds
    for value, action in zip(order, actions):
        action.trigger()
        QApplication.instance().processEvents()
        assert win.canvas.tool == Tool(value)
        checked = [a.objectName() for a in actions if a.isChecked()]
        assert checked == [f"tool_{value}"], (
            f"exclusive group violated after triggering tool_{value}"
        )

    # direct canvas.set_tool also syncs the palette (best-effort contract)
    win.canvas.set_tool(Tool.ERASE)
    QApplication.instance().processEvents()
    checked = [a.objectName() for a in actions if a.isChecked()]
    assert checked == ["tool_erase"]
    win.close()


def test_fit_and_unlock_actions_present():
    win = MainWindow()
    win.show()
    fit = find_action(win, "fit_action")
    unlock = find_action(win, "unlock_floor_action")
    assert fit.text() == "Fit"
    assert not fit.isCheckable()
    assert unlock.text() == "Floor Unlocked"
    assert unlock.isCheckable()
    # no floor -> not locked -> action unchecked
    assert not unlock.isChecked()

    # locked floor (ViewState default floor_lock=True) -> checked; triggering
    # unlocks the floor and unchecks the action
    from rfbengine.floor import ViewState

    floor = make_floor("f1", "Floor 1")
    assert floor.view_state.floor_lock is True
    win.set_project(make_project(floor))
    QApplication.instance().processEvents()
    assert win.canvas.floor_locked
    assert unlock.isChecked()
    unlock.trigger()
    QApplication.instance().processEvents()
    assert not win.canvas.floor_locked
    assert not unlock.isChecked()
    win.close()


# -------------------------------------------------------- import image


def test_import_image_sets_floor_image_and_never_dirties(tmp_path, monkeypatch):
    png = make_png(tmp_path / "plan.png")
    monkeypatch.setattr(main_module, "_pick_image_file",
                        lambda parent=None: png)
    marks = {"d": DirtyDispatcher()}
    counter_callbacks(marks)
    win = MainWindow(dispatcher=marks["d"])
    win.show()
    QApplication.instance().processEvents()

    # No project yet: import creates one (floor name = file stem).
    find_action(win, "import_image_action").trigger()
    QApplication.instance().processEvents()
    assert win.project is not None
    assert win.current_floor.name == "plan"
    assert len(win.canvas._layer_items["floor_image"]) == 1

    win.flush_dirty()
    assert marks["tensor"] == []
    assert marks["phy"] == 0

    # Import again onto the existing project: still zero dispatcher marks.
    find_action(win, "import_image_action").trigger()
    QApplication.instance().processEvents()
    win.flush_dirty()
    assert marks["tensor"] == []
    assert marks["phy"] == 0
    win.close()


# ------------------------------------------------- import image → bundle restore


def test_open_bundle_restores_imported_floor_plan(tmp_path, monkeypatch):
    """Import an image, save the bundle, open it back in a fresh window: the
    floor-plan image is restored without reimporting (spec §3 copy-on-import
    restore path)."""
    from rfbengine.bundle import get_floor_plan_bytes

    png = make_png(tmp_path / "plan.png")
    bundle = str(tmp_path / "roundtrip.wsurvey")

    win = MainWindow()
    win.show()
    monkeypatch.setattr(main_module, "_pick_image_file", lambda parent=None: png)
    find_action(win, "import_image_action").trigger()
    QApplication.instance().processEvents()
    assert win.project is not None
    assert len(win.canvas._layer_items["floor_image"]) == 1
    # bytes registered in the bundle asset store at import time
    assert get_floor_plan_bytes(win.project, win.current_floor.floor_id) is not None

    monkeypatch.setattr(
        main_module, "_pick_save_bundle",
        lambda parent=None, suggested="": bundle,
    )
    find_action(win, "save_bundle_as_action").trigger()
    QApplication.instance().processEvents()
    assert os.path.exists(bundle)
    win.close()

    # Open it back in a fresh window: image restored without reimporting.
    win2 = MainWindow()
    monkeypatch.setattr(main_module, "_pick_open_bundle", lambda parent=None: bundle)
    find_action(win2, "open_bundle_action").trigger()
    QApplication.instance().processEvents()

    assert win2.project is not None
    assert len(win2.canvas._layer_items["floor_image"]) == 1
    assert get_floor_plan_bytes(win2.project, win2.current_floor.floor_id) is not None
    win2.close()


# ------------------------------------------------- export dialog / docks


def test_export_action_opens_modeless_dialog_with_project():
    project = make_project()
    win = MainWindow(project=project)
    win.show()
    QApplication.instance().processEvents()

    dlg = win.export_dialog
    assert not dlg.isVisible()
    find_action(win, "export_action").trigger()
    QApplication.instance().processEvents()
    assert dlg.isVisible()
    assert not dlg.isModal()  # modeless per contract
    assert dlg.project() is win.project

    # Project is refreshed on EVERY open (set_project called each time).
    new_project = make_project(make_floor("f9", "Floor 9"))
    win.set_project(new_project)
    QApplication.instance().processEvents()
    assert dlg.project() is not new_project  # stale until reopened
    find_action(win, "export_action").trigger()
    QApplication.instance().processEvents()
    assert dlg.project() is win.project
    win.close()


def test_antenna_and_wall_obstacle_panels_docked_left():
    """v1.6+: ALL docks live in the LEFT area, tabified as one
    sidebar: Layers / APs / Antennas / Walls & Obstacles / Signal Strength.
    The algorithmic optimization tab has been removed."""
    from rfbengine.floor import ProjectDesign

    f1, f2 = make_floor("f1", "Floor 1"), make_floor("f2", "Floor 2")
    win = MainWindow(project=ProjectDesign(site_name="S", floors=[f1, f2]))
    win.show()
    QApplication.instance().processEvents()

    ant_panel = win.antenna_panel
    wo_panel = win.wall_obstacle_panel
    assert isinstance(ant_panel, AntennaManagerPanel)
    assert isinstance(wo_panel, WallObstacleManagerPanel)
    assert isinstance(ant_panel, QDockWidget)
    assert isinstance(wo_panel, QDockWidget)
    assert win.dockWidgetArea(ant_panel) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert win.dockWidgetArea(wo_panel) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert win.dockWidgetArea(win.ap_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert win.dockWidgetArea(win.signal_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    assert win.dockWidgetArea(win.findChild(QDockWidget, "layers_dock")) == \
        Qt.DockWidgetArea.LeftDockWidgetArea

    win.close()
