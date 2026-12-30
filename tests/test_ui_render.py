# SPDX-License-Identifier: MIT
"""rfbui/render.py tests (RFBench M3): offscreen heatmap PNG render.

IMPORT DISCIPLINE: this module must NOT import PyQt6 (or rfbui.render /
rfbui.canvas / tests.ui_qapp) at module level. pytest imports every test
module during COLLECTION, and engine tests in the same process assert
``"PyQt6" not in sys.modules``; a collection-time Qt import would fail them.
Qt symbols are bound lazily by the autouse ``_qt`` fixture at test RUN time
(same pattern as tests/test_ui_apmodel.py).
"""

import os

import numpy as np
import pytest

from rfbengine.floor import APRecord, BandConfig, Calibration, FloorDesign, VALID_BANDS, ViewState

# Qt-dependent names, bound at test RUN time (see module docstring).
QApplication = None
QImage = None
CanvasView = None
render_heatmap_png = None
render_heatmap_qimage = None
image_to_png_bytes = None


@pytest.fixture(autouse=True)
def _qt():
    """Bind Qt + rfbui names into this module's globals at runtime."""
    global QApplication, QImage, CanvasView
    global render_heatmap_png, render_heatmap_qimage, image_to_png_bytes
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtGui import QImage as _QI
    from PyQt6.QtWidgets import QApplication as _QA
    from rfbui.canvas import CanvasView as _CV
    from rfbui.render import (
        image_to_png_bytes as _I2P,
        render_heatmap_png as _R,
        render_heatmap_qimage as _RQ,
    )

    app = _QA.instance() or _QA([])
    QApplication, QImage, CanvasView = _QA, _QI, _CV
    render_heatmap_png, render_heatmap_qimage = _R, _RQ
    image_to_png_bytes = _I2P
    yield


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def make_floor(fpp: float = 0.25) -> FloorDesign:
    return FloorDesign(
        floor_id="f1",
        name="Floor 1",
        calibration=Calibration(
            width_px=400, height_px=300, feet_per_pixel=fpp,
            image_sha256="a" * 64,
        ),
        view_state=ViewState(),
    )


def _bands() -> dict:
    return {b: BandConfig(enabled=(b == "5"),
                          antenna_id=("omni_dipole_2dbi" if b == "5" else ""),
                          channel=(36 if b == "5" else (1 if b == "2.4" else 5)),
                          width_mhz=20) for b in VALID_BANDS}


def make_ap(ap_id: str = "ap-1", **over) -> APRecord:
    fields = dict(
        id=ap_id, name=f"AP {ap_id}", enabled=True,
        x_ft=10.0, y_ft=10.0, mounting_height_ft=9.0, rotation_deg=0.0,
        pattern_plane="azimuth", bands=_bands(),
        tx_power_dbm=20.0, spatial_streams=2, guard_interval_us=800,
        est_phy_mbps=0.0, channel_source="manual",
    )
    fields.update(over)
    return APRecord(**fields)


def make_canvas(floor=None, size=(400, 300)) -> CanvasView:
    cv = CanvasView(dispatcher=None, undo_stack=None)
    cv.resize(*size)
    cv.show()
    cv.set_floor(floor if floor is not None else make_floor())
    cv.reset_view()
    return cv


# ----------------------------------------------------------------- PNG contract


def test_render_heatmap_png_is_nonempty_png_with_magic():
    """Spec §10 step 1: the VLM loop render is a real PNG, offscreen-safe."""
    floor = make_floor()
    floor.aps.append(make_ap("ap-1", x_ft=50.0, y_ft=50.0))
    cv = make_canvas(floor=floor)
    cv.render_heatmap(np.full((30, 40, 1), -60.0, dtype=float))
    data = render_heatmap_png(cv)
    assert isinstance(data, bytes)
    assert len(data) > 0
    assert data[:8] == PNG_MAGIC


def test_render_heatmap_png_dimensions_match_canvas_resolution():
    """PNG width/height == canvas viewport size (canvas resolution)."""
    cv = make_canvas(size=(320, 240))
    cv.render_heatmap(np.full((12, 16, 2), -55.0, dtype=float))
    data = render_heatmap_png(cv)
    img = QImage()
    assert img.loadFromData(data, "PNG")
    vp = cv.viewport().size()
    assert (img.width(), img.height()) == (vp.width(), vp.height())


def test_render_heatmap_png_matches_m2_grab_smoke_pattern(tmp_path):
    """Same path as tests/test_ui_canvas.py's offscreen grab smoke test:
    calibrated floor + APs + heatmap renders to a saveable PNG file."""
    floor = make_floor(fpp=0.25)
    floor.aps.append(make_ap("ap-1", x_ft=50.0, y_ft=50.0))
    cv = make_canvas(floor=floor)
    cv.render_heatmap(np.full((30, 40, 1), -60.0, dtype=float))
    QApplication.instance().processEvents()
    data = render_heatmap_png(cv)
    out = tmp_path / "heatmap.png"
    out.write_bytes(data)
    assert out.read_bytes()[:8] == PNG_MAGIC
    # Round-trip: the bytes decode back to the same dimensions.
    img = QImage()
    assert img.loadFromData(out.read_bytes(), "PNG")
    assert img.width() == cv.viewport().width()


def test_render_heatmap_png_differs_for_different_tensors():
    """The render reflects the tensor: distinct signals -> distinct PNGs."""
    cv = make_canvas(size=(160, 120))
    cv.render_heatmap(np.full((12, 16, 1), -90.0, dtype=float))
    cold = render_heatmap_png(cv)
    cv.render_heatmap(np.full((12, 16, 1), -20.0, dtype=float))
    hot = render_heatmap_png(cv)
    assert cold != hot
    assert cold[:8] == PNG_MAGIC and hot[:8] == PNG_MAGIC


def test_render_without_heatmap_layer_still_yields_valid_png():
    """No tensor rendered yet -> honest transparent frame at canvas size."""
    cv = make_canvas(size=(200, 150))
    vp = cv.viewport().size()
    data = render_heatmap_png(cv)
    assert data[:8] == PNG_MAGIC
    img = QImage()
    assert img.loadFromData(data, "PNG")
    assert (img.width(), img.height()) == (vp.width(), vp.height())


def test_clear_heatmap_then_render_stays_consistent():
    """clear_heatmap() empties the layer; the next render is a valid frame."""
    cv = make_canvas(size=(120, 90))
    cv.render_heatmap(np.full((9, 12, 1), -50.0, dtype=float))
    cv.clear_heatmap()
    data = render_heatmap_png(cv)
    assert data[:8] == PNG_MAGIC
    cv.render_heatmap(np.full((9, 12, 1), -50.0, dtype=float))
    assert render_heatmap_png(cv)[:8] == PNG_MAGIC


def test_render_heatmap_qimage_returns_qimage():
    cv = make_canvas(size=(100, 80))
    cv.render_heatmap(np.full((8, 10, 1), -60.0, dtype=float))
    img = render_heatmap_qimage(cv)
    assert isinstance(img, QImage)
    assert not img.isNull()
    vp = cv.viewport().size()
    assert (img.width(), img.height()) == (vp.width(), vp.height())


def test_render_rejects_none_canvas():
    with pytest.raises(TypeError):
        render_heatmap_png(None)


def test_render_rejects_zero_sized_viewport():
    from PyQt6.QtCore import QSize

    class _StubCanvas:
        """Canvas duck-type whose viewport has no size."""

        _layer_items = {"heatmap": []}

        def viewport(self):
            class _StubViewport:
                def size(self):
                    return QSize(0, 0)

            return _StubViewport()

    with pytest.raises(ValueError):
        render_heatmap_png(_StubCanvas())


def test_image_to_png_bytes_rejects_null_image():
    with pytest.raises(ValueError):
        image_to_png_bytes(QImage())
