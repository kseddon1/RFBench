# SPDX-License-Identifier: MIT
"""RFBench M3 — offscreen heatmap render for the VLM loop (goal spec §10 step 1).

``render_heatmap_png(canvas_view) -> bytes`` produces a PNG of the canvas's
current **heatmap layer** at canvas (viewport) resolution. It is safe under
``QT_QPA_PLATFORM=offscreen``: the M2 canvas heatmap path (``CanvasView
.render_heatmap``) builds a plain ``QPixmap`` item; this module reads that
pixmap back, scales it to the viewport size, and encodes PNG bytes via a
``QBuffer`` — no display, no window needed.

Design notes
------------
* The heatmap layer is addressed through ``CanvasView._layer_items["heatmap"]``
  (the canvas is M2-stable and read-only for this module). When the layer has
  no items (no tensor rendered, or ``clear_heatmap()``), the render is a valid
  transparent PNG at viewport size — an honest "no heatmap" frame for the VLM
  loop rather than an error.
* ``QImage -> PNG`` goes through ``QImage.save(QBuffer, "PNG")``; the encoded
  bytes are returned as ``bytes`` (QByteArray copy).
* Qt lives in ``rfbui/`` ONLY (hard rule); this module is imported lazily by
  tests at run time, never at pytest collection time.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QBuffer, QIODevice, Qt
from PyQt6.QtGui import QImage

__all__ = ["render_heatmap_png", "render_heatmap_qimage", "image_to_png_bytes"]


def image_to_png_bytes(image: QImage) -> bytes:
    """Encode a QImage as PNG bytes via QBuffer (offscreen-safe)."""
    if image.isNull():
        raise ValueError("cannot encode a null QImage as PNG")
    buffer = QBuffer()
    if not buffer.open(QIODevice.OpenModeFlag.WriteOnly):
        raise RuntimeError("failed to open QBuffer for PNG encoding")
    try:
        ok = image.save(buffer, "PNG")
        data = bytes(buffer.data())
    finally:
        buffer.close()
    if not ok or not data:
        raise RuntimeError("QImage.save failed to produce PNG bytes")
    return data


def render_heatmap_qimage(canvas_view) -> QImage:
    """Heatmap layer as a QImage scaled to the canvas viewport size.

    Returns a transparent image of the viewport size when the heatmap layer is
    empty (nothing rendered yet / cleared), so callers always get a usable
    frame at canvas resolution.
    """
    if canvas_view is None:
        raise TypeError("canvas_view is required")
    viewport = canvas_view.viewport()
    size = viewport.size()
    if size.width() <= 0 or size.height() <= 0:
        raise ValueError(
            "canvas viewport has no size; resize/show the canvas before rendering"
        )

    image: Optional[QImage] = None
    layer_items = getattr(canvas_view, "_layer_items", {}) or {}
    for item in layer_items.get("heatmap", []):
        pixmap = item.pixmap()
        if pixmap is not None and not pixmap.isNull():
            image = pixmap.toImage()
            break

    if image is None or image.isNull():
        image = QImage(size, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
    else:
        # Canvas resolution: scale the (grid_y, grid_x) heatmap to the viewport.
        image = image.scaled(
            size,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    return image


def render_heatmap_png(canvas_view) -> bytes:
    """Offscreen PNG (bytes) of the current heatmap layer at canvas resolution.

    Spec §10 step 1 of the VLM loop: the render handed to the (multimodal)
    proposer. Works headless under ``QT_QPA_PLATFORM=offscreen``.
    """
    return image_to_png_bytes(render_heatmap_qimage(canvas_view))
