"""The widgets check their inputs before asking for widget mode (a wrong input gives its
own error, not "needs %matplotlib widget"), and draw_bboxes' offset
boxes follow each keystroke."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.widgets import _bbox_widget


def test_input_errors_come_first_in_inline_mode(tmp_path):
    """Plots are inline (Agg) here: a wrong input gives its own error, no figure is made."""
    tifffile.imwrite(tmp_path / "tiny.tif", np.zeros((60, 80, 3), np.uint8), photometric="rgb")
    with pytest.raises(ValueError, match="too small for boxes"):
        sst.draw_bboxes("", "tiny.tif")
    with pytest.raises(ValueError, match="mode must be"):
        sst.draw_bboxes("", "tiny.tif", mode="several")
    stack = np.zeros((3, 50, 60), np.uint16)
    with pytest.raises(ValueError, match="colours for"):
        sst.choose_channels(stack, channels=[0, 1], colors=["red"])
    with pytest.raises(TypeError):
        sst.edit_polygons(polygons=sst.polygons_to_geodataframe([("a", box(0, 0, 5, 5))]))
    assert plt.get_fignums() == []
    # right inputs: widget mode is asked for
    with pytest.raises(RuntimeError, match="matplotlib widget"):
        sst.choose_channels(stack)
    assert plt.get_fignums() == []


def test_offset_boxes_update_while_typing(tmp_path):
    tifffile.imwrite(tmp_path / "u.tif", np.zeros((300, 400, 3), np.uint8), photometric="rgb")
    result = _bbox_widget(tmp_path, "u.tif", "single", 500, (4, 4))
    stack, boxes = [result.widget], []
    while stack:
        w = stack.pop()
        stack.extend(getattr(w, "children", ()))
        if getattr(w, "description", "").startswith("Offset"):
            boxes.append(w)
    assert len(boxes) == 2 and all(b.continuous_update for b in boxes)


def test_settings_as_arguments(tmp_path):
    """Options as arguments: box_margin, zoom_step, and the
    editor's pick_tolerance_px, max_undo, context_max_polygons, hole_gap_px."""
    from spatial_sc_tools.widgets import PolygonEditor, _ImageSlicer

    tifffile.imwrite(tmp_path / "u.tif", np.zeros((300, 400, 3), np.uint8), photometric="rgb")
    slicer = _ImageSlicer(tmp_path / "u.tif", min_box_px=10, box_margin=0.1)
    assert slicer._margin_t == pytest.approx(0.1 * max(slicer.thumb_W, slicer.thumb_H))
    result = _bbox_widget(tmp_path, "u.tif", "single", 500, (4, 4), box_margin=0.1, zoom_step=4)
    assert result._selector.ax.get_xlim()[0] == pytest.approx(-40)  # 10 % of 400
    ed = PolygonEditor(
        polygons=[("a", box(0, 0, 10, 10))], pick_tolerance_px=3, zoom_step=3, max_undo=2,
        hole_gap_px=5,
    )  # fmt: skip
    assert (ed._pick_px, ed._zoom_step, ed._max_undo, ed._hole_gap_px) == (3, 3, 2, 5)
    for _ in range(4):
        ed._push_undo()
    assert len(ed._undo) == 2
    (x0, x1) = ed.ax.get_xlim()
    ed._zoom(1 / 3)
    assert ed.ax.get_xlim()[1] - ed.ax.get_xlim()[0] == pytest.approx((x1 - x0) / 3)
    assert "within 3 screen pixels" in ed._snap.tooltips[1]
    for bad in ({"zoom_step": 1}, {"pick_tolerance_px": 0}, {"max_undo": 0}, {"hole_gap_px": -1}):
        with pytest.raises(ValueError):
            PolygonEditor(polygons=[("a", box(0, 0, 10, 10))], **bad)
