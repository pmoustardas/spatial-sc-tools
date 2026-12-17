"""Boxes drawn in the slicer and draw_bboxes: a margin around the image where a
drag can end, the box cut to the image and at least min_box_px on each side on release, and
images too small for that refused."""

from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from spatial_sc_tools.widgets import BOX_MARGIN, _bbox_widget, _fit_box_axis, _ImageSlicer


def _at(x, y):
    """A mouse event at (x, y) in data coordinates."""
    return SimpleNamespace(xdata=x, ydata=y)


def _image(path, width, height):
    tifffile.imwrite(path, np.zeros((height, width, 3), np.uint8), photometric="rgb")
    return path


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ((-50, -10, None, -50, -10, 1000, 100), (0, 100)),  # dragged in the margin: from the border
        ((100, 350, None, 100, 350, 1000, 100), (100, 350)),  # long enough: as drawn
        ((500, 520, None, 500, 520, 1000, 100), (500, 600)),  # from the start, as dragged
        ((480, 500, None, 500, 480, 1000, 100), (400, 500)),  # dragged leftwards
        ((970, 1040, None, 970, 1040, 1000, 100), (900, 1000)),  # no room: the other way
        ((200, 230, (200, 400), 400, 230, 1000, 100), (200, 300)),  # resized: fixed edge stays
        ((-50, 150, (100, 300), 200, 0, 1000, 100), (0, 200)),  # moved whole: kept inside
    ],
)
def test_fit_box_axis(args, expected):
    assert _fit_box_axis(*args) == pytest.approx(expected)


def test_slicer_box_rules(tmp_path):
    slicer = _ImageSlicer(_image(tmp_path / "s.tif", 1000, 800))  # preview = image size
    assert slicer.ax.get_xlim()[0] == pytest.approx(-BOX_MARGIN * 1000)  # the margin
    sel = slicer.rect_selector
    sel.extents = (-50, -10, 100, 350)  # dragged from (-50, 100) to (-10, 350)
    slicer._on_box_select(_at(-50, 100), _at(-10, 350))
    assert slicer._selected_box() == (100, 350, 0, 100)  # (top, bottom, left, right)
    assert sel.extents == pytest.approx((0, 100, 100, 350))  # the box shown as it will be saved
    sel.extents = (0, 30, 100, 350)  # the right edge pulled in past the minimum
    slicer._on_box_select(_at(100, 200), _at(30, 200))
    assert slicer._selected_box() == (100, 350, 0, 100)
    sel.extents = (950, 1020, 700, 820)  # to the corner, released in the margin
    slicer._on_box_select(_at(950, 700), _at(1020, 820))
    assert slicer._selected_box() == (700, 800, 900, 1000)  # reaches the image's edges exactly
    slicer._on_save_clicked(None)
    (path,) = slicer.saved_paths
    assert tifffile.imread(path).shape[:2] == (100, 100)


def test_slicer_refuses_too_small_images(tmp_path):
    with pytest.raises(ValueError, match="too small for boxes: s.tif is 80 x 300 px"):
        _ImageSlicer(_image(tmp_path / "s.tif", 80, 300))
    _ImageSlicer(_image(tmp_path / "t.tif", 80, 300), min_box_px=50)  # smaller minimum: fine


def test_draw_bboxes_box_rules(tmp_path):
    _image(tmp_path / "a.tif", 600, 400)
    result = _bbox_widget(tmp_path, "a.tif", "single", 1000, (6, 4))
    sel = result._selector
    assert sel.ax.get_xlim()[0] == pytest.approx(-BOX_MARGIN * 600)
    sel.extents = (-50, -10, 100, 350)
    sel.onselect(_at(-50, 100), _at(-10, 350))
    assert sel.extents == pytest.approx((0, 100, 100, 350))


def test_draw_bboxes_leaves_out_small_images(tmp_path):
    _image(tmp_path / "big.tif", 600, 400)
    _image(tmp_path / "small.tif", 60, 400)
    result = _bbox_widget(tmp_path, None, "single", 1000, (6, 4))
    status = [
        w for w in result.widget.children if hasattr(w, "value") and "Left out" in str(w.value)
    ]
    assert status and "small.tif" in status[0].value
    with pytest.raises(ValueError, match="too small for boxes: small.tif is 60 x 400 px"):
        _bbox_widget(tmp_path, "small.tif", "single", 1000, (6, 4))
