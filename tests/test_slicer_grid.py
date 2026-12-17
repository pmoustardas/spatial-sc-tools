"""The slicer's grid follows its inputs (no "Preview grid" button), and the message boxes of
the widgets are single-spaced, with a gap only where the kind of message changes."""

import numpy as np
import pytest
import tifffile
from conftest import status_text
from shapely.geometry import box

from spatial_sc_tools.widgets import (
    MAX_GRID_DRAWN,
    MESSAGE_COLORS,
    PolygonEditor,
    _bbox_widget,
    _ImageSlicer,
    _messages_html,
)


def _slide(path, width=400, height=300):
    tifffile.imwrite(path, np.zeros((height, width, 3), np.uint8), photometric="rgb")
    return path


def _crop_names(tmp_path):
    return sorted(p.name for p in (tmp_path / "processed microscopy images").glob("*.tif"))


def test_no_preview_button_and_inputs_update_while_typing(tmp_path):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), min_box_px=10)
    descriptions = [getattr(w, "description", "") for w in slicer.ui.children[3].children]
    assert "Preview grid" not in descriptions
    for w in (slicer.nx_widget, slicer.ny_widget, slicer.tilew_widget, slicer.tileh_widget):
        assert w.continuous_update


def test_grid_follows_the_inputs(tmp_path):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), default_grid=2, min_box_px=10)
    slicer.mode.value = "Slice"
    assert len(slicer.grid_lines[0].get_segments()) == 3 + 3
    assert "Grid: 2 x 2 = 4 crop(s) of 200 x 150 px" in status_text(slicer.status)
    slicer.nx_widget.value = 3  # no button: drawn at once
    assert len(slicer.grid_lines[0].get_segments()) == 4 + 3
    assert "3 x 2 = 6 crop(s) of 133-134 x 150 px" in status_text(slicer.status)
    slicer.slice_choice.value = "Define slice size"  # switching also redraws
    slicer.tilew_widget.value, slicer.tileh_widget.value = 150, 300
    assert "3 x 1 = 3 crop(s) of 100-150 x 300 px" in status_text(slicer.status)


def test_save_uses_the_inputs_as_they_are_now(tmp_path):
    """Save uses the grid of the current inputs, not of the last preview."""
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), default_grid=2, min_box_px=10)
    slicer.mode.value = "Slice"
    slicer.nx_widget.value = 4
    assert slicer._on_save_clicked(None)
    assert len(_crop_names(tmp_path)) == 4 * 2
    assert "s_cropped (300 x 150).tif" in _crop_names(tmp_path)


def test_large_grids_counted_not_drawn(tmp_path):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), min_box_px=10)
    slicer.mode.value = "Slice"
    slicer.nx_widget.value = MAX_GRID_DRAWN  # still drawn
    assert len(slicer.grid_lines[0].get_segments()) == MAX_GRID_DRAWN + 1 + 5
    slicer.nx_widget.value = MAX_GRID_DRAWN + 1
    assert slicer.grid_lines == []
    text = status_text(slicer.status)
    assert f"{MAX_GRID_DRAWN + 1} x 4 = {4 * (MAX_GRID_DRAWN + 1)} crop(s)" in text
    assert "not drawn" in text


def test_y_up_note_stays_when_the_grid_changes(tmp_path):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), y_direction="up", min_box_px=10)
    slicer.mode.value = "Slice"
    slicer.ny_widget.value = 3
    assert "y_direction up is for display only" in status_text(slicer.status)


def test_messages_html_blocks():
    one = _messages_html([("a", "plain"), ("b", "plain")])
    assert one.count("<div") == 1 and "a<br>b" in one and "line-height:1.35" in one
    two = _messages_html([("a", "plain"), ("w", "warning"), ("v", "warning")])
    assert two.count("<div") == 2 and two.count("margin-top") == 1  # a gap where the kind changes
    assert f"color:{MESSAGE_COLORS['warning']}'>&#9888; w</span><br><span" in two


def test_instructions_are_plain(tmp_path):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), min_box_px=10)
    assert "Define box: drag" in slicer.status.value and "color:" not in slicer.status.value
    _slide(tmp_path / "b.tif")
    result = _bbox_widget(tmp_path, "b.tif", "single", 500, (4, 4), min_box_px=10)
    hint = [w.value for w in result.widget.children if "Click-drag" in str(getattr(w, "value", ""))]
    assert hint and "color:" not in hint[0]
    ed = PolygonEditor(polygons=[("a", box(0, 0, 10, 10))], img=np.zeros((50, 50, 3), np.uint8))
    ed._mode.index = 1
    ed._snap.index = len(ed._snap.options) - 1
    assert "color:" not in ed._help.value


def test_large_grid_saved_only_after_a_second_click(tmp_path):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), min_box_px=10)
    slicer.mode.value = "Slice"
    slicer.nx_widget.value, slicer.ny_widget.value = 21, 10  # 210 crops
    assert not slicer._on_save_clicked(None)
    assert "210 crops (more than 200)" in status_text(slicer.status)
    assert _crop_names(tmp_path) == []
    slicer.ny_widget.value = 11  # changed: asked again
    assert not slicer._on_save_clicked(None) and _crop_names(tmp_path) == []
    assert slicer._on_save_clicked(None)  # the same numbers again: saved
    assert len(_crop_names(tmp_path)) == 21 * 11
    slicer.nx_widget.value, slicer.ny_widget.value = 20, 10  # 200: no question
    assert slicer._on_save_clicked(None)


def test_saving_line_removed_when_done(tmp_path, monkeypatch):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), min_box_px=10)
    slicer.mode.value = "Slice"
    assert slicer._on_save_clicked(None)
    text = status_text(slicer.status)
    assert "Saving" not in text and text.lstrip().startswith("Saved 16 crop(s)")
    from spatial_sc_tools import widgets as module

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module, "_save_crops", fail)
    assert not slicer._on_save_clicked(None)
    text = status_text(slicer.status)
    assert "Saving" not in text and "Save failed: OSError: disk full" in text


def test_save_button_named_by_mode(tmp_path):
    slicer = _ImageSlicer(_slide(tmp_path / "s.tif"), min_box_px=10)
    assert slicer.save_btn.description == "Save crop"
    slicer.mode.value = "Slice"
    assert slicer.save_btn.description == "Save crops"
    slicer.mode.value = "Define box"
    assert slicer.save_btn.description == "Save crop"


def test_local_scaling_noted(tmp_path):
    path = tmp_path / "fluo.tif"
    tifffile.imwrite(path, np.arange(300 * 400, dtype=np.uint16).reshape(300, 400))
    local = _ImageSlicer(path, intensity_scaling="local", min_box_px=10)
    assert "Local intensity scaling" in status_text(local.status)
    assert f"color:{MESSAGE_COLORS['warning']}'>&#9888; Local" in local.status.value
    local.mode.value = "Slice"
    assert "Local intensity scaling" in status_text(local.status)  # under every mode message
    assert "Local intensity" not in status_text(_ImageSlicer(path, min_box_px=10).status)
    rgb = _ImageSlicer(_slide(tmp_path / "s.tif"), intensity_scaling="local", min_box_px=10)
    assert "Local intensity" not in status_text(rgb.status)  # 8-bit: saved as it is


def test_y_up_grid_starts_at_the_top_left_of_the_view(tmp_path):
    """With y upwards the grid starts at the view's top left (the image's
    last row), so the smaller remainder row is at the bottom of the view (the image's top)."""
    down = _ImageSlicer(_slide(tmp_path / "s.tif", 400, 300), min_box_px=10)
    up = _ImageSlicer(tmp_path / "s.tif", y_direction="up", min_box_px=10)
    for slicer in (down, up):
        slicer.mode.value = "Slice"
        slicer.slice_choice.value = "Define slice size"
        slicer.tilew_widget.value, slicer.tileh_widget.value = 150, 140
    assert down._grid_edges()[1] == [0, 140, 280, 300]  # y down: unchanged
    assert down._grid_boxes()[0] == (0, 140, 0, 150) and down._grid_boxes()[-1] == (
        280,
        300,
        300,
        400,
    )
    assert up._grid_edges()[1] == [0, 20, 160, 300]  # remainder (20 px) at the image top
    boxes = up._grid_boxes()
    assert boxes[0] == (160, 300, 0, 150)  # first: the view's top left (image bottom left)
    assert boxes[-1] == (0, 20, 300, 400)  # last, smaller: the view's bottom right
    assert up._grid_edges()[0] == down._grid_edges()[0]  # columns unchanged
    assert up._on_save_clicked(None)
    assert "s_cropped (0 x 160).tif" in _crop_names(tmp_path)
    up.slice_choice.value = "Define subdivisions"  # mirrored the same way
    up.ny_widget.value = 7  # 300 = 43 * 6 + 42: the larger parts at the view's top
    assert up._grid_edges()[1] == [0, 42, 85, 128, 171, 214, 257, 300]


def test_grid_limits_are_arguments(tmp_path):
    slicer = _ImageSlicer(
        _slide(tmp_path / "s.tif"), min_box_px=10, max_grid_drawn=5, confirm_crops_above=None
    )
    slicer.mode.value = "Slice"
    slicer.nx_widget.value = 6  # over max_grid_drawn: counted, not drawn
    assert slicer.grid_lines == [] and "more than 5 parts" in status_text(slicer.status)
    slicer.nx_widget.value, slicer.ny_widget.value = 21, 11  # 231 crops: not asked (None)
    assert slicer._on_save_clicked(None) and len(_crop_names(tmp_path)) == 231
    with pytest.raises(ValueError, match="max_grid_drawn"):
        _ImageSlicer(tmp_path / "s.tif", min_box_px=10, max_grid_drawn=0)
