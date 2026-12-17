"""Finishing the interactive widgets: closed, memory freed, back to inline plots."""

import ipywidgets as widgets
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import tifffile
from shapely.geometry import box

from spatial_sc_tools import widgets as _widgets_module
from spatial_sc_tools.widgets import PolygonEditor, _bbox_widget, _ImageSlicer


class FakeShell:
    def __init__(self):
        self.magics = []

    def run_line_magic(self, name, line):
        self.magics.append((name, line))


@pytest.fixture
def widget_mode(monkeypatch):
    """Pretend to run in a notebook with `%matplotlib widget`."""
    shell = FakeShell()
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "widget")
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    return shell


def _summary(ui):
    (only,) = ui.children
    assert isinstance(only, widgets.HTML)
    return only.value


def test_back_to_inline(widget_mode):
    assert "inline again" in _widgets_module._back_to_inline()
    assert widget_mode.magics == [("matplotlib", "inline")]


def test_stays_in_widget_mode_while_other_figures_are_open(monkeypatch):
    other = plt.figure()  # opened before pretending to be in a notebook
    shell = FakeShell()
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "widget")
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    assert "still open" in _widgets_module._back_to_inline()
    assert shell.magics == []  # switching would have closed the other figure
    plt.close(other)


def test_no_switch_outside_widget_mode(monkeypatch):
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "agg")
    assert _widgets_module._back_to_inline() == ""


def test_bbox_save_and_finish(tmp_path, widget_mode):
    tifffile.imwrite(tmp_path / "slide.tif", np.zeros((100, 100, 3), np.uint8), photometric="rgb")
    result = _bbox_widget(tmp_path, "slide.tif", "single", 500, (3, 3))
    ui = result.widget
    result._selector.extents = (10, 50, 20, 60)
    result._selector.onselect(None, None)
    (finish,) = [b for b in ui.children if getattr(b, "description", "") == "Save"]
    finish.click()
    assert result.get() == (10, 20, 50, 60)
    assert plt.get_fignums() == []  # figure closed
    assert result.widget is None and result._selector is None  # nothing keeps it alive
    assert "inline again" in _summary(ui)
    assert widget_mode.magics == [("matplotlib", "inline")]


def test_slicer_save_and_finish(tmp_path, tiff_files, widget_mode):
    slicer = _ImageSlicer(tiff_files["plain"])
    slicer.mode.value = "Slice"  # crops from the grid (replaced below)
    slicer._grid_boxes = lambda: [(0, 50, 0, 50)]
    slicer.finish_btn.click()
    assert (tmp_path / "processed microscopy images" / "plain_cropped (0 x 0).tif").is_file()
    assert slicer.img is None and slicer.fig is None
    assert plt.get_fignums() == []
    assert "Cropper finished" in _summary(slicer.ui) and "1 crop(s)" in _summary(slicer.ui)

    # "Save crops" alone keeps the cropper open
    other = _ImageSlicer(tiff_files["plain"], switch_to_inline=False)
    other.mode.value = "Slice"  # crops from the grid (replaced below)
    other._grid_boxes = lambda: [(0, 20, 0, 20)]
    other.save_btn.click()
    assert other.fig is not None and len(other.ui.children) > 1
    plt.close("all")


def test_slicer_finish_needs_something_to_save(tiff_files, widget_mode):
    slicer = _ImageSlicer(tiff_files["plain"])
    slicer.mode.value = "Slice"  # crops from the grid (replaced below)
    slicer._grid_boxes = lambda: []
    slicer.finish_btn.click()
    assert slicer.fig is not None  # nothing saved: still open
    plt.close("all")


def test_editor_done_frees_memory_keeps_result(widget_mode):
    polygons = [("A", box(0, 0, 10, 10)), ("B", box(20, 0, 30, 10))]
    editor = PolygonEditor(polygons=polygons, img=np.zeros((50, 50, 3), np.uint8))
    editor._done_btn.click()
    assert editor.fig is None and editor._img is None and editor._bg is None
    assert plt.get_fignums() == []
    assert [n for n, _ in editor.polygons()] == ["A", "B"]
    assert "Done" in _summary(editor.widget)
    assert widget_mode.magics == [("matplotlib", "inline")]


def test_slicer_session_record_and_close_button(tiff_files, widget_mode):
    """Every crop saved since the cropper opened is counted when it closes (not only those of
    the last save), and "Close without cropping" reads "Close" once something is saved."""
    slicer = _ImageSlicer(tiff_files["plain"])
    assert slicer.close_btn.description == "Close without cropping"
    slicer.mode.value = "Slice"
    slicer._grid_boxes = lambda: [(0, 20, 0, 20)]
    slicer.save_btn.click()  # a TIFF crop
    assert slicer.close_btn.description == "Close"
    slicer.format.value = "jpeg"
    slicer._grid_boxes = lambda: [(0, 40, 0, 40)]  # same corner, larger, as JPEG: another file
    slicer.save_btn.click()
    slicer.save_btn.click()  # the same file again: counted once
    assert len(slicer.saved_paths) == 2
    slicer.close_btn.click()
    assert "The 2 crop(s) saved in this session stay in" in _summary(slicer.ui)


def test_slicer_finish_lists_the_whole_session(tiff_files, widget_mode):
    slicer = _ImageSlicer(tiff_files["plain"])
    slicer.mode.value = "Slice"
    slicer._grid_boxes = lambda: [(0, 20, 0, 20), (20, 40, 0, 20)]
    slicer.save_btn.click()
    slicer._grid_boxes = lambda: [(0, 20, 20, 40)]
    slicer.finish_btn.click()
    summary = _summary(slicer.ui)
    assert "1 crop(s) saved now, 3 in this session" in summary
    assert summary.count("<li>") == 3
