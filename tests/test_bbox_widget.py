"""draw_bboxes widget, driven off-screen: draw a box, click the buttons, read the result."""

import json

import ipywidgets as widgets
import numpy as np
import pytest
import tifffile

import spatial_sc_tools as sst
from spatial_sc_tools.config import CROPS_SUBDIR
from spatial_sc_tools.widgets import _bbox_widget


@pytest.fixture
def crops(tmp_path):
    """Two crops of one slide, at different offsets, listed in a manifest."""
    folder = (
        tmp_path / "processed microscopy images"
    )  # the default crops folder of the project (tmp_path)
    folder.mkdir()
    records = []
    for name, (x, y) in {"a_cropped (100 x 200).tif": (100, 200), "b.tif": (5000, 6000)}.items():
        tifffile.imwrite(folder / name, np.zeros((300, 400, 3), np.uint8), photometric="rgb")
        records.append({"filename": name, "crop_x": x, "crop_y": y})
    (folder / "slide_crops_metadata.json").write_text(json.dumps(records))
    return folder


def _widgets(result):
    """All widgets inside the result's widget, flattened."""
    found, stack = [], [result.widget]
    while stack:
        w = stack.pop()
        found.append(w)
        stack.extend(getattr(w, "children", ()))
    return found


def _button(result, description):
    (button,) = [
        w
        for w in _widgets(result)
        if isinstance(w, widgets.Button) and w.description == description
    ]
    return button


def _draw(result, xmin, xmax, ymin, ymax):
    result._selector.extents = (xmin, xmax, ymin, ymax)
    result._selector.onselect(None, None)


def _status(result):
    return [w for w in _widgets(result) if isinstance(w, widgets.HTML)]


def _buttons(result):
    return [w.description for w in _widgets(result) if isinstance(w, widgets.Button)]


def test_single_one_button_saves_and_closes(crops):
    result = _bbox_widget(crops, "a_cropped (100 x 200).tif", "single", 500, (4, 4))
    assert _buttons(result) == ["Save"]
    _draw(result, 10, 50, 20, 60)
    _button(result, "Save").click()
    assert result.get() == (110, 220, 150, 260)  # offset (100, 200) added
    assert result.widget is None  # closed


def test_offset_follows_the_image_chosen(crops):
    # image_name=None: every image in the folder, in a dropdown
    result = _bbox_widget(crops, None, "single", 500, (4, 4))
    (dropdown,) = _image_dropdown(result)
    dropdown.value = 1  # b.tif, offset (5000, 6000)
    _draw(result, 10, 50, 20, 60)
    _button(result, "Save").click()
    assert result.get() == (5010, 6020, 5050, 6060)
    assert result.source.name == "b.tif"


def test_box_outside_the_image_refused(crops):
    result = _bbox_widget(crops, "b.tif", "single", 500, (4, 4))
    _draw(result, 500, 600, 400, 500)  # image is 400 x 300
    assert any("outside the image" in w.value for w in _status(result))
    _button(result, "Save").click()  # no valid box: closed without a selection
    assert not result.saved and result.closed_without_selection


@pytest.mark.parametrize("mode", ["single", "multiple"])
def test_close_without_a_selection(crops, mode):
    """With nothing drawn (or no region added), the button closes the widget anyway:
    memory freed, a warning in its place, nothing saved."""
    result = _bbox_widget(crops, "b.tif", mode, 500, (4, 4))
    _button(result, "Save" if mode == "single" else "Done & close").click()
    assert result.widget is None and not result.saved and result.closed_without_selection
    assert "closed without a selection" in repr(result)
    with pytest.raises(RuntimeError, match="without a selection"):
        result.get()


def test_multiple_unnamed_box_only_closes_after_the_warning(crops):
    result = _bbox_widget(crops, "b.tif", "multiple", 500, (4, 4))
    _draw(result, 10, 50, 20, 60)  # drawn, never named
    _button(result, "Done & close").click()
    assert result.widget is not None and any("has no name" in w.value for w in _status(result))
    _button(result, "Done & close").click()
    assert result.widget is None and result.closed_without_selection


def test_box_colour(crops):
    result = _bbox_widget(crops, "b.tif", "single", 500, (4, 4), box_color="cyan")
    (colour,) = [
        w for w in _widgets(result)
        if isinstance(w, widgets.Dropdown) and w.description == "Box colour:"
    ]  # fmt: skip
    selector = result._selector
    assert colour.value == "cyan" and selector._selection_artist.get_edgecolor()[:3] == (0, 1, 1)
    colour.value = "white"
    assert selector._selection_artist.get_edgecolor()[:3] == (1, 1, 1)


def _image_dropdown(result):
    return [
        w for w in _widgets(result)
        if isinstance(w, widgets.Dropdown) and w.description == "Image:"
    ]  # fmt: skip


def test_multiple_regions_add_remove_done(crops):
    result = _bbox_widget(crops, "b.tif", "multiple", 500, (4, 4))
    assert sorted(_buttons(result)) == ["Add region", "Done & close", "Remove last"]
    (name_box,) = [w for w in _widgets(result) if isinstance(w, widgets.Text)]

    _draw(result, 10, 50, 20, 60)
    _button(result, "Add region").click()  # no name: refused
    assert not any("<b>" in w.value and "</li>" in w.value for w in _status(result))

    name_box.value = "first"
    _button(result, "Add region").click()
    _draw(result, 100, 150, 100, 150)
    name_box.value = "oops"
    _button(result, "Add region").click()
    _button(result, "Remove last").click()
    _button(result, "Done & close").click()
    assert result.get() == [("first", (5010, 6020, 5050, 6060))]
    assert result.widget is None  # closed


def test_done_adds_a_named_box_not_yet_added(crops):
    result = _bbox_widget(crops, "b.tif", "multiple", 500, (4, 4))
    (name_box,) = [w for w in _widgets(result) if isinstance(w, widgets.Text)]
    _draw(result, 10, 50, 20, 60)
    name_box.value = "first"
    _button(result, "Add region").click()
    _draw(result, 100, 150, 100, 150)
    name_box.value = "second"  # named, but "Add region" not clicked
    _button(result, "Done & close").click()
    assert [n for n, _ in result.get()] == ["first", "second"]
    assert result.widget is None


def test_done_warns_once_about_an_unnamed_box(crops):
    result = _bbox_widget(crops, "b.tif", "multiple", 500, (4, 4))
    (name_box,) = [w for w in _widgets(result) if isinstance(w, widgets.Text)]
    _draw(result, 10, 50, 20, 60)
    name_box.value = "first"
    _button(result, "Add region").click()
    _draw(result, 100, 150, 100, 150)  # no name
    _button(result, "Done & close").click()
    assert not result.saved and result.widget is not None
    assert any("has no name" in w.value for w in _status(result))
    _button(result, "Done & close").click()  # second click: close without it
    assert [n for n, _ in result.get()] == ["first"] and result.widget is None


def test_needs_widget_backend(crops):
    with pytest.raises(RuntimeError, match="matplotlib widget"):
        sst.draw_bboxes(crops, "b.tif")


def _offset_text(result):
    return " ".join(w.value for w in _status(result) if "offset" in w.value.lower())


def _offset_row(result):
    """The row with the two offset boxes (x, y)."""
    (row,) = [
        w
        for w in _widgets(result)
        if isinstance(w, widgets.HBox)
        and w.children
        and all(isinstance(c, widgets.BoundedIntText) for c in w.children)
    ]
    return row


def _offset_boxes(result):
    return list(_offset_row(result).children)


def test_offset_notice_for_original_and_crop(tmp_path, rgb_image):
    from spatial_sc_tools.crops import _save_crops

    tifffile.imwrite(tmp_path / "slide.tif", rgb_image, photometric="rgb")
    (crop,), _ = _save_crops(rgb_image, [(10, 60, 20, 80)], CROPS_SUBDIR, "slide.tif", "test")

    original = _bbox_widget(tmp_path, "slide.tif", "single", 500, (4, 4), min_box_px=10)
    assert "original image" in _offset_text(original)
    assert _offset_row(original).layout.display == "none"  # nothing to enter

    cropped = _bbox_widget(crop.parent, crop.name, "single", 500, (4, 4), min_box_px=10)
    assert "is a crop" in _offset_text(cropped) and "(20, 10)" in _offset_text(cropped)
    _draw(cropped, 0, 10, 0, 10)
    _button(cropped, "Save").click()
    assert cropped.get() == (20, 10, 30, 20)


def test_unknown_offset_entered_by_hand(crops):
    tifffile.imwrite(crops / "unlisted.tif", np.zeros((100, 100, 3), np.uint8), photometric="rgb")
    result = _bbox_widget(crops, "unlisted.tif", "single", 500, (4, 4))
    assert "unknown" in _offset_text(result)
    x_box, y_box = _offset_boxes(result)
    assert _offset_row(result).layout.display != "none"
    x_box.value, y_box.value = 1000, 2000
    _draw(result, 10, 50, 20, 60)
    _button(result, "Save").click()
    assert result.get() == (1010, 2020, 1050, 2060)


def test_offset_from_file_name_shown_for_checking(crops):
    # "a_cropped (100 x 200).tif" is in the manifest; a renamed copy is not
    tifffile.imwrite(
        crops / "renamed_cropped (7 x 9).tif", np.zeros((50, 50, 3), np.uint8), photometric="rgb"
    )
    result = _bbox_widget(
        crops, "renamed_cropped (7 x 9).tif", "single", 500, (4, 4), min_box_px=10
    )
    assert "read from the file name" in _offset_text(result)
    assert [b.value for b in _offset_boxes(result)] == [7, 9]


def test_figure_takes_the_shape_of_each_image(tmp_path):
    # Wide and tall images: the figure fits the image (within figsize), so no empty bands
    # above/below or beside it; switching images refits it.
    tifffile.imwrite(tmp_path / "a.tif", np.zeros((1000, 4000, 3), np.uint8), photometric="rgb")
    tifffile.imwrite(tmp_path / "b.tif", np.zeros((3000, 1000, 3), np.uint8), photometric="rgb")
    result = _bbox_widget(tmp_path, None, "single", 2000, (8, 8))
    fig = result._selector.ax.figure

    def image_gaps():
        """Space beside the image beyond the grey margin (BOX_MARGIN of its longer side)."""
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        box = fig.axes[0].images[0].get_window_extent(fig.canvas.get_renderer())
        margin = 0.03 * max(box.width, box.height)
        gaps = (box.x0, w - box.x1, box.y0, h - box.y1)  # left, right, below, above (px)
        return tuple(g - margin for g in gaps)

    assert fig.get_size_inches()[0] == pytest.approx(8) and fig.get_size_inches()[1] < 3
    assert max(image_gaps()) <= 0.75 * fig.dpi + 1  # only the margins for labels and title
    (dropdown,) = _image_dropdown(result)
    dropdown.value = 1  # the tall image
    assert fig.get_size_inches()[1] == pytest.approx(8) and fig.get_size_inches()[0] < 4
    assert max(image_gaps()) <= 0.75 * fig.dpi + 1


def test_regions_keep_the_colour_they_were_drawn_with(crops):
    from matplotlib.colors import to_rgba
    from matplotlib.patches import Rectangle

    result = _bbox_widget(crops, "b.tif", "multiple", 500, (4, 4))
    (name_box,) = [w for w in _widgets(result) if isinstance(w, widgets.Text)]
    (colour,) = [
        w for w in _widgets(result)
        if isinstance(w, widgets.Dropdown) and w.description == "Box colour:"
    ]  # fmt: skip
    for name, col, box in (("a", "red", (10, 50, 20, 60)), ("b", "cyan", (100, 150, 100, 150))):
        colour.value = col
        _draw(result, *box)
        name_box.value = name
        _button(result, "Add region").click()
    colour.value = "white"  # later changes affect only the box being drawn
    ax = result._selector.ax
    rects = [p for p in ax.patches if isinstance(p, Rectangle) and p.get_fill() is False]
    assert [r.get_edgecolor() for r in rects[-2:]] == [to_rgba("red"), to_rgba("cyan")]
    assert [t.get_color() for t in ax.texts[-2:]] == ["red", "cyan"]


def test_zoom_buttons(crops):
    result = _bbox_widget(crops, "b.tif", "single", 500, (4, 4))
    ax = result._selector.ax
    home = (ax.get_xlim(), ax.get_ylim())
    result._zoom(0.5)  # zoom in: half the width and height, around the centre
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    assert abs(x1 - x0) == pytest.approx(abs(home[0][1] - home[0][0]) / 2)
    assert y0 > y1  # y still downwards
    result._zoom(2)
    result._zoom(2)  # out past the whole image: stops there
    assert ax.get_xlim() == pytest.approx(home[0]) and ax.get_ylim() == pytest.approx(home[1])
