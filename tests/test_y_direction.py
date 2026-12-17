"""y_direction of the widgets: "down" (default, as in ImageJ) or "up"; display only."""

import html

import numpy as np
import pytest
import tifffile
from matplotlib.backend_bases import MouseEvent
from shapely.geometry import box

from spatial_sc_tools.widgets import PolygonEditor, _bbox_widget, _channel_widget, _ImageSlicer


def _points_down(ax):
    low, high = ax.get_ylim()
    return low > high  # the larger y is at the bottom of the screen


@pytest.fixture
def slide(tmp_path, rgb_image):
    path = tmp_path / "slide.tif"
    tifffile.imwrite(path, rgb_image, photometric="rgb")
    return path


@pytest.mark.parametrize("y_direction", ["down", "up"])
def test_slicer(slide, y_direction):
    slicer = _ImageSlicer(slide, **({} if y_direction == "down" else {"y_direction": "up"}))
    assert _points_down(slicer.ax) == (y_direction == "down")


@pytest.mark.parametrize("y_direction", ["down", "up"])
def test_draw_bboxes(slide, y_direction):
    kw = {} if y_direction == "down" else {"y_direction": "up"}
    result = _bbox_widget(slide.parent, slide.name, "single", 500, (4, 4), **kw)
    ax = result._selector.ax
    assert _points_down(ax) == (y_direction == "down")
    # The box drawn is in image coordinates either way
    result._selector.extents = (10, 50, 20, 60)
    result._selector.onselect(None, None)

    [button] = [w for w in _all(result.widget) if getattr(w, "description", "") == "Save"]
    button.click()
    assert result.value == (10, 20, 50, 60)


def _all(widget):
    found, stack = [], [widget]
    while stack:
        w = stack.pop()
        found.append(w)
        stack.extend(getattr(w, "children", ()))
    return found


@pytest.mark.parametrize("y_direction", ["down", "up"])
def test_editor_view_and_editing(y_direction):
    polygons = [("A", box(0, 0, 20, 20)), ("B", box(40, 0, 60, 20))]
    kw = {} if y_direction == "down" else {"y_direction": "up"}
    ed = PolygonEditor(polygons=polygons, **kw)
    assert _points_down(ed.ax) == (y_direction == "down")
    # Dragging a vertex moves it to the data position under the mouse, either way
    ed.fig.canvas.draw()

    def mouse(kind, x, y):
        ed.fig.canvas.draw()
        px, py = ed.ax.transData.transform((x, y))
        ed.fig.canvas.callbacks.process(kind, MouseEvent(kind, ed.fig.canvas, px, py, button=1))

    mouse("button_press_event", 10, 10)  # activate A
    mouse("button_release_event", 10, 10)
    mouse("button_press_event", 20, 20)  # drag its corner (20, 20) to (25, 30)
    mouse("motion_notify_event", 25, 30)
    mouse("button_release_event", 25, 30)
    coords = dict((e[0], e[1]) for e in ed.polygons())["A"].exterior.coords
    assert any(abs(x - 25) < 1e-6 and abs(y - 30) < 1e-6 for x, y in coords)
    # Zooming keeps the direction
    ed._zoom(1 / 2)
    assert _points_down(ed.ax) == (y_direction == "down")


@pytest.mark.parametrize("y_direction", ["down", "up"])
def test_channel_widget(y_direction):
    stack = np.zeros((3, 30, 40), np.uint16)
    stack[0, :10] = 1000
    kw = {} if y_direction == "down" else {"y_direction": "up"}
    result = _channel_widget(stack, **kw)
    assert _points_down(result._controls["image"].axes) == (y_direction == "down")


def test_widgets_check_the_value(slide):
    with pytest.raises(ValueError, match="'down' or 'up'"):
        _ImageSlicer(slide, y_direction="flipped")
    with pytest.raises(ValueError, match="'down' or 'up'"):
        PolygonEditor(polygons=[("A", box(0, 0, 1, 1))], y_direction="flipped")


# ---------------------------------------------------------------- widget options


def test_slicer_box_colour_and_close(slide):
    slicer = _ImageSlicer(slide, box_color="red")
    assert slicer.box_color.value == "red"
    assert slicer.rect_selector._selection_artist.get_edgecolor()[:3] == (1, 0, 0)
    slicer.box_color.value = "cyan"
    assert slicer.rect_selector._selection_artist.get_edgecolor()[:3] == (0, 1, 1)
    slicer.mode.value = "Slice"  # grid preview in the box colour
    assert [tuple(lines.get_color()[0][:3]) for lines in slicer.grid_lines] == [(0, 1, 1)]
    slicer.close_btn.click()
    assert slicer.fig is None and slicer.img is None  # memory freed
    assert "closed without cropping" in slicer.ui.children[0].value
    assert not (slide.parent / "processed microscopy images").exists()  # nothing saved


def test_channel_widget_close_without_saving(tmp_path):
    stack = np.zeros((3, 30, 40), np.uint16)
    stack[0, :10] = 1000
    result = _channel_widget(stack, output_name="never.tif")
    result._controls["close"].click()
    assert result.widget is None and not result.saved and result.closed_without_saving
    assert repr(result) == "ChannelChoice(closed without saving)"
    with pytest.raises(RuntimeError, match="closed without saving"):
        _ = result.settings
    assert not (tmp_path / "processed microscopy images").exists()


def _editor_mouse(ed, kind, x, y):
    ed.fig.canvas.draw()
    px, py = ed.ax.transData.transform((x, y))
    ed.fig.canvas.callbacks.process(kind, MouseEvent(kind, ed.fig.canvas, px, py, button=1))


def _drag_vertex(ed, start, end):
    _editor_mouse(ed, "button_press_event", *start)
    _editor_mouse(ed, "motion_notify_event", *end)
    _editor_mouse(ed, "button_release_event", *end)


def _vertices(ed, name):
    geom = dict((e[0], e[1]) for e in ed.polygons())[name]
    return {(round(x, 6), round(y, 6)) for x, y in geom.exterior.coords[:-1]}


@pytest.fixture
def tiles():
    """Two squares sharing the edge x = 20 (vertices (20, 0) and (20, 20)), a third apart."""
    return [("L", box(0, 0, 20, 20)), ("R", box(20, 0, 40, 20)), ("F", box(50, 0, 70, 20))]


def test_editor_snapping_off_moves_freely(tiles):
    ed = PolygonEditor(polygons=tiles)
    assert ed._snap.value == "off" and not ed._move_shared.value
    _editor_mouse(ed, "button_press_event", 10, 10)  # activate L
    _editor_mouse(ed, "button_release_event", 10, 10)
    _drag_vertex(ed, (20, 20), (49.6, 20.3))  # next to F's corner (50, 20): no snapping
    assert (49.6, 20.3) in _vertices(ed, "L")
    assert (20, 20) in _vertices(ed, "R")  # the neighbour is not moved


def test_editor_snap_to_other_polygons(tiles):
    ed = PolygonEditor(polygons=tiles, snap="vertices")
    _editor_mouse(ed, "button_press_event", 10, 10)
    _editor_mouse(ed, "button_release_event", 10, 10)
    _drag_vertex(ed, (20, 20), (49.6, 20.3))
    assert (50, 20) in _vertices(ed, "L")  # snapped to F's vertex
    assert "snapped to a vertex of 'F'" in html.unescape(ed._help.value)
    # Never to its own vertices: next to L's own (0, 20) it stays where it is dropped
    _drag_vertex(ed, (50, 20), (0.4, 19.6))
    assert (0.4, 19.6) in _vertices(ed, "L")
    # A new polygon's vertex snaps too
    ed._mode.value = "Draw new polygon"
    _editor_mouse(ed, "button_press_event", 69.7, 0.3)
    assert ed._draw_points[-1] == (70.0, 0.0)


def test_editor_move_shared_vertices(tiles):
    ed = PolygonEditor(polygons=tiles, move_shared=True)
    _editor_mouse(ed, "button_press_event", 10, 10)
    _editor_mouse(ed, "button_release_event", 10, 10)
    _drag_vertex(ed, (20, 20), (24, 26))
    assert (24, 26) in _vertices(ed, "L") and (24, 26) in _vertices(ed, "R")  # moved together
    assert _vertices(ed, "F") == {(50, 0), (70, 0), (70, 20), (50, 20)}
    assert "shared vertex of R" in ed._help.value
    from shapely import union_all

    assert union_all([g for _, g in ed.polygons()[:2]]).area == pytest.approx(
        sum(g.area for _, g in ed.polygons()[:2])
    )  # still no overlap: the shared border moved for both
    ed._undo_step()  # one undo restores both polygons
    assert (20, 20) in _vertices(ed, "L") and (20, 20) in _vertices(ed, "R")


def test_editor_snapping_checked():
    with pytest.raises(ValueError, match="snap must be"):
        PolygonEditor(polygons=[("A", box(0, 0, 1, 1))], snap="magnet")


# Snapping: snap off / vertices / edges (vertices win), adding the
# vertex to the other polygon's edge (a tick box), and moving shared vertices, all combinable.


def test_editor_snap_onto_an_edge_adds_the_vertex_to_it(tiles):
    ed = PolygonEditor(polygons=tiles, snap="edges")
    assert ed._snap_add_vertex.value and ed._snap_add_vertex.layout.display is None
    _editor_mouse(ed, "button_press_event", 60, 10)  # activate F
    _editor_mouse(ed, "button_release_event", 60, 10)
    _drag_vertex(ed, (50, 0), (40.4, 10.2))  # near R's right edge x = 40, no vertex near
    assert (40, 10.2) in {(round(x, 6), round(y, 6)) for x, y in _vertices(ed, "F")}
    assert (40, 10.2) in {(round(x, 6), round(y, 6)) for x, y in _vertices(ed, "R")}  # added
    assert "onto an edge of 'R', and added to it" in html.unescape(ed._help.value)
    assert set(ed.changes["edited"]) == {"F", "R"}
    ed._undo_step()  # one undo: both back
    assert len(_vertices(ed, "R")) == 4 and (50, 0) in _vertices(ed, "F")


def test_editor_vertex_wins_over_edge_and_no_insert_when_unticked(tiles):
    ed = PolygonEditor(polygons=tiles, snap="edges", snap_add_vertex=False)
    _editor_mouse(ed, "button_press_event", 60, 10)
    _editor_mouse(ed, "button_release_event", 60, 10)
    _drag_vertex(ed, (50, 0), (40.3, 19.6))  # near R's edge, and near its corner (40, 20)
    assert (40, 20) in _vertices(ed, "F")  # the vertex won
    _drag_vertex(ed, (40, 20), (40.4, 10.2))
    assert len(_vertices(ed, "R")) == 4  # on the edge only: R unchanged
    ed._snap.value = "vertices"
    assert ed._snap_add_vertex.layout.display == "none"  # the tick box only with edges


def test_editor_drawn_polygon_shares_edge_vertices(tiles):
    ed = PolygonEditor(polygons=tiles, snap="edges")
    ed._mode.value = "Draw new polygon"
    for x, y in [(40.3, 5), (46, 5), (46, 15), (40.3, 15)]:  # two vertices on R's edge x = 40
        _editor_mouse(ed, "button_press_event", x, y)
    assert len(_vertices(ed, "R")) == 4  # nothing added before the polygon is finished
    ed._finish_new_polygon()
    assert {(40, 5), (40, 15)} <= _vertices(ed, "R")
    assert "Vertices added to R" in ed._help.value
    ed._undo_step()  # one undo: the new polygon and R's added vertices
    assert len(_vertices(ed, "R")) == 4 and len(ed.polygons()) == 3


def test_editor_snapping_and_moving_shared_together(tiles):
    """Both on: L and R move their shared corner together and never snap to each other."""
    ed = PolygonEditor(polygons=tiles, snap="vertices", move_shared=True)
    _editor_mouse(ed, "button_press_event", 10, 10)
    _editor_mouse(ed, "button_release_event", 10, 10)
    _drag_vertex(ed, (20, 20), (49.6, 20.3))  # near F's corner (50, 20)
    assert (50, 20) in _vertices(ed, "L") and (50, 20) in _vertices(ed, "R")
