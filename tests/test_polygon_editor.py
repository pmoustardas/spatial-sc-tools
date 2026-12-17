"""The polygon editor, driven with simulated mouse events on an off-screen canvas."""

import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import MouseEvent
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.widgets import ADD, DELETE, DRAW, PolygonEditor

# Two 20 x 20 squares overlapping in a 4 px wide strip, and one far away.
A, B, C = box(0, 0, 20, 20), box(16, 0, 36, 20), box(200, 200, 220, 220)
# Two squares sharing an edge: the vertices (20, 0) and (20, 20) belong to both.
L, R = box(0, 0, 20, 20), box(20, 0, 40, 20)


@pytest.fixture
def polygons():
    return [("A", A), ("B", B), ("C", C)]


def _mouse(editor, kind, x, y, button=1):
    """Send a mouse event at data coordinates (x, y)."""
    editor.fig.canvas.draw()
    px, py = editor.ax.transData.transform((x, y))
    event = MouseEvent(kind, editor.fig.canvas, px, py, button=button)
    editor.fig.canvas.callbacks.process(kind, event)


def _click(editor, x, y):
    _mouse(editor, "button_press_event", x, y)
    _mouse(editor, "button_release_event", x, y)


def _drag(editor, start, end):
    _mouse(editor, "button_press_event", *start)
    _mouse(editor, "motion_notify_event", *end)
    _mouse(editor, "button_release_event", *end)


def _coords(editor, name):
    """Vertices of a polygon, rounded: mouse positions are not exactly whole numbers."""
    geom = dict((e[0], e[1]) for e in editor.polygons())[name]
    return [(round(x, 6), round(y, 6)) for x, y in geom.exterior.coords[:-1]]


def _active(editor):
    return None if editor._selected is None else editor.polygons()[editor._selected][0]


def test_needs_widget_backend(polygons):
    with pytest.raises(RuntimeError, match="matplotlib widget"):
        sst.edit_polygons(polygons=polygons)


def test_arguments_by_name_only(polygons):
    with pytest.raises(TypeError):
        sst.edit_polygons(polygons)
    with pytest.raises(TypeError):
        PolygonEditor(polygons)


def test_drag_vertices_of_active_polygon_fixes_overlap(polygons):
    ed = PolygonEditor(polygons=polygons, focus=["A", "B"])
    assert ed._focus_problems()  # A and B overlap
    assert "overlap" in ed._status.value

    _click(ed, 5, 10)  # inside A only: A becomes active
    assert _active(ed) == "A"
    _drag(ed, (20, 0), (16, 0))
    _drag(ed, (20, 20), (16, 20))
    assert set(_coords(ed, "A")) == {(0, 0), (16, 0), (16, 20), (0, 20)}
    assert ed._focus_problems() == []
    assert "No overlaps" in ed._status.value
    assert ed.changes == {"edited": ["A"], "added": [], "deleted": []}
    assert polygons[0][1].equals(A)  # the input list is not changed


def test_shared_vertex_moves_only_the_active_polygon():
    ed = PolygonEditor(polygons=[("L", L), ("R", R)])
    _click(ed, 30, 10)  # R active
    _drag(ed, (20, 0), (22, 2))  # (20, 0) is a vertex of L and of R
    assert (22, 2) in _coords(ed, "R")
    assert _coords(ed, "L") == [(round(x, 6), round(y, 6)) for x, y in L.exterior.coords[:-1]]
    assert _active(ed) == "R"  # the click on the shared vertex did not switch polygons

    _click(ed, 5, 10)  # L active; now the same vertex position belongs to L
    _drag(ed, (20, 20), (18, 18))
    assert (18, 18) in _coords(ed, "L") and (20, 20) in _coords(ed, "R")


def test_vertex_click_without_active_polygon_only_activates():
    ed = PolygonEditor(polygons=[("L", L), ("R", R)])
    _drag(ed, (20, 0), (25, 5))
    assert _active(ed) in ("L", "R")
    assert ed.changes["edited"] == [] and ed._undo == []


def test_activation_rules(polygons):
    ed = PolygonEditor(polygons=polygons, focus=["A", "B"])
    _click(ed, 5, 10)  # inside A only
    assert _active(ed) == "A"
    _click(ed, 8, 10)  # again inside A only: nothing changes
    assert _active(ed) == "A"
    _click(ed, 18, 10)  # where A and B overlap: the other one
    assert _active(ed) == "B"
    _click(ed, 18, 10)  # and back: cycles
    assert _active(ed) == "A"
    _click(ed, 30, 10)  # inside B only
    assert _active(ed) == "B"
    _click(ed, -20, 40)  # empty space: the active polygon stays
    assert _active(ed) == "B"


def test_click_without_drag_changes_nothing(polygons):
    ed = PolygonEditor(polygons=polygons, focus=["A", "B"])
    _click(ed, 5, 10)
    _click(ed, 0, 0)  # a vertex of A, no drag
    assert ed.changes["edited"] == [] and ed._undo == []


def test_undo(polygons):
    ed = PolygonEditor(polygons=polygons, focus=["A", "B"])
    _click(ed, 5, 10)
    _drag(ed, (20, 0), (16, 0))
    ed._undo_btn.click()
    assert ed.polygons()[0][1].equals(A)
    assert ed.changes["edited"] == []


def test_add_and_delete_vertex_only_on_active_polygon():
    ed = PolygonEditor(polygons=[("L", L), ("R", R)])
    _click(ed, 5, 10)  # L active
    ed._mode.value = ADD
    _click(ed, 20, 7)  # on the edge shared by L and R
    added = [(x, y) for x, y in _coords(ed, "L") if x == 20 and 0 < y < 20]
    assert len(_coords(ed, "L")) == 5 and len(added) == 1
    assert added[0][1] == pytest.approx(7, abs=0.5)  # projected onto the edge
    assert len(_coords(ed, "R")) == 4  # not added to R

    _click(ed, 30, 10)  # R's area (not L's edge or vertex): R becomes active
    assert _active(ed) == "R"

    ed._mode.value = DELETE
    _click(ed, 20, 0)  # shared vertex: deleted from R only
    assert (20, 0) not in _coords(ed, "R") and (20, 0) in _coords(ed, "L")


def test_draw_new_polygon_and_delete(polygons):
    extra = [(n, g, "Epi") for n, g in polygons]  # an extra field is kept
    ed = PolygonEditor(polygons=extra, focus=["A", "B"], auto_names=False)
    ed._mode.value = DRAW
    for x, y in [(2, 22), (10, 22), (10, 28)]:
        _mouse(ed, "button_press_event", x, y)
    _mouse(ed, "button_press_event", 2, 22)  # click the first vertex: close it
    name, geom, field = ed.polygons()[-1]
    assert name == "new_1" and field is None
    assert geom.is_valid and geom.area == pytest.approx(24, rel=0.01)  # triangle 8 x 6 / 2

    ed._mode.value = "Move vertex"
    _click(ed, 30, 10)  # inside B only
    ed._delete_btn.click()
    assert [e[0] for e in ed.polygons()] == ["A", "C", "new_1"]
    assert ed.changes == {"edited": [], "added": ["new_1"], "deleted": ["B"]}


def test_review_queue_from_issues(polygons):
    issues = pd.DataFrame(
        [
            ("A", "B", "straight_cut", "cut along a straight line"),
            ("A", "B", "trimmed", "3 px² trimmed"),
            ("gone", "C", "contained", "'gone' lay inside 'C' and was removed"),
        ],
        columns=["polygon_1", "polygon_2", "issue", "description"],
    )
    reference = polygons + [("gone", box(205, 205, 210, 210))]
    ed = PolygonEditor(polygons=polygons, focus=issues, reference=reference)
    assert len(ed._items) == 2  # one per pair, descriptions joined
    label = ed._items[0]["label"]
    assert label.startswith("A × B") and "straight_cut" in label and "trimmed" in label
    assert "Focus area navigation" in ed.widget.children[0].value
    ed._next_btn.click()
    assert ed._item == 1
    assert "removed?" in ed._status.value and "gone" in ed._status.value
    xmin, xmax = sorted(ed.ax.get_xlim())
    assert xmin < 200 and xmax > 220  # view fitted around C and the removed polygon
    ed._next_btn.click()
    assert ed._item == 0  # wraps around


def test_reference_outlines_can_be_hidden(polygons):
    reference = [("A", box(0, 0, 18, 18)), ("far", box(5000, 5000, 5010, 5010))]
    ed = PolygonEditor(polygons=polygons, focus=["A"], reference=reference)
    assert len(ed._reference_lines.get_segments()) == 1  # "far" is outside screen + margin
    ed._show_reference.value = False
    assert len(ed._reference_lines.get_segments()) == 0
    ed._show_reference.value = True
    ed.ax.set_xlim(4990, 5020)  # pan there: its outline appears
    ed.ax.set_ylim(5020, 4990)
    assert len(ed._reference_lines.get_segments()) == 1
    no_reference = PolygonEditor(polygons=polygons, focus=["A"])
    assert no_reference._show_reference not in no_reference.widget.children


def test_polygons_outside_loaded_area_drawn_as_outlines_only(polygons):
    ed = PolygonEditor(polygons=polygons, focus=["A"], margin=5)
    assert 2 not in ed._visible_indices()  # C is outside the loaded (editable) area
    assert len(ed._context_lines.get_segments()) == 0  # and far from the screen
    ed.ax.set_xlim(150, 260)  # pan towards C
    ed.ax.set_ylim(260, 150)
    outlines = ed._context_lines.get_segments()
    assert len(outlines) == 1 and outlines[0][:, 0].min() == 200  # C's outline
    _click(ed, 210, 210)  # inside C: not selectable
    assert _active(ed) is None


def test_context_outlines_limited():
    grid = [
        (f"g{i}_{j}", box(i * 10, j * 10, i * 10 + 8, j * 10 + 8))
        for i in range(20)
        for j in range(20)
    ]
    ed = PolygonEditor(polygons=grid, focus=["g0_0"], margin=1, context_max_polygons=5)
    ed.ax.set_xlim(100, 115)  # screen holds 4 polygons, screen + margin more than 5
    ed.ax.set_ylim(115, 100)
    assert len(ed._context_lines.get_segments()) == 4  # only those on screen
    ed.ax.set_xlim(0, 200)  # screen holds hundreds: none drawn
    ed.ax.set_ylim(200, 0)
    assert len(ed._context_lines.get_segments()) == 0


def test_edit_current_view_loads_the_area_shown(polygons):
    ed = PolygonEditor(polygons=polygons, focus=["A"], margin=5)
    assert 2 not in ed._visible_indices()  # C is far away: not loaded
    ed.ax.set_xlim(190, 230)
    ed.ax.set_ylim(230, 190)
    ed._load_view_btn.click()
    assert 2 in ed._visible_indices()
    _click(ed, 210, 210)
    assert _active(ed) == "C"
    ed._reset_btn.click()  # back to the focus item
    assert 2 not in ed._visible_indices()


def test_background_from_tiff_path(polygons, tiff_files, rgb_image):
    ed = PolygonEditor(polygons=polygons, img=str(tiff_files["plain"]), focus=["A"], margin=5)
    region, extent = ed._bg
    assert extent[0] == 0 and extent[2] == 0
    assert region.shape[2] == 3 and region.shape[:2] == (extent[3], extent[1])
    assert (region == rgb_image[: extent[3], : extent[1]]).all()
    # the loaded area extends a full view width/height beyond the view on each side
    view_w = ed._view[2] - ed._view[0]
    assert ed._region[2] - ed._region[0] == pytest.approx(3 * view_w)


def test_zoom_buttons_and_no_scroll_zoom(polygons):
    ed = PolygonEditor(polygons=polygons, focus=["A"])
    (x0, x1), (y0, y1) = ed.ax.get_xlim(), ed.ax.get_ylim()
    ed.fig.canvas.draw()
    px, py = ed.ax.transData.transform((10, 10))
    event = MouseEvent("scroll_event", ed.fig.canvas, px, py, button="up", step=1)
    ed.fig.canvas.callbacks.process("scroll_event", event)
    assert ed.ax.get_xlim() == (x0, x1)  # the wheel does not zoom (it scrolls the notebook)
    ed._zoom(1 / 2)  # "Zoom in": 2 x, around the centre of the view
    (a0, a1), (b0, b1) = ed.ax.get_xlim(), ed.ax.get_ylim()
    assert a1 - a0 == pytest.approx((x1 - x0) / 2) and (a0 + a1) / 2 == pytest.approx((x0 + x1) / 2)
    assert (b0 > b1) == (y0 > y1)  # y direction kept
    ed._zoom(2)  # "Zoom out"
    assert ed.ax.get_xlim() == pytest.approx((x0, x1))


def test_view_fills_the_plot_area():
    # A wide pair and a tall pair: each view is enlarged to the shape of the plot area, so
    # the image fills it (no empty bands beside or above it); the title gets only its lines.
    import numpy as np

    polygons = [
        ("wide_a", box(0, 100, 200, 120)), ("wide_b", box(190, 100, 400, 120)),
        ("tall_a", box(500, 0, 520, 200)), ("tall_b", box(500, 190, 520, 400)),
    ]  # fmt: skip
    editor = PolygonEditor(
        polygons=polygons,
        img=np.zeros((500, 600, 3), np.uint8),
        focus=[["wide_a", "wide_b"], ["tall_a", "tall_b"]],
    )
    fig = editor.fig
    for item in range(2):
        editor.go_to(item)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        axes_box = editor.ax.get_window_extent(renderer)
        plot_area = editor.ax.get_position(original=True).transformed(fig.transFigure)
        assert axes_box.width == pytest.approx(plot_area.width, abs=1)
        assert axes_box.height == pytest.approx(plot_area.height, abs=1)
        # room above the axes: just the title (one line here) and its padding
        assert fig.bbox.height - axes_box.y1 < 0.5 * fig.dpi


# ---------------------------------------------------------------- drawing polygons from scratch


def _draw(ed, points, close="right"):
    """Place vertices with left clicks; close with a right click (or by clicking the first
    vertex)."""
    for x, y in points:
        _mouse(ed, "button_press_event", x, y)
    if close == "right":
        _mouse(ed, "button_press_event", *points[-1], button=3)
    elif close == "first":
        _mouse(ed, "button_press_event", *points[0])


def _key(ed, key):
    from matplotlib.backend_bases import KeyEvent

    ed.fig.canvas.draw()
    event = KeyEvent("key_press_event", ed.fig.canvas, key, x=10, y=10)
    ed.fig.canvas.callbacks.process("key_press_event", event)


def test_empty_list_starts_at_the_image_centre():
    img = np.zeros((3000, 4000, 3), np.uint8)
    ed = PolygonEditor(polygons=[], img=img, figsize=(6, 5))
    (x0, x1), (y1, y0) = ed.ax.get_xlim(), ed.ax.get_ylim()  # y down
    assert (x0 + x1) / 2 == pytest.approx(2000) and (y0 + y1) / 2 == pytest.approx(1500)
    width_px = ed.ax.get_window_extent().width
    assert (x1 - x0) / width_px == pytest.approx(3, rel=0.05)  # 3 image px per screen px
    assert ed.polygons() == []


def test_auto_names_count_up_and_skip_names_in_use():
    ed = PolygonEditor(polygons=[("polygon_002", box(100, 100, 110, 110))], bbox=(0, 0, 60, 60))
    assert ed._new_name.value == "polygon_001"
    ed._mode.value = DRAW
    _draw(ed, [(2, 2), (10, 2), (10, 10)], close="right")
    assert ed.polygons()[-1][0] == "polygon_001"
    assert ed._new_name.value == "polygon_003"  # 002 is taken
    _draw(ed, [(20, 2), (30, 2), (30, 10)], close="first")
    assert ed.polygons()[-1][0] == "polygon_003" and ed._new_name.value == "polygon_004"
    ed._new_name.value = "region"  # a prefix: zero-padded numbers after it
    _draw(ed, [(40, 2), (50, 2), (50, 10)])
    assert ed.polygons()[-1][0] == "region_001" and ed._new_name.value == "region_002"
    ed._new_name.value = "lens_0099"  # a number: counts on from it, same padding
    _draw(ed, [(2, 20), (10, 20), (10, 30)])
    assert ed.polygons()[-1][0] == "lens_0099" and ed._new_name.value == "lens_0100"


def test_names_without_auto_fill_get_a_suffix_if_taken():
    ed = PolygonEditor(polygons=[("cell", box(100, 100, 110, 110))], bbox=(0, 0, 60, 60),
                       auto_names=False)  # fmt: skip
    assert ed._new_name.value == ""
    ed._mode.value = DRAW
    for k in range(2):
        ed._new_name.value = "cell"
        _draw(ed, [(2 + 20 * k, 2), (10 + 20 * k, 2), (10 + 20 * k, 10)])
    assert [e[0] for e in ed.polygons()] == ["cell", "cell_2", "cell_3"]
    assert "was taken" in ed._help.value


def test_new_polygons_are_counterclockwise():
    ed = PolygonEditor(polygons=[], bbox=(0, 0, 60, 60))
    ed._mode.value = DRAW
    _draw(ed, [(2, 2), (2, 10), (10, 10), (10, 2)])  # drawn the other way round
    _draw(ed, [(20, 2), (30, 2), (30, 10), (20, 10)])
    assert all(g.exterior.is_ccw for _, g in ed.polygons())


def test_right_click_needs_three_vertices_and_adds_none():
    ed = PolygonEditor(polygons=[], bbox=(0, 0, 60, 60))
    ed._mode.value = DRAW
    _mouse(ed, "button_press_event", 2, 2)
    _mouse(ed, "button_press_event", 10, 2)
    _mouse(ed, "button_press_event", 30, 30, button=3)  # only two vertices: refused
    assert ed.polygons() == [] and len(ed._draw_points) == 2
    _mouse(ed, "button_press_event", 10, 10)
    _mouse(ed, "button_press_event", 40, 40, button=3)  # closes; (40, 40) not added
    ((_, geom),) = ed.polygons()
    assert len(geom.exterior.coords) == 4


def test_ctrl_z_removes_the_last_vertex_then_undoes():
    ed = PolygonEditor(polygons=[], bbox=(0, 0, 60, 60))
    ed._mode.value = DRAW
    _draw(ed, [(2, 2), (10, 2), (10, 10)])
    _mouse(ed, "button_press_event", 20, 2)
    _mouse(ed, "button_press_event", 30, 2)
    _key(ed, "ctrl+z")  # while drawing: the last vertex
    assert len(ed._draw_points) == 1
    _key(ed, "ctrl+z")
    assert ed._draw_points == [] and len(ed.polygons()) == 1
    _key(ed, "ctrl+z")  # nothing being drawn: undo the polygon added
    assert ed.polygons() == []


def test_export_buttons_save_and_keep_the_editor_open(tmp_path):
    ed = PolygonEditor(polygons=[], bbox=(0, 0, 60, 60), export_name="drawn")
    ed._mode.value = DRAW
    _draw(ed, [(2, 2), (12, 2), (12, 12), (2, 12)])
    _draw(ed, [(20, 2), (30, 2), (30, 10)])
    ed._export_geojson_btn.click()
    assert ed.last_export == tmp_path / "Polygon files" / "drawn.geojson"
    back = sst.load_polys_from_geojson("drawn.geojson")
    assert [n for n, _ in back] == ["polygon_001", "polygon_002"]
    assert "rounded" not in ed._help.value  # GeoJSON keeps exact coordinates
    ed._export_rois_btn.click()
    assert ed.last_export == tmp_path / "ROIs" / "drawn.zip"
    assert "coordinates rounded to whole pixels" in ed._help.value
    rois = sst.load_polys_from_roi("drawn.zip")
    assert [n for n, _ in rois] == ["polygon_001", "polygon_002"]
    assert ed.widget is not None and ed.fig is not None  # still open


# ---------------------------------------------------------------- automatic loading


def _pan(ed, dx, dy):
    """Move the view by (dx, dy) image pixels, as the pan tool does, then release the mouse."""
    (x0, x1), (y0, y1) = ed.ax.get_xlim(), ed.ax.get_ylim()
    ed.ax.set_xlim(x0 + dx, x1 + dx)
    ed.ax.set_ylim(y0 + dy, y1 + dy)
    _mouse(ed, "button_release_event", (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy)


@pytest.fixture
def big_image():
    return np.zeros((5000, 5000, 3), np.uint8)


def test_auto_load_after_a_pan_near_the_edge(big_image):
    ed = PolygonEditor(polygons=[("A", box(2400, 2400, 2500, 2500))], img=big_image,
                       bbox=(2000, 2000, 2400, 2400))  # fmt: skip
    region = ed._region
    w = ed.ax.get_xlim()[1] - ed.ax.get_xlim()[0]
    _pan(ed, 0.3 * w, 0)  # still well inside the loaded area: nothing reloaded
    assert ed._region == region
    _pan(ed, 0.4 * w, 0)  # now within half a view of its edge: reloaded around the view
    assert ed._region != region and "Loaded the area" in ed._help.value
    (x0, x1) = ed.ax.get_xlim()
    assert ed._region[0] == pytest.approx(x0 - (x1 - x0)) and ed._needs_loading() is None


def test_no_auto_load_at_the_image_edge(big_image):
    ed = PolygonEditor(polygons=[], img=big_image, bbox=(0, 0, 400, 400))
    region = ed._region
    _pan(ed, -100, -100)  # towards the image corner: nothing more to load there
    assert ed._region == region


def test_auto_load_off_and_drawing_kept(big_image):
    ed = PolygonEditor(polygons=[], img=big_image, bbox=(2000, 2000, 2400, 2400),
                       auto_load=False)  # fmt: skip
    region = ed._region
    w = ed.ax.get_xlim()[1] - ed.ax.get_xlim()[0]
    _pan(ed, 0.8 * w, 0)
    assert ed._region == region  # off: only "Edit current view" loads
    ed._auto_load.value = True
    ed._mode.value = DRAW
    _mouse(ed, "button_press_event", 2100 + 0.8 * w, 2100)  # a first vertex of a new polygon
    assert len(ed._draw_points) == 1
    assert ed._maybe_auto_load()  # needed now: loads, keeps the polygon being drawn
    assert len(ed._draw_points) == 1 and ed._region != region


def test_auto_load_sharper_after_zooming_in():
    img = np.zeros((2000, 2000, 3), np.uint8)
    ed = PolygonEditor(polygons=[], img=img, bbox=(0, 0, 2000, 2000), max_display_px=300)

    def image_px_per_background_px():
        region, (x0, x1, _, _) = ed._bg
        return (x1 - x0) / region.shape[1]

    before = image_px_per_background_px()
    ed.ax.set_xlim(900, 1000)  # zoom in 20 x (no pan to the edge)
    ed.ax.set_ylim(1000, 900)
    assert ed._needs_loading() == "resolution"
    assert ed._maybe_auto_load()
    assert image_px_per_background_px() < before / 4  # much sharper
    assert ed._needs_loading() is None  # no reload loop


def test_roi_export_onto_a_crop_in_another_crops_folder(tmp_path):
    """crops_subdir: the crop's offset is found in a crops folder of another name; without
    it, the fallback (offset from the file name) is shown in the status line."""
    from spatial_sc_tools.crops import _save_crops

    image = np.zeros((100, 100, 3), np.uint8)
    (crop,), _ = _save_crops(image, [(10, 60, 20, 80)], "my crops", "slide.tif", "manual_box")
    cell = [("cell", box(30, 20, 40, 30))]  # slide coordinates; on the crop: (10, 10, 20, 20)

    ed = PolygonEditor(
        polygons=cell, export_name="on_crop", offset_rois_to_crop=crop.name, crops_subdir="my crops"
    )
    ed._export_rois_btn.click()
    assert "&#9888;" not in ed._help.value  # found in the manifest: nothing to report
    assert sst.load_polys_from_roi("on_crop.zip")[0][1].bounds == (10, 10, 20, 20)

    ed = PolygonEditor(polygons=cell, export_name="default_folder", offset_rois_to_crop=crop.name)
    ed._export_rois_btn.click()  # looks in "processed microscopy images": not there
    assert "not listed in a crop manifest" in ed._help.value
    assert "&#9888;" in ed._help.value


def test_review_queue_with_missing_and_empty_polygons():
    """A focus item naming a missing (None) or empty polygon is shown with a note, not a crash."""
    from shapely.geometry import Polygon

    polygons = [("a", box(0, 0, 10, 10)), ("missing", None), ("empty", Polygon()),
                ("b", box(5, 0, 15, 10))]  # fmt: skip
    issues = sst.check_polygons(polygons, max_vertices=None)
    ed = PolygonEditor(polygons=polygons, focus=issues)
    for k in range(len(ed._items)):
        ed.go_to(k)  # every item, also those of the missing and the empty polygon
    ed.go_to([i for i, item in enumerate(ed._items) if item["names"] == ["missing"]][0])
    assert "'missing' is missing or empty" in ed._status.value


def test_edit_current_view_only_while_auto_load_is_off(big_image):
    ed = PolygonEditor(polygons=[], img=big_image, bbox=(2000, 2000, 2400, 2400))
    assert ed._load_view_btn.disabled and "automatically" in ed._load_view_btn.tooltip
    ed._auto_load.value = False
    assert not ed._load_view_btn.disabled
    ed._auto_load.value = True
    assert ed._load_view_btn.disabled


def test_auto_load_after_home_back_forward(big_image):
    """The toolbar's Home, Back and Forward move the view without a mouse release on the
    image: the area around the new view is loaded after them too."""

    class Toolbar:  # stands in for the notebook toolbar's buttons (they call these methods)
        def __init__(self, ax):
            self.ax = ax

        def back(self):  # a jump to a view far away, as Back can do
            self.ax.set_xlim(4000, 4400)
            self.ax.set_ylim(4400, 4000)

    ed = PolygonEditor(polygons=[], img=big_image, bbox=(2000, 2000, 2400, 2400))
    toolbar = Toolbar(ed.ax)
    toolbar.back = ed._then_auto_load(toolbar.back)
    region = ed._region
    toolbar.back()
    assert ed._region != region and ed._region[0] < 4000 < ed._region[2]
    assert "Loaded the area" in ed._help.value


# Editor details


def test_empty_list_starts_drawing():
    ed = PolygonEditor(polygons=[], img=np.zeros((100, 100, 3), np.uint8))
    assert ed._mode.value == "Draw new polygon"
    assert "Click to place vertices" in ed._help.value  # its help shown
    assert PolygonEditor(polygons=[("a", box(0, 0, 9, 9))])._mode.value == "Move vertex"


def test_multipolygon_described_by_parts_and_vertices():
    from shapely.geometry import MultiPolygon

    two = MultiPolygon([box(0, 0, 10, 10), box(20, 0, 30, 15)])
    ed = PolygonEditor(polygons=[("m", two)])
    text = ed._describe(0)
    assert "2 parts, 8 vertices (not editable)" in text and "?" not in text


def test_outputs_oriented_after_editing():
    """A hole turned around while editing (or an outline drawn clockwise) is oriented as
    correct_polygons does in .polygons() and the exports: outline counterclockwise, holes
    clockwise."""
    from shapely.geometry import Polygon

    clockwise = Polygon(
        [(0, 0), (0, 50), (50, 50), (50, 0)], [[(10, 10), (20, 10), (20, 20), (10, 20)]]
    )
    assert not clockwise.exterior.is_ccw and clockwise.interiors[0].is_ccw
    ed = PolygonEditor(polygons=[("a", clockwise)], export_name="oriented")
    ((name, geom),) = ed.polygons()
    assert geom.exterior.is_ccw and not geom.interiors[0].is_ccw and geom.equals(clockwise)
    assert ed._entries[0][1] is clockwise  # the editor's own copy untouched
    ed._export("geojson")
    ((_, saved),) = sst.load_polys_from_geojson("oriented.geojson")
    assert saved.exterior.is_ccw and not saved.interiors[0].is_ccw


def test_line_style_arguments():
    ed = PolygonEditor(
        polygons=[("a", box(0, 0, 9, 9)), ("b", box(20, 0, 29, 9))],
        polygon_color="blue",
        active_color="magenta",
        line_scale=2,
    )
    ed._selected = 0
    ed._redraw()
    (active,), _ = ed._artists[0]
    (other,), _ = ed._artists[1]
    assert active.get_edgecolor()[:3] == (1, 0, 1) and active.get_linewidth() == 5.0
    assert other.get_edgecolor()[:3] == (0, 0, 1) and other.get_linewidth() == 1.8
    with pytest.raises(ValueError, match="line_scale"):
        PolygonEditor(polygons=[("a", box(0, 0, 9, 9))], line_scale=0)
    with pytest.raises(ValueError):
        PolygonEditor(polygons=[("a", box(0, 0, 9, 9))], polygon_color="not a colour")
