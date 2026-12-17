"""Points in the polygon editor: nuclei for voronoi_cells, edited
together with the areas they fill; and check_points."""

import html

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent, NavigationToolbar2
from shapely.geometry import Point, box

import spatial_sc_tools as sst
from spatial_sc_tools.widgets import POINTS, PolygonEditor

AREAS = [
    ("left", box(0, 0, 100, 100)),
    ("right", box(100, 0, 200, 100)),
    ("empty", box(300, 0, 400, 100)),
]
NUCLEI = [
    ("n1", Point(20, 50)),
    ("n2", Point(70, 50)),
    ("n3", Point(150, 50)),
    ("lost", Point(250, 50)),  # outside every area
]


def _editor(points=NUCLEI, **kwargs):
    ed = PolygonEditor(polygons=AREAS, points=list(points), **kwargs)
    ed._mode.value = POINTS
    return ed


def _mouse(ed, kind, x, y, button=1):
    ed.fig.canvas.draw()
    px, py = ed.ax.transData.transform((x, y))
    ed.fig.canvas.callbacks.process(kind, MouseEvent(kind, ed.fig.canvas, px, py, button=button))


def _xy(ed):
    return {n: (round(p.x, 6), round(p.y, 6)) for n, p in ed.points()}


def test_check_points():
    table = sst.check_points(NUCLEI + [("twin", Point(20, 50))], AREAS)
    issues = dict(zip(table["polygon_1"], table["issue"], strict=True))
    assert issues == {
        "twin": "duplicate_points",
        "lost": "point_outside",
        "empty": "area_without_points",
        "right": "area_one_point",
    }
    assert sst.check_points([("a", Point(50, 50))], [("x", box(0, 0, 100, 100))]).empty is False
    assert sst.check_points(NUCLEI[:2], AREAS[:1]).empty  # two points in one area: fine


def test_no_points_layer_no_points_mode():
    ed = PolygonEditor(polygons=AREAS)
    assert POINTS not in [v for _, v in ed._mode.options]
    for method in (ed.points, ed.cells):  # a clear error, not None
        with pytest.raises(RuntimeError, match=r"No points layer.*points=\[\] to start"):
            method()
    assert ed.point_changes == {"moved": [], "added": [], "deleted": []}
    assert PolygonEditor(polygons=AREAS, points=[]).points() == []
    with pytest.raises(TypeError, match="not a Point"):
        PolygonEditor(polygons=AREAS, points=[("a", box(0, 0, 1, 1))])


def test_add_move_delete_points_and_undo():
    ed = _editor()
    assert "Points (p)" in [label for label, _ in ed._mode.options]
    _mouse(ed, "button_press_event", 40, 20)  # empty space: a new point
    assert _xy(ed)["point_005"] == pytest.approx((40, 20), abs=0.5)
    _mouse(ed, "button_press_event", 70, 50)  # on n2: drag it
    _mouse(ed, "motion_notify_event", 80, 60)
    _mouse(ed, "button_release_event", 80, 60)
    assert _xy(ed)["n2"] == pytest.approx((80, 60), abs=0.5)
    assert "Moved point 'n2'" in html.unescape(ed._help.value)
    _mouse(ed, "button_press_event", 150, 50, button=3)  # right click on n3: deleted
    assert "n3" not in _xy(ed)
    assert ed.point_changes == {"moved": ["n2"], "added": ["point_005"], "deleted": ["n3"]}
    ed._undo_step()  # n3 back
    ed._undo_step()  # n2 back where it was
    ed._undo_step()  # the new point gone
    assert _xy(ed) == {n: (p.x, p.y) for n, p in NUCLEI}


def test_point_problems_in_the_status_line():
    ed = _editor()
    status = ed._status.value
    assert "Points: 4; 1 outside every bounding area (red: no Voronoi cell)" in status
    assert "bounding areas without points (no Voronoi cells): empty" in status
    assert "bounding areas with one point (one Voronoi cell): right" in status
    ed2 = PolygonEditor(polygons=AREAS[:1], points=NUCLEI[:2])
    assert "each in one bounding area; every bounding area has points" in ed2._status.value


def test_review_queue_from_check_points():
    issues = sst.check_points(NUCLEI, AREAS)
    ed = PolygonEditor(polygons=AREAS, points=NUCLEI, focus=issues)
    labels = [item["label"] for item in ed._items]
    assert any("lost" in label and "point_outside" in label for label in labels)
    ed.go_to([i for i, lab in enumerate(labels) if "lost" in lab][0])
    (x0, x1) = sorted(ed.ax.get_xlim())
    assert x0 < 250 < x1  # the view is around the lost point
    assert "removed?" not in ed._status.value  # a point name is not a missing polygon


def test_cells_from_the_edited_points():
    ed = _editor(points=NUCLEI[:3])
    cells = dict(ed.cells())
    assert set(cells) == {"left_n1", "left_n2", "right_n3"}
    assert cells["left_n1"].area + cells["left_n2"].area == pytest.approx(100 * 100)


def test_p_key_chooses_points_and_does_not_pan():
    ed = PolygonEditor(polygons=AREAS, points=NUCLEI)
    toolbar = NavigationToolbar2(ed.fig.canvas)
    ed._wrap_navigation(toolbar)
    ed._take_over_keys(ed.fig.canvas, toolbar)
    KeyEvent("key_press_event", ed.fig.canvas, "p", x=10, y=10)._process()
    assert ed._mode.value == POINTS and ed._navigation() == "NONE"
    KeyEvent("key_press_event", ed.fig.canvas, "o", x=10, y=10)._process()  # matplotlib's own
    assert ed._navigation() == "ZOOM"


def test_points_outside_the_loaded_area_are_not_drawn():
    far = [(f"f{i}", Point(5000 + i, 5000)) for i in range(3)]
    ed = PolygonEditor(polygons=AREAS, points=NUCLEI + far, bbox=(0, 0, 200, 100))
    drawn = {ed._points[i][0] for i in ed._point_drawn}
    assert {"n1", "n2", "n3"} <= drawn and not drawn & {"f0", "f1", "f2"}
    assert np.asarray(ed._point_artist.get_offsets()).shape[0] == len(drawn)


def test_cells_preview_follows_the_points():
    ed = _editor(points=NUCLEI[:3])

    def preview_segments():
        dashed = [c for c in ed.ax.collections if getattr(c, "get_linestyle", None)
                  and c.get_linestyle()[0][1] is not None and len(c.get_segments())]  # fmt: skip
        return sum(len(c.get_segments()) for c in dashed)

    assert ed._show_cells.value and preview_segments() == 2  # the two cells of "left"
    _mouse(ed, "button_press_event", 50, 80)  # a third point in "left"
    assert preview_segments() == 3
    assert len(ed._cell_cache) == 1  # one area with several points: one cached entry
    ed._show_cells.value = False
    assert preview_segments() == 0
    assert PolygonEditor(polygons=AREAS, points=NUCLEI, show_cells=False)._show_cells.value is False


def test_wording_says_what_the_polygons_are():
    """Wording: "polygons" in polygon editing; with points, "polygons (bounding
    areas)", and "Voronoi cells"."""
    plain = PolygonEditor(polygons=AREAS)
    assert "Changes so far: polygons 0 edited, 0 added, 0 deleted." in plain._status.value
    assert "Get the polygons with .polygons()." in repr(plain)
    ed = _editor()
    _mouse(ed, "button_press_event", 40, 20)  # a point added
    assert (
        "Changes so far: polygons (bounding areas) 0 edited, 0 added, 0 deleted; points 0 "
        "moved, 1 added, 0 deleted." in ed._status.value
    )
    assert ed._show_cells.description == "Show Voronoi cells"
    ed._done()
    summary = ed.widget.children[0].value
    assert "Done</b>: polygons (bounding areas) 0 edited" in summary
    assert "the Voronoi cells with <code>.cells()</code>" in summary


def test_visual_arguments():
    """How points, Voronoi cells, vertices, labels, fills and reference
    outlines are drawn, as arguments with descriptive names."""
    from matplotlib.colors import to_rgba
    from matplotlib.text import Annotation, Text

    ed = PolygonEditor(
        polygons=AREAS, points=NUCLEI[:3], focus=["left"], reference=AREAS,
        point_marker_size=6, voronoi_cell_color="magenta", voronoi_cell_line_width=2,
        vertex_marker_size=4, label_font_size=11, highlight_fill_alpha=0.5,
        reference_outline_color="white",
    )  # fmt: skip
    assert set(ed._point_artist.get_sizes()) == {36}
    magenta = to_rgba("magenta")[:3]
    cells = [c for c in ed.ax.collections if len(c.get_edgecolor())
             and tuple(c.get_edgecolor()[0][:3]) == magenta]  # fmt: skip
    assert cells and cells[0].get_linewidth()[0] == 2
    assert tuple(ed._reference_lines.get_color()[0][:3]) == (1, 1, 1)
    patches, markers = ed._artists[0]  # "left", under review
    assert patches[0].get_facecolor()[3] == 0.5 and markers.get_markersize() == 4
    labels = [t for t in ed.ax.texts if isinstance(t, Text) and not isinstance(t, Annotation)]
    assert labels and all(t.get_fontsize() == 11 for t in labels)
    defaults = _editor()
    assert set(np.round(defaults._point_artist.get_sizes())) == {24}  # the default size
    for bad in ({"label_font_size": 0}, {"highlight_fill_alpha": 2},
                {"voronoi_cell_color": "nocolour"}):  # fmt: skip
        with pytest.raises(ValueError):
            PolygonEditor(polygons=AREAS, points=[], **bad)


def test_polygon_fill_neighbours_differ_and_highlight_stands_out():
    """A fill shows the spaces between polygons; touching polygons get
    different colours; the active polygon and those under review are filled more."""
    from shapely import STRtree

    grid = [(f"g{i}_{j}", box(10 * i, 10 * j, 10 * i + 10, 10 * j + 10))
            for i in range(6) for j in range(6)]  # fmt: skip
    calls = []
    original = PolygonEditor._polygon_fill
    PolygonEditor._polygon_fill = lambda self, visible: calls.append(1) or original(self, visible)
    try:
        plain = PolygonEditor(polygons=grid, polygon_fill_colors=["nocolour"])  # not even read
        plain._redraw()
    finally:
        PolygonEditor._polygon_fill = original
    assert calls == [] and plain._fill_palette == []  # alpha 0: no colouring at all
    assert all(p[0].get_facecolor()[3] == 0 for p, _ in plain._artists.values())  # no fill
    ed = PolygonEditor(polygons=grid, polygon_fill_alpha=0.4, focus=["g2_2"])
    geoms = np.array([g for _, g in grid], dtype=object)
    a, b = STRtree(geoms).query(geoms, predicate="intersects")
    colour = {i: ed._artists[i][0][0].get_facecolor() for i in range(len(grid))}
    assert all(colour[p][:3] != colour[q][:3] for p, q in zip(a, b, strict=True) if p != q)
    assert {round(c[3], 2) for i, c in colour.items() if grid[i][0] != "g2_2"} == {0.4}
    assert round(colour[[n for n, _ in grid].index("g2_2")][3], 2) == 0.65  # 0.4 + 0.25
    ed._selected = 0
    ed._redraw()
    assert round(ed._artists[0][0][0].get_facecolor()[3], 2) == 0.65
    low = PolygonEditor(polygons=grid, polygon_fill_alpha=0.1, focus=["g0_0"])
    assert round(low._artists[0][0][0].get_facecolor()[3], 2) == 0.35  # at least 0.25 above
    named = PolygonEditor(polygons=grid, polygon_fill_alpha=0.3, polygon_fill_colors="tab20")
    assert len(named._fill_palette) == 20
    for bad in ({"polygon_fill_alpha": 1.5},
                {"polygon_fill_alpha": 0.3, "polygon_fill_colors": ["nocolour"]},
                {"polygon_fill_alpha": 0.3, "polygon_fill_colors": []}):  # fmt: skip
        with pytest.raises(ValueError):
            PolygonEditor(polygons=grid, **bad)
