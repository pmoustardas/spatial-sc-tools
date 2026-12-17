"""Editor navigation: mode keys m/a/d/n shown in the buttons, Pan and
Zoom box versus the modes, Space held to pan, and Undo refused for a change out of view."""

import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, NavigationToolbar2
from shapely.geometry import box

from spatial_sc_tools.widgets import ADD, DELETE, DRAW, MOVE, PolygonEditor


def _editor(polygons=None):
    """An editor with a matplotlib toolbar (off-screen canvases have none)."""
    ed = PolygonEditor(
        polygons=polygons or [("a", box(0, 0, 20, 20)), ("far", box(900, 900, 920, 920))]
    )
    toolbar = NavigationToolbar2(ed.fig.canvas)
    ed._wrap_navigation(toolbar)
    return ed, toolbar


def _key(ed, key, kind="key_press_event"):
    KeyEvent(kind, ed.fig.canvas, key, x=10, y=10)._process()


def test_mode_buttons_show_their_keys():
    ed, _ = _editor()
    labels = [label for label, _ in ed._mode.options]
    assert labels == [
        "Move vertex (m)",
        "Add vertex (a)",
        "Delete vertex (d)",
        "Draw new polygon (n)",
    ]


def test_mode_keys_act_as_the_buttons():
    ed, toolbar = _editor()
    for key, mode in (("a", ADD), ("d", DELETE), ("n", DRAW), ("m", MOVE)):
        _key(ed, key)
        assert ed._mode.value == mode
    toolbar.pan()  # Pan on: no mode shown
    assert ed._navigation() == "PAN" and ed._mode.value is None
    _key(ed, "n")  # a mode key switches Pan off and chooses the mode
    assert ed._navigation() == "NONE" and ed._mode.value == DRAW


def test_pan_and_zoom_hide_the_mode_and_restore_it():
    ed, toolbar = _editor()
    ed._mode.value = ADD
    toolbar.zoom()
    assert ed._mode.value is None
    toolbar.zoom()  # off again: the last mode comes back
    assert ed._mode.value == ADD
    toolbar.pan()
    ed._mode.value = DELETE  # a mode button pressed: Pan off
    assert ed._navigation() == "NONE" and ed._mode.value == DELETE


def test_space_held_pans_and_release_returns():
    ed, _ = _editor()
    ed._mode.value = DRAW
    ed._draw_points = [(1, 1), (5, 1)]  # a polygon being drawn survives the pan
    _key(ed, " ")
    assert ed._navigation() == "PAN" and ed._mode.value is None
    _key(ed, " ", "key_release_event")
    assert ed._navigation() == "NONE" and ed._mode.value == DRAW
    assert ed._draw_points == [(1, 1), (5, 1)]


def test_undo_refused_when_the_change_is_out_of_view():
    ed, _ = _editor()
    ed._selected = 1
    ed._delete_selected()  # 'far' deleted
    ed.ax.set_xlim(0, 100)
    ed.ax.set_ylim(100, 0)  # 'far' (900-920) is outside the view
    ed._undo_step()
    assert "Not undone" in ed._help.value and "far" in ed._help.value
    assert [e[0] for e in ed.polygons()] == ["a"]
    ed.ax.set_xlim(850, 1000)
    ed.ax.set_ylim(1000, 850)  # there now
    ed._undo_step()
    assert [e[0] for e in ed.polygons()] == ["a", "far"]


# Snapping only where it is useful: targets from the view; off on dense
# polygons (more than snap_max_vertices on average), with "Move shared vertices together".


def _circle(name, cx, cy, n):
    from shapely.geometry import Polygon

    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return (name, Polygon(np.c_[cx + 10 * np.cos(t), cy + 10 * np.sin(t)]))


def test_snapping_off_on_dense_polygons():
    ed = PolygonEditor(polygons=[_circle("c1", 0, 0, 100), _circle("c2", 30, 0, 100)],
                       snap="edges", move_shared=True)  # fmt: skip
    assert ed._snap_blocked and ed._snap.disabled and ed._move_shared.disabled
    assert ed._snap_add_vertex.disabled
    assert "100 vertices on average (more than 60)" in ed._status.value
    assert "simplify_polygons" in ed._status.value
    assert ed._snap_targets(0) is None  # drags behave as "Off"
    assert ed._snap.value == "edges" and ed._move_shared.value  # the choices are kept
    ok = PolygonEditor(polygons=[_circle("c1", 0, 0, 40)], snap="edges", snap_max_vertices=None)
    assert not ok._snap_blocked and ok._snap_targets(0) is not None
    sparse = PolygonEditor(polygons=[_circle("c1", 0, 0, 100)], snap_max_vertices=200)
    assert not sparse._snap_blocked
    with pytest.raises(ValueError, match="snap_max_vertices"):
        PolygonEditor(polygons=[("a", box(0, 0, 9, 9))], snap_max_vertices=2)


def test_snap_targets_only_from_the_view():
    ed = PolygonEditor(polygons=[("a", box(0, 0, 20, 20)), ("b", box(25, 0, 45, 20)),
                                 ("c", box(500, 500, 520, 520))], snap="edges")  # fmt: skip
    ed.ax.set_xlim(-5, 60)
    ed.ax.set_ylim(40, -5)
    owners = set(ed._snap_targets(0)["vertices"][0].tolist())
    assert 1 in owners and 2 not in owners  # 'c' is outside the view


def test_snapping_back_when_the_area_is_sparse():
    """Greyed out also means switched off, and back on in an area below the limit."""
    dense = [_circle(f"d{i}", 30 * i, 0, 100) for i in range(3)]
    sparse = [("s1", box(1000, 0, 1020, 20)), ("s2", box(1020, 0, 1040, 20))]
    ed = PolygonEditor(polygons=dense + sparse, snap="vertices", move_shared=True)
    ed._update_snap_availability([0, 1, 2])
    assert ed._snap_blocked and ed._snap_targets(3) is None
    assert ed._start_drag(3, 1, moved=False)["partners"] == []  # not moved together
    ed._visible_set = {3, 4}
    ed.ax.set_xlim(990, 1050)
    ed.ax.set_ylim(30, -10)
    ed._update_snap_availability([3, 4])
    assert not ed._snap_blocked and not ed._snap.disabled and not ed._move_shared.disabled
    assert ed._snap_targets(3) is not None
    assert ed._start_drag(3, 1, moved=False)["partners"] == [(4, 2, 0)]  # s2's shared corner
