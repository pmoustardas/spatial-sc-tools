"""Issues reported by subdivide_overlaps, and check_polygons."""

import logging

import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon, box

import spatial_sc_tools as sst
from spatial_sc_tools.geometries import _refine_intersection_points_shared_point, _snap_pair


def test_input_list_not_modified():
    polygons = [("a", box(0, 0, 10, 10)), ("b", box(8, 0, 18, 10))]
    before = list(polygons)
    result = sst.subdivide_overlaps(polygons, plot=False)
    assert polygons == before
    assert result is not polygons


def test_no_issues_for_a_clean_cut():
    polygons = [("a", box(0, 0, 10, 10)), ("b", box(8, 0, 18, 10))]
    result, issues = sst.subdivide_overlaps(polygons, plot=False, return_issues=True)
    assert list(issues.columns) == ["polygon_1", "polygon_2", "issue", "description"]
    assert sst.check_polygons(result).empty


def test_contained_is_reported_and_next_polygon_still_processed():
    # "inner" lies inside "outer". After removing it, "outer" moves into its position
    # and must still be compared with "c".
    polygons = [
        ("inner", box(2, 2, 4, 4)),
        ("outer", box(0, 0, 10, 10)),
        ("c", box(8, 0, 18, 10)),
    ]
    result, issues = sst.subdivide_overlaps(polygons, plot=False, return_issues=True)
    assert [n for n, _ in result] == ["outer", "c"]
    contained = issues[issues["issue"] == "contained"]
    assert contained[["polygon_1", "polygon_2"]].values.tolist() == [["inner", "outer"]]
    assert sst.check_polygons(result).empty  # no overlap left between outer and c


def test_pieces_dropped_reported_with_area():
    # Two crossing bars: each cuts the other into two pieces. The horizontal bar loses
    # a 100 px² piece, the vertical bar a 50 px² piece.
    polygons = [("bar", box(0, 0, 30, 10)), ("cross", box(10, -5, 20, 15))]
    result, issues = sst.subdivide_overlaps(polygons, plot=False, return_issues=True)
    dropped = issues[issues["issue"] == "pieces_dropped"]
    assert dropped[["polygon_1", "polygon_2"]].values.tolist() == [
        ["bar", "cross"],
        ["cross", "bar"],
    ]
    assert "100.0 px²" in dropped["description"].iloc[0]
    assert "50.0 px²" in dropped["description"].iloc[1]
    assert sst.check_polygons(result).empty


def test_check_polygons_finds_problems():
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    detailed = Polygon([(100 + i, 100 + (i % 2)) for i in range(50)] + [(150, 120), (100, 120)])
    polygons = [
        ("a", box(0, 0, 10, 10)),
        ("b", box(5, 0, 15, 10)),  # overlaps a by 50 px²
        ("bow", bowtie),
        ("multi", MultiPolygon([box(50, 50, 55, 55), box(60, 60, 65, 65)])),
        ("detailed", detailed),
        ("gone", None),
        ("a", box(200, 200, 210, 210)),  # duplicate name
    ]
    found = sst.check_polygons(polygons, max_vertices=40)
    by_issue = {k: g[["polygon_1", "polygon_2"]].values.tolist() for k, g in found.groupby("issue")}
    assert by_issue["overlap"] == [["a", "b"]]
    assert ["bow", ""] in by_issue["invalid"]
    assert by_issue["multipart"] == [["multi", ""]]
    assert by_issue["too_many_vertices"] == [["detailed", ""]]
    assert by_issue["empty"] == [["gone", ""]]
    assert by_issue["duplicate_name"] == [["a", ""]]
    assert "50.0 px²" in found[found["issue"] == "overlap"]["description"].iloc[0]
    assert "too_many_vertices" not in set(sst.check_polygons(polygons, max_vertices=None)["issue"])
    # default: the loader's limit (1000), so 52 vertices are fine
    assert "too_many_vertices" not in set(sst.check_polygons(polygons)["issue"])
    many = Polygon([(i, i % 2) for i in range(1001)] + [(500, 50)])
    assert "too_many_vertices" in set(sst.check_polygons([("many", many)])["issue"])


def test_check_polygons_accepts_geodataframe(polygons_gdf):
    found = sst.check_polygons(polygons_gdf)
    assert found[found["issue"] == "overlap"][["polygon_1", "polygon_2"]].values.tolist() == [
        ["ID_1", "ID_2"]
    ]


# Two quadrilaterals whose overlap has 4 crossing points and no single point shared
# by both polygons: reported as a complex intersection.
COMPLEX_PAIR = [
    (
        "cell_a",
        Polygon([(79.25, 63.75), (46.75, 64.25), (57.5, 2.25), (103.5, 5.25)]),
    ),
    (
        "cell_b",
        Polygon([(49, 65), (6.75, 50.75), (4, 18.5), (59.5, 2.25)]),
    ),
]


@pytest.mark.parametrize(
    "cut_points, handled, also",
    [
        ("farthest", "cut between the two farthest crossing points instead", None),
        ("shared_point", "no boundary cut was made", "trimmed"),
    ],
)
def test_complex_intersection_reported_in_both_modes(
    cut_points, handled, also, caplog, monkeypatch
):
    monkeypatch.setattr(logging.getLogger("spatial_sc_tools"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="spatial_sc_tools"):
        result, issues = sst.subdivide_overlaps(
            COMPLEX_PAIR, plot=False, return_issues=True, cut_points=cut_points
        )
    row = issues[issues["issue"] == "complex_intersection"]
    assert row[["polygon_1", "polygon_2"]].values.tolist() == [["cell_a", "cell_b"]]
    assert "4 crossing points" in row["description"].iloc[0]
    assert "no common point found" in row["description"].iloc[0]
    assert handled in row["description"].iloc[0]
    if also:
        assert also in set(issues["issue"])
    assert "Complex intersection geometry for polygons 'cell_a'" in caplog.text
    assert sst.check_polygons(result).empty  # cut or trimmed: no overlap left


def test_cut_points_modes_give_different_cuts():
    farthest = dict(sst.subdivide_overlaps(COMPLEX_PAIR, plot=False))
    shared = dict(sst.subdivide_overlaps(COMPLEX_PAIR, plot=False, cut_points="shared_point"))
    assert not farthest["cell_a"].equals(shared["cell_a"])
    with pytest.raises(ValueError, match="cut_points"):
        sst.subdivide_overlaps(COMPLEX_PAIR, plot=False, cut_points="nearest")


def test_shared_point_method():
    # The "shared_point" method: the point on both polygons, and the point outside both
    # polygons farthest from it.
    a, b = box(0, 0, 10, 10), box(10, 0, 20, 10)  # share the vertices (10, 0) and (10, 10)
    points = [Point(10, 0), Point(30, 30), Point(25, 5), Point(5, 5)]
    shared, far = _refine_intersection_points_shared_point(points, a, box(10, 0, 20, 5))
    assert (shared.x, shared.y) == (10, 0) and (far.x, far.y) == (30, 30)
    with pytest.raises(ValueError, match="more than one common point"):
        _refine_intersection_points_shared_point(points + [Point(10, 10)], a, b)
    with pytest.raises(ValueError, match="no common point found"):
        _refine_intersection_points_shared_point([Point(30, 30), Point(5, 5)], a, b)


def test_snap_pair_merges_and_unifies_vertices():
    # Left square with a near-duplicate vertex (0.001 px apart); right square whose corners
    # lie 0.001 px from the left square's corners. Tolerance 0.01 px.
    left = Polygon([(0, 0), (10, 0), (10.001, 0.0), (10, 10), (0, 10)])
    right = Polygon([(10.001, 0.001), (20, 0), (20, 10), (10.001, 10.001)])
    new_left, new_right, removed = _snap_pair(left, right, 0.01)
    assert removed == 1 and len(new_left.exterior.coords) - 1 == 4
    shared = set(new_left.exterior.coords) & set(new_right.exterior.coords)
    assert shared == {(10.0, 0.0), (10.0, 10.0)}  # exactly the same coordinates now
    assert new_left.is_valid and new_right.is_valid


def test_snap_pair_keeps_shapes_it_cannot_improve():
    a, b = box(0, 0, 10, 10), box(20, 0, 30, 10)  # nothing within the tolerance
    new_a, new_b, removed = _snap_pair(a, b, 0.01)
    assert new_a is a and new_b is b and removed == 0


def test_subdivide_with_snapping_leaves_no_tiny_edges():
    # The complex pair (cut along a straight line) plus a neighbour sharing a corner.
    polygons = COMPLEX_PAIR + [("box", box(103.5, 5.25, 140, 45))]
    result = sst.subdivide_overlaps(polygons, plot=False, snap_tolerance=0.01)
    assert sst.check_polygons(result).empty
    for _, poly in result:
        coords = np.asarray(poly.exterior.coords)
        assert np.hypot(*np.diff(coords, axis=0).T).min() > 0.01


def test_snap_tolerance_must_be_positive():
    with pytest.raises(ValueError, match="snap_tolerance"):
        sst.subdivide_overlaps(COMPLEX_PAIR, plot=False, snap_tolerance=0)


def test_flat_vertices_and_spikes_removed():
    from spatial_sc_tools.geometries import _drop_flat_vertices

    # A square with a needless point on its bottom edge and a zero-width spike on its right
    # edge: out to (30, 5) and back along the same line.
    coords = [(0, 0), (5, 0.001), (10, 0), (10, 5), (30, 5), (10, 5.000001), (10, 10), (0, 10)]
    cleaned = {tuple(c) for c in _drop_flat_vertices(coords, 0.01)}
    assert (5, 0.001) not in cleaned and (30, 5) not in cleaned
    assert Polygon(list(cleaned)).convex_hull.equals(box(0, 0, 10, 10))


# ---------------------------------------------------------------- simplify_polygons


def _staircase_cells():
    """Two cells sharing a staircase border, and a third touching both along the top."""
    import numpy as np

    stair = [(10.0, y) if k % 2 == 0 else (10.5, y) for k, y in enumerate(np.arange(0, 10.5, 0.5))]
    left = Polygon([(0, 0), *stair, (0, 10)])
    right = Polygon([(20, 0), (20, 10), *stair[::-1]])
    top = Polygon([(0, 10), (10, 10), (20, 10), (20, 15), (0, 15)])  # (10, 10): where all meet
    return [("left", left, "a"), ("right", right, "b"), ("top", top, "c"), ("missing", None, "d")]


def test_simplify_polygons_keeps_shared_borders_identical():
    import shapely

    cells = _staircase_cells()
    simple = sst.simplify_polygons(cells, 1.0)
    assert [(n, f) for n, _, f in simple] == [
        ("left", "a"),
        ("right", "b"),
        ("top", "c"),
        ("missing", "d"),
    ]
    assert simple[3][1] is None
    before = [len(g.exterior.coords) for _, g, _ in cells[:3]]
    after = [len(g.exterior.coords) for _, g, _ in simple[:3]]
    assert after[0] < before[0] and after[1] < before[1]  # the staircase is gone
    shapes = [g for _, g, _ in simple[:3]]
    assert shapely.coverage_is_valid(shapes)  # no overlaps, borders still matching
    assert shapes[0].intersection(shapes[1]).area == 0
    assert shapes[0].intersection(shapes[1]).length > 9  # still one shared border
    for corner in [(10.0, 0.0), (10.0, 10.0)]:  # ends of the shared border stay in place
        assert all(corner in list(g.exterior.coords) for g in shapes[:2])
    # only the shared borders: the outer edges keep their vertices
    inner_only = sst.simplify_polygons(cells, 1.0, simplify_outer_edges=False)
    assert len(inner_only[2][1].exterior.coords) == len(cells[2][1].exterior.coords)


def test_simplify_polygons_geodataframe_and_warning():
    gdf = sst.polygons_to_geodataframe([e for e in _staircase_cells() if e[1] is not None])
    simple = sst.simplify_polygons(gdf, 1.0)
    assert list(simple.columns) == list(gdf.columns) and simple["name"].tolist() == [
        "left",
        "right",
        "top",
    ]
    overlapping = [("a", box(0, 0, 10, 10)), ("b", box(5, 0, 15, 10))]
    with pytest.warns(UserWarning, match="do not match"):
        sst.simplify_polygons(overlapping, 1.0)


def test_simplify_polygons_closes_junction_gaps():
    import shapely

    # Three cells meeting around a 0.25 px² triangle, as outlines traced from a pixel mask
    a = Polygon([(0, 5), (4.5, 5), (5.5, 5), (10, 5), (10, 10), (0, 10)])
    b = Polygon([(0, 0), (5, 0), (5, 4.5), (4.5, 5), (0, 5)])
    c = Polygon([(5, 0), (10, 0), (10, 5), (5.5, 5), (5, 4.5)])
    cells = [("a", a), ("b", b), ("c", c)]
    assert len(shapely.unary_union([a, b, c]).interiors) == 1  # the gap
    closed = sst.simplify_polygons(cells, 0, close_junctions_px2=0.5)
    shapes = [g for _, g in closed]
    assert len(shapely.unary_union(shapes).interiors) == 0  # gap closed
    assert shapely.coverage_is_valid(shapes)
    centre = (5.0, 4.833333333333333)
    assert all(
        any(abs(x - centre[0]) < 1e-9 and abs(y - centre[1]) < 1e-9 for x, y in g.exterior.coords)
        for g in shapes
    )  # fmt: skip  -- one point shared by all three
    assert sum(g.area for g in shapes) == pytest.approx(100)  # the gap went to the cells
    # Gaps above the threshold stay open
    kept = sst.simplify_polygons(cells, 0, close_junctions_px2=0.1)
    assert len(shapely.unary_union([g for _, g in kept]).interiors) == 1
