"""resolve_overlaps: each overlap divided along its middle, own areas untouched, an exact
tiling, gaps kept (narrow ones closed), holes kept; and reading/writing holes."""

import random
import zipfile

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import Polygon, box

import spatial_sc_tools as sst


def _resolve(polygons, **kwargs):
    return dict(sst.resolve_overlaps(polygons, plot=False, **kwargs))


def test_pair_divided_in_the_middle():
    result = _resolve([("a", box(0, 0, 12, 10)), ("b", box(10, 0, 20, 10))])
    assert result["a"].bounds == pytest.approx((0, 0, 11, 10))
    assert result["b"].bounds == pytest.approx((11, 0, 20, 10))


def test_junction_is_an_exact_tiling_and_own_areas_are_kept():
    cells = [("a", box(0, 0, 11, 11)), ("b", box(9, 0, 20, 11)), ("c", box(0, 9, 20, 20)),
             ("d", box(18, 5, 30, 25))]  # fmt: skip
    result = _resolve(cells)
    geoms = list(result.values())
    assert shapely.coverage_is_valid(geoms)  # neighbours share their borders exactly
    union = shapely.union_all([g for _, g in cells])
    assert sum(g.area for g in geoms) == pytest.approx(union.area)
    for name, geom in cells:
        others = shapely.union_all([g for n, g in cells if n != name])
        assert geom.difference(others).difference(result[name]).area < 1e-6  # own area kept


def test_result_does_not_depend_on_the_order():
    rng = random.Random(1)
    cells = [(f"c{i}", box(x, y, x + 12, y + 12)) for i, (x, y) in
             enumerate([(0, 0), (10, 1), (21, 0), (1, 10), (11, 11), (20, 9)])]  # fmt: skip
    first = _resolve(cells)
    for _ in range(3):
        rng.shuffle(cells)
        again = _resolve(cells)
        assert all(again[n].symmetric_difference(first[n]).area < 1e-6 for n in first)


def _gap_cells(gap):
    """a and b side by side, ``gap`` px apart; c and d across their top and bottom ends, so
    the gap between a and b is enclosed."""
    return [
        ("a", box(0, 0, 10, 10)),
        ("b", box(10 + gap, 0, 20, 10)),
        ("c", box(-1, 9.5, 21, 12)),
        ("d", box(-1, -2, 21, 0.5)),
    ]


def test_narrow_enclosed_gap_closed_along_its_middle():
    result = _resolve(_gap_cells(0.3))  # default close_gaps_px 0.5
    border = result["a"].intersection(result["b"])
    assert border.length == pytest.approx(9, abs=0.01)  # a and b now meet (y 0.5 to 9.5)
    assert shapely.get_coordinates(border)[:, 0] == pytest.approx(10.15)  # in the middle
    union = shapely.union_all(list(result.values()))
    assert not [r for r in union.interiors if Polygon(r).area > 1e-6]  # no gap left inside
    assert result["a"].area >= 100 - 2 * 10 * 0.5 + 1e-9  # a keeps its own area at least
    # the 0.5 px overlaps with c and d, thinner than the simplification, divided in the middle
    assert result["a"].bounds[1::2] == pytest.approx((0.25, 9.75))


def test_open_wide_and_switched_off_gaps_kept():
    open_gap = _resolve([("a", box(0, 0, 10, 10)), ("b", box(10.3, 0, 20, 10))])
    assert open_gap["a"].distance(open_gap["b"]) == pytest.approx(0.3)  # opens to the outside
    wide = _resolve(_gap_cells(2))
    assert wide["a"].distance(wide["b"]) == pytest.approx(2)  # wider than 0.5 px
    off = _resolve(_gap_cells(0.3), close_gaps_px=None)
    assert off["a"].distance(off["b"]) == pytest.approx(0.3)


def test_contained_cell_removed_and_hole_with_island_kept():
    ring = Polygon(
        [(0, 0), (30, 0), (30, 30), (0, 30)], holes=[[(10, 10), (20, 10), (20, 20), (10, 20)]]
    )
    result, issues = sst.resolve_overlaps(
        [("ring", ring), ("island", box(12, 12, 18, 18)), ("small", box(1, 1, 3, 3))],
        plot=False, return_issues=True,
    )  # fmt: skip
    kept = dict(result)
    assert len(kept["ring"].interiors) == 1 and kept["ring"].area == pytest.approx(800)
    assert kept["island"].equals(box(12, 12, 18, 18))
    row = issues.set_index("polygon_1").loc["small"]
    assert row["issue"] == "contained" and row["polygon_2"] == "ring"
    assert list(issues.columns) == ["polygon_1", "polygon_2", "issue", "description"]


def test_middle_lines_simple_and_outer_outlines_kept():
    # Slanted overlapping cells: the middle line runs from the middle of the shared bottom
    # stretch (x 8-10) to the middle of the shared top stretch (x 11-13), straight
    a = Polygon([(0, 0), (10, 0), (13, 20), (0, 20)])
    b = Polygon([(8, 0), (20, 0), (20, 20), (11, 20)])
    raw = _resolve([("a", a), ("b", b)], max_line_vertices=None, simplify_px=None)
    simple = _resolve([("a", a), ("b", b)])
    assert len(simple["a"].exterior.coords) < len(raw["a"].exterior.coords)
    border = simple["a"].intersection(simple["b"])
    assert len(shapely.get_coordinates(border)) == 2  # one straight line
    assert sorted(map(tuple, shapely.get_coordinates(border))) == [(9, 0), (12, 20)]
    assert shapely.coverage_is_valid([simple["a"], simple["b"]])
    for corner in [(0, 0), (0, 20), (20, 0), (20, 20)]:  # drawn outer corners stay
        assert any(shapely.Point(corner).distance(g.exterior) < 1e-9 for g in simple.values())


@pytest.mark.parametrize("first", ["A", "B"])
def test_cell_drawn_across_another(first):
    a, b = box(0, 10, 40, 20), box(15, 0, 25, 30)  # B right across A: a cross
    cells = [("A", a), ("B", b)] if first == "A" else [("B", b), ("A", a)]
    result, issues = sst.resolve_overlaps(cells, plot=False, return_issues=True)
    kept = dict(result)
    # A would lose 150 px² if cut, B 100: A gets the overlap and stays whole; B loses 100
    assert kept["A"].equals(a) and kept["B"].area == pytest.approx(100)
    assert list(zip(issues["polygon_1"], issues["issue"], strict=True)) == [("B", "pieces_dropped")]


def test_cell_drawn_up_to_the_far_edge_of_another():
    a, b = box(0, 10, 40, 20), box(15, 0, 25, 20)  # B reaches A's far edge: A would be cut
    result, issues = sst.resolve_overlaps([("A", a), ("B", b)], plot=False, return_issues=True)
    kept = dict(result)
    assert kept["A"].equals(a) and kept["B"].equals(box(15, 0, 25, 10)) and issues.empty


def test_issues_combine_with_correct_polygons():
    polygons = [("a", box(0, 0, 10, 10)), ("b", box(8, 0, 18, 10))]
    corrected, issues1 = sst.correct_polygons(polygons, return_issues=True)
    _, issues2 = sst.resolve_overlaps(corrected, plot=False, return_issues=True)
    assert list(pd.concat([issues1, issues2]).columns) == list(issues2.columns)


# ---------------------------------------------------------------- holes in ROI files


def test_holes_written_as_composite_rois_and_read_back(tmp_path):
    ring = Polygon([(100, 100), (400, 100), (400, 400), (100, 400)],
                   holes=[[(150, 150), (250, 150), (250, 250), (150, 250)]])  # fmt: skip
    polygons = [("ring", ring), ("island", box(170, 170, 230, 230))]
    sst.polygons_to_imagej_rois(polygons, "holes.zip", subdir="")
    kept = dict(sst.load_polys_from_roi("holes.zip", subdir="", keep_holes=True))
    assert kept["ring"].equals(ring) and kept["island"].equals(box(170, 170, 230, 230))
    default = dict(sst.load_polys_from_roi("holes.zip", subdir=""))  # holes dropped, by default
    assert not default["ring"].interiors and default["ring"].area == 90000


def test_nested_zip_skipped(tmp_path, caplog):
    sst.polygons_to_imagej_rois([("a", box(0, 0, 10, 10))], "inner.zip", subdir="")
    with zipfile.ZipFile(tmp_path / "outer.zip", "w") as outer:
        with zipfile.ZipFile(tmp_path / "inner.zip") as inner:
            for name in inner.namelist():
                outer.writestr(name, inner.read(name))
        outer.write(tmp_path / "inner.zip", "inner.zip")
    polygons = sst.load_polys_from_roi("outer.zip", subdir="")
    assert [n for n, _ in polygons] == ["a"]
    assert "zip inside the zip" in caplog.text


def test_subdivide_overlaps_warns_about_holes():
    ring = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], holes=[[(2, 2), (4, 2), (4, 4)]])
    with pytest.warns(UserWarning, match="resolve_overlaps"):
        sst.subdivide_overlaps([("ring", ring), ("b", box(8, 0, 12, 10))], plot=False)


def test_a_moved_bit_goes_to_a_neighbour_that_kept_a_polygon():
    """A separate bit of overlap is handed to a neighbour covering it; never to one that kept
    no polygon."""
    from shapely.geometry import box

    from spatial_sc_tools.geometries import _assemble

    a_own = box(0, 0, 10, 10)  # polygon 0's own area
    bit = box(20, 0, 22, 2)  # overlap of 0 with others, apart from 0's own area
    u_bit = box(22, 0, 23, 1)  # an overlap piece polygon 2 keeps, next to the bit (no own area)
    pieces = np.array([a_own, bit, u_bit], dtype=object)
    reps = shapely.point_on_surface(pieces)
    own = [a_own, Polygon(), Polygon()]  # 1 and 2 cover no area alone
    names = ["A", "T", "U"]

    # the bit's only neighbour, T, keeps no polygon: the bit is left empty, and said so
    issues = []
    owners = [[0], [0, 1], [2]]
    result, _, _ = _assemble(pieces, reps, owners, np.array([0, 0, 2]), own, names, issues, 3)
    assert result[1] is None
    assert [row[1:] for row in issues] == [
        ("", "pieces_moved", "a separate piece of 4.0 px² left empty")
    ]

    # T keeps nothing, U keeps a polygon: the bit goes to U
    issues = []
    owners = [[0], [0, 1, 2], [2]]
    result, _, _ = _assemble(pieces, reps, owners, np.array([0, 0, 2]), own, names, issues, 3)
    assert result[1] is None and result[2].area == pytest.approx(1 + 4)
    assert issues[0][1:3] == ("U", "pieces_moved") and "given to 'U'" in issues[0][3]
