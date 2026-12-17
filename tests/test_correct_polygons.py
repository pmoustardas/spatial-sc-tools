"""correct_polygons: near-duplicates (largest first, spatial index), make_valid repairs with
the piece outside other polygons, counterclockwise orientation; the issues table."""

import random

import pandas as pd
import pytest
from shapely.geometry import Polygon, box

import spatial_sc_tools as sst

# A bowtie (figure 8) crossing at (2, 2): left lobe 4 px², right lobe 64 px².
BOWTIE = Polygon([(0, 0), (10, 10), (10, -6), (0, 4)])


def _names(result):
    return [entry[0] for entry in result]


def test_duplicates_keep_the_larger_whatever_the_order():
    # Chain: "small" lies in "big"; "mid" too: the largest is kept, whatever the order.
    polygons = [
        ("mid", box(0, 0, 8, 10)),
        ("small", box(6, 0, 10, 4)),
        ("big", box(0, 0, 12, 12)),
        ("apart", box(50, 50, 60, 60)),
    ]
    expected = {"big", "apart"}
    for _ in range(10):
        random.shuffle(polygons)
        assert set(_names(sst.correct_polygons(polygons))) == expected
    result, issues = sst.correct_polygons(polygons, return_issues=True)
    dup = issues[issues["issue"] == "duplicate"].set_index("polygon_1")
    assert set(dup.index) == {"mid", "small"} and set(dup["polygon_2"]) == {"big"}
    assert list(issues.columns) == ["polygon_1", "polygon_2", "issue", "description"]


def test_threshold_and_equal_polygons():
    a, b = box(0, 0, 10, 10), box(5, 0, 15, 10)  # overlap: 50 % of each
    assert len(sst.correct_polygons([("a", a), ("b", b)])) == 2
    assert len(sst.correct_polygons([("a", a), ("b", b)], overlap_threshold=0.4)) == 1
    # Identical polygons: the first in the list is kept
    assert _names(sst.correct_polygons([("x", a), ("y", box(0, 0, 10, 10))])) == ["x"]


def test_order_extra_fields_and_orientation():
    clockwise = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)])
    with_hole = Polygon([(20, 0), (20, 10), (30, 10), (30, 0)], holes=[[(22, 2), (24, 2), (24, 4)]])
    result = sst.correct_polygons([("b", clockwise, "x"), ("a", with_hole, "y")])
    assert _names(result) == ["b", "a"] and [e[2] for e in result] == ["x", "y"]
    assert all(e[1].exterior.is_ccw for e in result)
    assert not result[1][1].interiors  # holes are removed, by design


def test_holes_removed_and_reported():
    ring = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], holes=[[(2, 2), (4, 2), (4, 4), (2, 4)]])
    result, issues = sst.correct_polygons([("ring", ring)], return_issues=True)
    assert not result[0][1].interiors and result[0][1].area == pytest.approx(100)
    row = issues.iloc[0]
    assert row["issue"] == "holes_removed" and "1 hole(s), 4.0 px²" in row["description"]
    # Without its hole a polygon can become a near-duplicate of one drawn inside the hole
    inner = ("inner", box(2, 2, 4, 4))
    assert _names(sst.correct_polygons([("ring", ring), inner], overlap_threshold=0.6)) == ["ring"]


def test_invalid_polygon_keeps_the_piece_outside_other_polygons():
    # Alone: the larger lobe is kept
    result, issues = sst.correct_polygons([("bow", BOWTIE)], return_issues=True)
    assert result[0][1].area == pytest.approx(64) and result[0][1].is_valid
    assert list(issues["issue"]) == ["repaired"] and "60.0 px² left out" not in issues.iloc[0, 3]
    assert "4.0 px² left out" in issues.iloc[0, 3]
    # The larger lobe lies under another polygon: the smaller lobe is kept, and reported
    cover = ("cover", box(2, -6, 10, 10))
    result, issues = sst.correct_polygons([("bow", BOWTIE), cover], overlap_threshold=0.95,
                                          return_issues=True)  # fmt: skip
    kept = dict((n, g) for n, g in result)["bow"]
    assert kept.area == pytest.approx(4)
    row = issues[issues["issue"] == "kept_not_largest"].iloc[0]
    assert (row["polygon_1"], row["polygon_2"]) == ("bow", "cover")


def test_invalid_polygons_count_with_their_whole_area_for_duplicates():
    # The bowtie's stand-in for comparing is both lobes (68 px²): 94 % under "cover"
    _, issues = sst.correct_polygons([("bow", BOWTIE), ("cover", box(2, -6, 10, 10))],
                                     return_issues=True)  # fmt: skip
    assert issues.set_index("polygon_1").loc["bow", "issue"] == "duplicate"


def test_empty_polygons_removed():
    result, issues = sst.correct_polygons([("e", Polygon()), ("a", box(0, 0, 1, 1))],
                                          return_issues=True)  # fmt: skip
    assert _names(result) == ["a"] and list(issues["issue"]) == ["empty"]


def test_issues_combine_with_subdivide_overlaps():
    polygons = [("a", box(0, 0, 10, 10)), ("b", box(8, 0, 18, 10)), ("c", box(1, 1, 3, 3))]
    corrected, issues1 = sst.correct_polygons(polygons, return_issues=True)
    _, issues2 = sst.subdivide_overlaps(corrected, plot=False, return_issues=True)
    combined = pd.concat([issues1, issues2], ignore_index=True)
    assert list(combined.columns) == ["polygon_1", "polygon_2", "issue", "description"]
    assert "duplicate" in set(combined["issue"])  # "c" lies inside "a"


def test_keep_holes():
    ring = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], holes=[[(2, 2), (8, 2), (8, 8), (2, 8)]])
    inner = ("inner", box(3, 3, 7, 7))  # a cell drawn in the hole
    result, issues = sst.correct_polygons(
        [("ring", ring), inner], keep_holes=True, return_issues=True
    )
    assert _names(result) == ["ring", "inner"] and issues.empty  # not a duplicate: in the hole
    kept = dict(result)["ring"]
    assert len(kept.interiors) == 1 and kept.exterior.is_ccw and not kept.interiors[0].is_ccw
