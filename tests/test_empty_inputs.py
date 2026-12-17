"""Functions given an empty polygon list (or no cells) return at once, with a warning."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

import spatial_sc_tools as sst

EMPTY_GDF = sst.polygons_to_geodataframe([])


@pytest.mark.parametrize(
    "name, call, expected",
    [
        ("check_polygons", lambda: sst.check_polygons([]), "table"),
        ("check_polygons", lambda: sst.check_polygons(EMPTY_GDF), "table"),
        ("resolve_overlaps", lambda: sst.resolve_overlaps([], plot=True), []),
        ("subdivide_overlaps", lambda: sst.subdivide_overlaps([], plot=True), []),
        ("simplify_polygons", lambda: sst.simplify_polygons([]), []),
        ("voronoi_cells", lambda: sst.voronoi_cells([("p", Point(1, 1))], []), []),
    ],
)
def test_empty_polygon_list_returns_at_once(name, call, expected):
    with pytest.warns(UserWarning, match=f"{name}: the .* is empty; nothing to do"):
        result = call()
    if expected == "table":
        assert result.empty and list(result.columns) == list(sst.check_polygons([("a", None)]))
    else:
        assert result == expected


def test_empty_list_with_return_issues():
    for func in (sst.resolve_overlaps, sst.subdivide_overlaps):
        with pytest.warns(UserWarning, match="nothing to do"):
            polygons, issues = func([], plot=False, return_issues=True)
        assert polygons == [] and issues.empty
        assert list(issues.columns) == ["polygon_1", "polygon_2", "issue", "description"]


def test_simplify_empty_geodataframe():
    with pytest.warns(UserWarning, match="simplify_polygons: the polygon list is empty"):
        result = sst.simplify_polygons(EMPTY_GDF)
    assert result.empty and list(result.columns) == list(EMPTY_GDF.columns)


def test_only_missing_polygons():
    """Missing (None) or empty polygons only: reported or kept as they are, no crash."""
    missing = [("a", None), ("b", Polygon())]
    assert list(sst.check_polygons(missing)["issue"]) == ["empty", "empty"]
    assert sst.simplify_polygons(missing) == missing


def test_make_spatial_anndata_without_cells():
    cells = ad.AnnData(np.zeros((0, 2)), obs=pd.DataFrame({"id": pd.Series([], dtype=str)}))
    image = np.zeros((20, 20, 3), np.uint8)
    with pytest.warns(UserWarning, match="make_spatial_anndata: cells has no rows"):
        result = sst.make_spatial_anndata(cells, EMPTY_GDF, image)
    assert result.n_obs == 0 and result is not cells


@pytest.mark.parametrize("func", [sst.subdivide_overlaps, sst.resolve_overlaps])
def test_missing_polygons_left_out_of_overlap_methods(func):
    """subdivide_overlaps and resolve_overlaps leave a missing polygon out with a warning,
    and list it as "empty"."""
    from shapely.geometry import box

    data = [("a", None), ("c", box(0, 0, 10, 10)), ("d", box(5, 0, 15, 10)), ("e", Polygon())]
    with pytest.warns(UserWarning, match="2 polygon.* missing or empty and were left out: a, e"):
        result, issues = func(data, plot=False, return_issues=True)
    assert [name for name, *_ in result] == ["c", "d"]
    empty = issues[issues["issue"] == "empty"]
    assert list(empty["polygon_1"]) == ["a", "e"]
    assert "contained" not in set(issues["issue"])
    with pytest.warns(UserWarning, match="missing or empty") as record:
        assert func([("a", None)], plot=False) == []
    assert not any("nothing to do" in str(w.message) for w in record)
