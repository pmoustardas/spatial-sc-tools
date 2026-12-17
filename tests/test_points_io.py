"""Points in and out: GeoJSON, ImageJ point ROIs, tables, polygons."""

import json

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import MultiPoint, Point, Polygon, box

import spatial_sc_tools as sst
from spatial_sc_tools.widgets import PolygonEditor

AREAS = [("left", box(0, 0, 100, 100)), ("right", box(100, 0, 200, 100))]
POINTS = [("n1", Point(20.4, 50.6)), ("n2", Point(70, 50)), ("n3", Point(150, 50))]


def test_points_to_imagej_rois_round_trip():
    path = sst.points_to_imagej_rois(POINTS, "nuclei")
    assert path.name == "nuclei.zip"
    back = sst.load_points_from_roi("nuclei.zip")
    assert [(n, p.x, p.y) for n, p in back] == [("n1", 20, 51), ("n2", 70, 50), ("n3", 150, 50)]


def test_areas_and_points_in_one_imagej_file():
    sst.polygons_to_imagej_rois(AREAS, "both.zip", points=POINTS)
    assert [n for n, _ in sst.load_polys_from_roi("both.zip")] == ["left", "right"]
    assert [n for n, _ in sst.load_points_from_roi("both.zip")] == ["n1", "n2", "n3"]


def test_geojson_with_areas_and_points():
    extra = [("m", MultiPoint([(1, 2), (3, 4)]))]
    sst.save_polys_to_geojson(AREAS + POINTS + extra, "both.geojson")
    assert [n for n, _ in sst.load_polys_from_geojson("both.geojson")] == ["left", "right"]
    points = sst.load_points_from_geojson("both.geojson")
    assert [(n, p.x, p.y) for n, p in points] == [
        ("n1", 20.4, 50.6),
        ("n2", 70, 50),
        ("n3", 150, 50),
        ("m_1", 1, 2),
        ("m_2", 3, 4),
    ]  # fmt: skip  (exact positions, unlike ImageJ ROIs)


def test_points_from_geojson_keep_their_fields(tmp_path):
    data = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "a", "kind": "nucleus"},
         "geometry": {"type": "Point", "coordinates": [5, 6]}},
    ]}  # fmt: skip
    (tmp_path / "Polygon files").mkdir()
    (tmp_path / "Polygon files" / "p.geojson").write_text(json.dumps(data))
    points, fields = sst.load_points_from_geojson("p.geojson", return_field_names=True)
    assert fields == ["kind"] and points[0][0] == "a" and points[0][2] == "nucleus"


def test_points_from_table():
    df = pd.DataFrame({"x": [1.5, 2, None], "y": [3, 4, 5], "label": ["a", "b", "c"]})
    with pytest.warns(UserWarning, match="1 row"):
        points = sst.points_from_table(df)
    assert [(n, p.x, p.y) for n, p in points] == [("point_001", 1.5, 3), ("point_002", 2, 4)]
    named = sst.points_from_table({"cx": [1], "cy": [2], "id": ["n7"]}, x="cx", y="cy", name="id")
    assert named[0][0] == "n7"
    with pytest.raises(KeyError, match="not found"):
        sst.points_from_table(df, x="X")


def test_points_from_polygons():
    crescent = Polygon(
        [(0, 0), (100, 0), (100, 100), (0, 100), (0, 90), (90, 90), (90, 10), (0, 10)]
    )
    points = dict(sst.points_from_polygons([("sq", box(0, 0, 10, 10)), ("c", crescent),
                                            ("none", None)]))  # fmt: skip
    assert (points["sq"].x, points["sq"].y) == (5, 5)  # the centroid
    assert crescent.covers(points["c"])  # centroid outside: a point inside instead
    assert "none" not in points
    inside = dict(sst.points_from_polygons([("c", crescent)], method="inside"))
    assert crescent.covers(inside["c"])
    with pytest.raises(ValueError, match="method"):
        sst.points_from_polygons([("c", crescent)], method="middle")


def test_points_shift_like_polygons():
    (name, moved), *_ = sst.shift_polygons(POINTS, 10, -5)
    assert (name, moved.x, moved.y) == ("n1", 30.4, 45.6)


def test_editor_exports_areas_and_points():
    ed = PolygonEditor(polygons=AREAS, points=POINTS, export_name="v")
    ed._export("geojson")
    ed._export("imagej")
    assert "and 3 point(s)" in ed._help.value
    assert len(sst.load_points_from_geojson("v.geojson")) == 3
    assert len(sst.load_points_from_roi("v.zip")) == 3
    assert np.allclose([p.x for _, p in sst.load_points_from_geojson("v.geojson")], [20.4, 70, 150])


def test_points_to_original_and_crop_coordinates():
    crop = "slide_cropped (100 x 200).tif"  # in no manifest: the offset from the name
    with pytest.warns(UserWarning):
        moved, x0, y0 = sst.to_original_coordinates(POINTS, crop)
    assert (x0, y0) == (100, 200) and (moved[1][1].x, moved[1][1].y) == (170, 250)
    with pytest.warns(UserWarning):
        back, _, _ = sst.to_crop_coordinates(moved, crop)
    assert (back[1][1].x, back[1][1].y) == (70, 50)
