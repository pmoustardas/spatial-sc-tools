"""save_polys_to_geojson / load_polys_from_geojson: GeoJSON round trip."""

import json

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

import spatial_sc_tools as sst


def test_exact_round_trip(tmp_path):
    polygons = [
        ("a", Polygon([(0.123456789, 0.5), (10.987654321, 0.25), (5.5, 9.0000001)])),
        ("b", box(20, 20, 30, 30)),
        ("holed", Polygon(box(0, 0, 20, 20).exterior.coords, [box(5, 5, 10, 10).exterior.coords])),
        ("multi", MultiPolygon([box(50, 50, 55, 55), box(60, 60, 65, 65)])),
    ]
    path = sst.save_polys_to_geojson(polygons, tmp_path / "p.geojson")
    back = sst.load_polys_from_geojson(path)
    assert [n for n, _ in back] == ["a", "b", "holed", "multi"]
    for (_, original), (_, loaded) in zip(polygons, back, strict=True):
        assert loaded.equals_exact(original, tolerance=0)

    data = json.loads(path.read_text())
    assert data["type"] == "FeatureCollection"
    assert data["features"][0]["properties"] == {"name": "a"}


def test_extra_fields(tmp_path):
    polygons = [
        ("a", box(0, 0, 1, 1), "region_A", "basal"),
        ("b", box(2, 2, 3, 3), "region_A", np.str_("suprabasal")),
    ]
    path = sst.save_polys_to_geojson(polygons, tmp_path / "p", field_names=["region", "cell_type"])
    assert path.suffix == ".geojson"
    props = json.loads(path.read_text())["features"][1]["properties"]
    assert props == {"name": "b", "region": "region_A", "cell_type": "suprabasal"}
    back = sst.load_polys_from_geojson(path)
    assert [(n, e, c) for n, _, e, c in back] == [
        ("a", "region_A", "basal"),
        ("b", "region_A", "suprabasal"),
    ]

    default = sst.load_polys_from_geojson(sst.save_polys_to_geojson(polygons, tmp_path / "q.json"))
    assert len(default[0]) == 4
    with pytest.raises(ValueError, match="field_names"):
        sst.save_polys_to_geojson(polygons, tmp_path / "r", field_names=["region"])


def test_geodataframe_input(tmp_path, polygons_gdf):
    gdf = polygons_gdf.copy()
    gdf["cluster"] = ["0", "1", "0"]
    gdf["area"] = gdf.area
    back = sst.load_polys_from_geojson(sst.save_polys_to_geojson(gdf, tmp_path / "g"))
    assert [(n, c, a) for n, _, c, a in back] == [
        ("ID_1", "0", 3600.0), ("ID_2", "1", 3600.0), ("ID_3", "0", 1600.0)
    ]  # fmt: skip
    assert back[0][1].equals(gdf.geometry.iloc[0])
    assert isinstance(gpd.read_file(tmp_path / "g.geojson"), gpd.GeoDataFrame)  # standard file


def test_default_folder(tmp_path):
    path = sst.save_polys_to_geojson([("a", box(0, 0, 1, 1))], "rois.geojson")
    assert path == tmp_path / "Polygon files" / "rois.geojson"  # tmp_path: the project dir
    assert sst.load_polys_from_geojson("rois.geojson")[0][0] == "a"  # found in the default folder
    path = sst.save_polys_to_geojson([("b", box(0, 0, 1, 1))], "other", subdir="kept")
    assert path == tmp_path / "kept" / "other.geojson"
    assert sst.load_polys_from_geojson("other.geojson", subdir="kept")[0][0] == "b"
    with pytest.raises(FileNotFoundError, match="nope.geojson"):
        sst.load_polys_from_geojson("nope.geojson")


def test_polygons_with_extra_fields_work_in_the_pipeline(tmp_path):
    # Read back from GeoJSON with extra fields: (name, Polygon, region, cell_type) tuples.
    # Every function taking a polygon list accepts them, and keeps the fields with their
    # polygon where the output has one entry per polygon.
    polygons = [
        ("a", box(0, 0, 10, 10), "region_A", "basal"),
        ("b", box(8, 0, 20, 10), "region_A", "suprabasal"),  # overlaps a
        ("c", box(30, 30, 40, 40), "region_B", "basal"),
        ("d", box(30.5, 30.5, 39.5, 39.5), "region_B", "other"),  # near-duplicate of c
    ]
    back = sst.load_polys_from_geojson(
        sst.save_polys_to_geojson(polygons, "p", field_names=["region", "cell"])
    )
    fields = {name: tuple(rest) for name, _, *rest in back}

    for result in (
        sst.correct_polygons(back),
        sst.subdivide_overlaps(back, plot=False),
        sst.subdivide_overlaps(back, plot=False, snap_tolerance=0.1),
        sst.shift_polygons(back, 5, 5),
    ):
        assert all(tuple(rest) == fields[name] for name, _, *rest in result)
    assert [n for n, *_ in sst.correct_polygons(back)] == ["a", "b", "c"]  # d: duplicate
    cut = sst.subdivide_overlaps(back, plot=False)
    assert sst.check_polygons(cut).empty

    gdf = sst.polygons_to_geodataframe(back, field_names=["region", "cell"])
    assert list(gdf.columns) == ["geometry", "id", "name", "region", "cell"]
    assert gdf["name"].tolist() == ["a", "b", "c", "d"]
    assert gdf["cell"].tolist() == ["basal", "suprabasal", "basal", "other"]
    assert "field_1" in sst.polygons_to_geodataframe(back).columns
    with pytest.raises(ValueError, match="field_names"):
        sst.polygons_to_geodataframe(back, field_names=["region"])

    path = sst.polygons_to_imagej_rois(back, "r.zip")  # fields are not stored in ROIs
    assert [n for n, _ in sst.load_polys_from_roi(path.name)] == ["a", "b", "c", "d"]


def test_reads_a_plain_record_list_and_keeps_field_names(tmp_path):
    # A plain JSON list of {"name", "geometry", ...} records.
    from shapely.geometry import mapping

    records = [
        {"name": n, "geometry": mapping(g), "group": e, "region": c}
        for n, g, e, c in [
            ("a", box(0, 0, 1, 1), "A", "inner"),
            ("b", box(2, 2, 3, 3), "B", "outer"),
        ]
    ]
    (tmp_path / "old.json").write_text(json.dumps(records))
    polygons, names = sst.load_polys_from_geojson("old.json", subdir="", return_field_names=True)
    assert names == ["group", "region"]
    assert [(n, *rest) for n, _, *rest in polygons] == [("a", "A", "inner"), ("b", "B", "outer")]
    assert polygons[0][1].equals(box(0, 0, 1, 1))

    # Saved again under the same names, read back identically
    path = sst.save_polys_to_geojson(polygons, "new", field_names=names)
    props = json.loads(path.read_text())["features"][0]["properties"]
    assert props == {"name": "a", "group": "A", "region": "inner"}
    assert sst.load_polys_from_geojson(path, return_field_names=True) == (polygons, names)


def test_load_geojson_refuses_other_json(tmp_path):
    (tmp_path / "x.json").write_text(json.dumps({"a": 1}))
    with pytest.raises(ValueError, match="not a GeoJSON"):
        sst.load_polys_from_geojson("x.json", subdir="")
