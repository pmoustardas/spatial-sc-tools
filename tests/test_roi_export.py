"""Polygons → ImageJ ROI zip (polygons_to_imagej_rois), and back with load_polys_from_roi."""

import json

import geopandas as gpd
import numpy as np
import pytest
import roifile
from shapely.geometry import MultiPolygon, Polygon, box

import spatial_sc_tools as sst


def _read_back(path):
    return dict(sst.load_polys_from_roi(path.name, subdir=path.parent))


def test_round_trip(tmp_path):
    polygons = [
        ("a", box(0, 0, 10, 10)),
        ("b", Polygon([(20, 0), (30, 5), (25, 15)])),
    ]
    path = sst.polygons_to_imagej_rois(polygons, tmp_path / "rois.zip")
    assert path == tmp_path / "rois.zip"

    rois = roifile.roiread(path)
    assert [r.name for r in rois] == ["a", "b"]
    assert all(r.roitype == roifile.ROI_TYPE.POLYGON for r in rois)
    assert len(rois[0].coordinates()) == 4  # closing vertex not repeated

    back = _read_back(path)
    assert set(back) == {"a", "b"}
    for name, poly in polygons:
        assert back[name].equals(poly)


def test_coordinates_rounded_to_whole_pixels(tmp_path):
    poly = Polygon([(0.4, 0.6), (10.2, 0.3), (5.6, 9.7)])
    path = sst.polygons_to_imagej_rois([("a", poly)], tmp_path / "r.zip")
    (roi,) = roifile.roiread(path)
    assert not roi.options & roifile.ROI_OPTIONS.SUB_PIXEL_RESOLUTION
    expected = Polygon([(0, 1), (10, 0), (6, 10)])
    np.testing.assert_array_equal(roi.coordinates(), list(expected.exterior.coords[:-1]))
    assert _read_back(path)["a"].equals(expected)  # read back exactly


def test_geodataframe_input_and_name_column(tmp_path):
    gdf = gpd.GeoDataFrame({"id": ["ID_1", "ID_2"], "label": ["x", "y"]},
                           geometry=[box(0, 0, 5, 5), box(10, 10, 15, 15)])  # fmt: skip
    path = sst.polygons_to_imagej_rois(gdf, tmp_path / "r.zip")
    assert set(_read_back(path)) == {"ID_1", "ID_2"}
    path = sst.polygons_to_imagej_rois(gdf, tmp_path / "r2.zip", name_column="label")
    assert set(_read_back(path)) == {"x", "y"}
    with pytest.raises(KeyError, match="name_column"):
        sst.polygons_to_imagej_rois(gdf, tmp_path / "r3.zip", name_column="nope")


def test_default_folder_and_zip_suffix(tmp_path):
    path = sst.polygons_to_imagej_rois([("a", box(0, 0, 5, 5))], "my rois")
    assert path == tmp_path / "ROIs" / "my rois.zip"  # tmp_path: the project directory
    assert path.is_file()
    # load_polys_from_roi looks in the same folder by default
    assert [n for n, _ in sst.load_polys_from_roi("my rois.zip")] == ["a"]
    path = sst.polygons_to_imagej_rois([("a", box(0, 0, 5, 5))], "r.zip", subdir="sub/dir")
    assert path == tmp_path / "sub/dir/r.zip" and path.is_file()


def test_crop_offset_subtracted(tmp_path):
    # The manifest value deliberately differs from the file name: the manifest is used,
    # exactly as in to_original_coordinates.
    crops = tmp_path / "my crops"
    crops.mkdir()
    image = "slide_cropped (1 x 2).tif"
    record = {"filename": image, "crop_x": 100, "crop_y": 200}
    (crops / "slide_crops_metadata.json").write_text(json.dumps([record]))

    full_image_polygons = [("a", box(110, 220, 120, 230))]
    path = sst.polygons_to_imagej_rois(
        full_image_polygons, "r.zip", offset_rois_to_crop=image, crops_subdir="my crops"
    )
    assert _read_back(path)["a"].equals(box(10, 20, 20, 30))

    # to_original_coordinates followed by export with the same image gives the drawn ROIs back.
    drawn = [("a", box(10, 20, 20, 30))]
    shifted, _, _ = sst.to_original_coordinates(drawn, image, crops_subdir="my crops")
    path = sst.polygons_to_imagej_rois(
        shifted,
        "r2.zip",
        offset_rois_to_crop=image,
        crops_subdir=crops,  # absolute path works too
    )
    assert _read_back(path)["a"].equals(drawn[0][1])


def test_edge_cases_warn(tmp_path):
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])  # self-intersecting
    holed = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)], [[(5, 5), (10, 5), (10, 10)]])
    two_parts = MultiPolygon([box(0, 0, 5, 5), box(10, 10, 15, 15)])
    polygons = [
        ("bow/tie", bowtie),
        ("holed", holed),
        ("multi", two_parts),
        ("gone", None),
        ("empty", Polygon()),
        ("dup", box(0, 0, 3, 3)),
        ("dup", box(5, 5, 8, 8)),
    ]
    with pytest.warns(UserWarning) as record:
        path = sst.polygons_to_imagej_rois(polygons, tmp_path / "r.zip")
    messages = " | ".join(str(w.message) for w in record)
    assert "2 polygon(s) were missing or empty" in messages
    # invalid polygons are repaired before writing, without a warning
    assert "invalid" not in messages and "bow_tie" not in messages
    assert "holed" not in messages  # holes are written (as a composite ROI), no warning
    assert "repeated" in messages

    rois = roifile.roiread(path)
    assert [r.name for r in rois] == [
        "bow_tie",
        "holed",
        "multi_part1",
        "multi_part2",
        "dup",
        "dup-2",
    ]
    assert [r.composite for r in rois] == [False, True, False, False, False, False]
    assert _read_back(path)["bow_tie"].is_valid


# Rounding to whole pixels: polygons whose rounded outline is invalid are repaired
# before writing; every export says that coordinates are rounded.

# A cell outline traced along pixel edges (as CosMx cells are): valid, its vertices on half
# pixels; rounded to whole pixels, its outline touches itself at (3, 2).
TRACED = Polygon([
    (1, 1.5), (1.5, 1), (2.5, 1), (3, 1.5), (2.5, 2), (2, 2.5), (2.5, 3), (3, 2.5), (3.5, 2),
    (4, 2.5), (4, 3.5), (3.5, 4), (2.5, 4), (1.5, 4), (1, 3.5), (1, 2.5),
])  # fmt: skip


def test_rounding_that_makes_a_polygon_invalid_is_repaired(tmp_path, caplog):
    from shapely.validation import explain_validity

    rounded = Polygon([(round(x), round(y)) for x, y in TRACED.exterior.coords])
    assert TRACED.is_valid and not rounded.is_valid  # the problem: rounding alone
    assert "Self-intersection" in explain_validity(rounded)
    with caplog.at_level("INFO", logger="spatial_sc_tools"):
        path = sst.polygons_to_imagej_rois(
            [("cell", TRACED), ("square", box(10, 10, 20, 20))], tmp_path / "r.zip"
        )
    assert "coordinates rounded to whole (integer) pixel values" in caplog.text
    assert "1 polygon(s) snapped to the pixel grid so that they stay valid (cell)" in caplog.text
    back = sst.load_polys_from_roi(path.name, subdir=path.parent, keep_holes=True)
    cell = dict(back)["cell"]
    assert cell.is_valid and abs(cell.area - TRACED.area) <= 1
    assert all(float(v).is_integer() for v in np.ravel(cell.exterior.coords))


def test_rounding_note_given_on_every_export(tmp_path, caplog):
    with caplog.at_level("INFO", logger="spatial_sc_tools"):
        sst.polygons_to_imagej_rois([("a", box(0, 0, 10, 10))], tmp_path / "r.zip")
    notes = [r for r in caplog.records if "rounded to whole" in r.getMessage()]
    assert len(notes) == 1 and notes[0].levelname == "INFO"
    assert "snapped" not in notes[0].getMessage()


def test_polygons_that_round_validly_are_written_as_before(tmp_path):
    from spatial_sc_tools.geometries import _whole_pixel_polygon

    poly = Polygon([(0.4, 0.2), (10.6, 0.1), (10.2, 9.7), (0.3, 10.4)])
    fixed, adjusted = _whole_pixel_polygon(poly)
    assert not adjusted
    assert list(fixed.exterior.coords) == [(0, 0), (11, 0), (10, 10), (0, 10), (0, 0)]


def test_polygon_smaller_than_a_pixel_left_out_with_a_note(tmp_path, caplog):
    speck = Polygon([(10.1, 10.1), (10.4, 10.1), (10.4, 10.4)])  # all vertices round to (10, 10)
    with caplog.at_level("INFO", logger="spatial_sc_tools"):
        path = sst.polygons_to_imagej_rois(
            [("speck", speck), ("square", box(0, 0, 5, 5))], tmp_path / "r.zip"
        )
    assert "1 polygon(s) smaller than a pixel left out (speck)" in caplog.text
    assert [name for name, _ in sst.load_polys_from_roi(path.name, subdir=path.parent)] == [
        "square"
    ]
