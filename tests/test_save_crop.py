"""save_crop: one crop by its box, written and recorded as the slicer does."""

import json

import numpy as np
import pytest
import tifffile
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.crops import _save_crops

CROPS = sst.CROPS_SUBDIR


@pytest.fixture
def slide(tmp_path):
    """A 400 x 600 RGB slide with a distinct value at every pixel position."""
    y, x = np.mgrid[0:400, 0:600]
    img = np.stack([x % 256, y % 256, (x // 256) * 16 + y // 256], axis=-1).astype(np.uint8)
    tifffile.imwrite(tmp_path / "slide.tif", img, photometric="rgb")
    return img


def _manifest(name="slide"):
    return json.loads(sst.project_path(CROPS, f"{name}_crops_metadata.json").read_text())


def test_crop_pixels_name_and_record(slide):
    path = sst.save_crop("slide.tif", (100, 50, 350, 300))
    assert path.name == "slide_cropped (100 x 50).tif"
    assert path.parent == sst.project_path(CROPS)
    np.testing.assert_array_equal(tifffile.imread(path), slide[50:300, 100:350])
    original, record = _manifest()
    assert original["crop_mode"] == "original" and original["filename"] == "slide.tif"
    assert (original["crop_width"], original["crop_height"]) == (600, 400)
    assert record["filename"] == path.name and record["file_origin"] == "slide.tif"
    assert (record["crop_x"], record["crop_y"]) == (100, 50)
    assert (record["crop_width"], record["crop_height"]) == (250, 250)
    assert record["crop_mode"] == "bbox"


def test_offsets_found_and_polygons_moved(slide):
    path = sst.save_crop("slide.tif", (100, 50, 350, 300))
    assert sst.find_crop_offset(path.name) == ((100, 50), "manifest")
    assert sst.find_crop_offset("slide.tif") == ((0, 0), "original")
    moved, dx, dy = sst.to_original_coordinates([("a", box(0, 0, 10, 10))], path.name)
    assert (dx, dy) == (100, 50)
    assert moved[0][1].equals(box(100, 50, 110, 60))


def test_same_file_and_record_as_the_slicer(slide, tmp_path):
    """The crop file is identical, and the record differs only in crop_mode and date."""
    ours = sst.save_crop("slide.tif", (10, 20, 210, 220))
    ours_bytes = ours.read_bytes()
    ours_record = _manifest()[-1]
    ours.unlink()
    sst.project_path(CROPS, "slide_crops_metadata.json").unlink()
    saved, _ = _save_crops(
        sst.open_image(tmp_path / "slide.tif"), [(20, 220, 10, 210)], CROPS, "slide.tif",
        "manual_box", image_folder=tmp_path,
    )  # fmt: skip
    assert saved[0].name == ours.name
    assert saved[0].read_bytes() == ours_bytes
    slicer_record = _manifest()[-1]
    for key in ("date", "crop_mode"):
        ours_record.pop(key), slicer_record.pop(key)
    assert ours_record == slicer_record


def test_crop_of_a_crop_in_original_pixels(slide):
    first = sst.save_crop("slide.tif", (100, 50, 400, 350))
    second = sst.save_crop(first, (20, 30, 120, 130))  # in the first crop's pixels
    assert second.name == "slide_cropped (120 x 80).tif"
    np.testing.assert_array_equal(tifffile.imread(second), slide[80:180, 120:220])
    assert sst.find_crop_offset(second.name) == ((120, 80), "manifest")
    record = _manifest()[-1]
    assert record["file_origin"] == "slide.tif" and record["parent"] == first.name
    assert (record["parent_x"], record["parent_y"]) == (20, 30)


def test_jpeg(slide):
    path = sst.save_crop("slide.tif", (0, 0, 200, 100), crop_format="jpeg")
    assert path.name == "slide_cropped (0 x 0).jpg"
    assert sst.open_image(path).shape == (100, 200, 3)
    assert sst.find_crop_offset(path.name) == ((0, 0), "manifest")


def test_whole_image_and_numpy_numbers(slide):
    path = sst.save_crop("slide.tif", np.array([0, 0, 600, 400]))
    np.testing.assert_array_equal(tifffile.imread(path), slide)


def test_16bit_scaled_like_the_slicer(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(1000, 3000, (200, 300), dtype=np.uint16)
    tifffile.imwrite(tmp_path / "fluo.tif", img)
    path = sst.save_crop("fluo.tif", (0, 0, 100, 100))
    record = _manifest("fluo")[-1]
    assert record["intensity_scaling"] == "global"
    assert tifffile.imread(path).dtype == np.uint8


@pytest.mark.parametrize(
    "bbox, match",
    [
        ((-1, 0, 100, 100), "inside the image"),
        ((0, 0, 601, 100), "inside the image"),
        ((0, 0, 100, 401), "inside the image"),
        ((100, 0, 100, 100), "inside the image"),  # empty
        ((200, 0, 100, 100), "inside the image"),  # reversed
        ((0, 0, 100.5, 100), "whole numbers"),
        ((0, 0, 100), "whole numbers"),
        ((0, 0, float("nan"), 100), "whole numbers"),
        (None, "xmin, ymin, xmax, ymax"),
    ],
)
def test_bad_boxes(slide, bbox, match):
    with pytest.raises(ValueError, match=match):
        sst.save_crop("slide.tif", bbox)
    assert not sst.project_path(CROPS).exists()  # nothing written


def test_other_errors(slide, tmp_path):
    with pytest.raises(FileNotFoundError):
        sst.save_crop("missing.tif", (0, 0, 10, 10))
    with pytest.raises(ValueError, match="crop_format"):
        sst.save_crop("slide.tif", (0, 0, 10, 10), crop_format="png")
    tifffile.imwrite(
        tmp_path / "cfirst.tif",
        np.zeros((3, 200, 300), np.uint8),
        photometric="rgb",
        planarconfig="separate",
    )
    with pytest.raises(NotImplementedError, match="channels first"):
        sst.save_crop("cfirst.tif", (0, 0, 10, 10))
