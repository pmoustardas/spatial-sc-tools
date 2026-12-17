"""Checks that an image is the one its crop manifest record describes (size, pixel sample),
and that ROIs fit the crop they were drawn on."""

import json
import warnings

import numpy as np
import pytest
import tifffile
from PIL import Image
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.crops import _save_crops

CROPS = sst.CROPS_SUBDIR
ALTERED = "seems the image .* has been altered since it was created"


@pytest.fixture
def slide(tmp_path):
    """A 400 x 600 RGB slide with structure (different everywhere)."""
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (400, 600, 3), dtype=np.uint8)
    tifffile.imwrite(tmp_path / "slide.tif", img, photometric="rgb")
    return img


@pytest.fixture
def crop(slide):
    """A crop of the slide at (200, 100), 300 x 200 px, saved as the slicer does."""
    (path,), _ = _save_crops(
        sst.open_image("slide.tif"), [(100, 300, 200, 500)], CROPS, "slide.tif", "manual_box"
    )
    return path


def _no_warning(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return func(*args, **kwargs)


def _record(name):
    manifest = sst.project_path(CROPS, "slide_crops_metadata.json")
    return next(r for r in json.loads(manifest.read_text()) if r["filename"] == name)


def test_pixel_sample_recorded(crop, slide):
    sample = _record(crop.name)["pixel_sample"]
    assert sample["rows"] == [0, 100, 199]
    assert len(sample["columns"]) == 15 and sample["columns"][0] == 0
    assert sample["columns"][-1] == 299
    expected = slide[100:300, 200:500][np.ix_(sample["rows"], sample["columns"])]
    np.testing.assert_array_equal(np.asarray(sample["values"]), expected)


def test_unchanged_crop_no_warning(crop):
    assert _no_warning(sst.find_crop_offset, crop.name) == ((200, 100), "manifest")


def test_same_pixels_saved_again_no_warning(crop):
    """Saved again with other compression and metadata (eg ImageJ "Save"): same pixels."""
    pixels = tifffile.imread(crop)
    tifffile.imwrite(crop, pixels, photometric="rgb", compression="zlib", description="ImageJ")
    assert _no_warning(sst.find_crop_offset, crop.name)[1] == "manifest"


def test_other_size_warns(crop):
    tifffile.imwrite(crop, np.zeros((150, 300, 3), np.uint8), photometric="rgb")
    with pytest.warns(UserWarning, match=ALTERED + r".*300 x 200 px recorded, 300 x 150"):
        offset, _ = sst.find_crop_offset(crop.name)
    assert offset == (200, 100)  # still given: a warning only


def test_other_image_of_the_same_size_warns(crop, slide):
    other = slide[0:200, 0:300]  # another region of the slide, same size
    tifffile.imwrite(crop, other, photometric="rgb")
    with pytest.warns(UserWarning, match=ALTERED + r".*pixels differ .* grey levels"):
        sst.find_crop_offset(crop.name)


def test_jpeg_crop_saved_again_no_warning():
    """JPEG crops: the sample is taken from the file as saved; saving it again (lossy, a few
    grey levels on tissue-like images) is no reason to warn."""
    y, x = np.mgrid[0:400, 0:600]
    smooth = np.stack(
        [128 + 60 * np.sin(x / 40), 128 + 60 * np.cos(y / 30), (x + y) % 200], axis=-1
    ).astype(np.uint8)
    tifffile.imwrite(sst.project_path("smooth.tif"), smooth, photometric="rgb")
    (path,), _ = _save_crops(
        sst.open_image("smooth.tif"), [(100, 300, 200, 500)], CROPS, "smooth.tif", "manual_box",
        file_format="jpeg",
    )  # fmt: skip
    _no_warning(sst.find_crop_offset, path.name)
    with Image.open(path) as im:
        im.load()
        im.save(path, quality=80)  # lossy again: pixels change slightly
    _no_warning(sst.find_crop_offset, path.name)


def test_record_without_sample_checks_size_only(crop, slide):
    """Records without a pixel sample (older manifests): only the size is compared."""
    manifest = sst.project_path(CROPS, "slide_crops_metadata.json")
    records = json.loads(manifest.read_text())
    for r in records:
        r.pop("pixel_sample", None)
    manifest.write_text(json.dumps(records))
    tifffile.imwrite(crop, slide[0:200, 0:300], photometric="rgb")
    _no_warning(sst.find_crop_offset, crop.name)


def test_missing_file_not_checked(crop):
    crop.unlink()
    assert _no_warning(sst.find_crop_offset, crop.name) == ((200, 100), "manifest")


def test_original_size_checked(crop, tmp_path):
    tifffile.imwrite(tmp_path / "slide.tif", np.zeros((10, 10, 3), np.uint8), photometric="rgb")
    with pytest.warns(UserWarning, match=ALTERED + r".*600 x 400 px recorded, 10 x 10"):
        sst.find_crop_offset("slide.tif")


def test_to_original_coordinates_checks_the_rois_fit(crop):
    inside = [("a", box(0, 0, 300, 200)), ("b", box(10, 10, 20, 20))]
    moved, x, y = _no_warning(sst.to_original_coordinates, inside, crop.name)
    assert (x, y) == (200, 100)
    # drawn on a larger image (eg another crop's name given): outside this crop's 300 x 200
    outside = inside + [("c", box(250, 150, 450, 260))]
    with pytest.warns(UserWarning, match=r"1 of 3 polygon\(s\) lie outside .*300 x 200 px"):
        sst.to_original_coordinates(outside, crop.name)
    gdf = sst.polygons_to_geodataframe(outside)
    with pytest.warns(UserWarning, match="lie outside"):
        sst.to_original_coordinates(gdf, crop.name)


def test_to_original_coordinates_warns_if_the_crop_file_changed(crop):
    tifffile.imwrite(crop, np.zeros((150, 300, 3), np.uint8), photometric="rgb")
    with pytest.warns(UserWarning, match=ALTERED):
        sst.to_original_coordinates([("a", box(0, 0, 10, 10))], crop.name)


def test_composite_records_a_sample(crop):
    path = sst.make_composite_image(
        sst.project_path(CROPS, crop.name), channels=[0], output_name="composite.tif"
    )
    manifest = sst.project_path(CROPS, f"{crop.stem}_crops_metadata.json")
    (record,) = [r for r in json.loads(manifest.read_text()) if r["filename"] == path.name]
    assert len(record["pixel_sample"]["values"]) == 3
    _no_warning(sst.find_crop_offset, path.name)


def test_draw_bboxes_shows_the_warning(crop):
    import ipywidgets as widgets

    from spatial_sc_tools.widgets import _bbox_widget

    tifffile.imwrite(crop, np.zeros((150, 300, 3), np.uint8), photometric="rgb")
    result = _bbox_widget(crop.parent, crop.name, "single", 500, (4, 4))
    found, stack = [], [result.widget]
    while stack:
        w = stack.pop()
        found.append(w)
        stack.extend(getattr(w, "children", ()))
    texts = [w.value for w in found if isinstance(w, widgets.HTML)]
    assert any("has been altered since it was created" in t for t in texts)


def test_large_jpeg_crops_no_pillow_size_warning(monkeypatch):
    """JPEG crops can exceed Pillow's "decompression bomb" limit (large slide crops: over
    100 million pixels): reading their size and sample must not warn (limit lowered here to
    test)."""
    from PIL import Image

    tifffile.imwrite(sst.project_path("plain.tif"), np.full((60, 80, 3), 90, np.uint8))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)  # warns above 100, fails above 200
    (path,), _ = _no_warning(
        _save_crops, sst.open_image("plain.tif"), [(0, 60, 0, 80)], CROPS, "plain.tif",
        "manual_box", file_format="jpeg",
    )  # fmt: skip
    _no_warning(sst.find_crop_offset, path.name)
