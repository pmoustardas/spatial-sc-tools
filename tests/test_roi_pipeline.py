"""ROI zip → polygons → overlaps removed → original-image coordinates."""

import json

import numpy as np
import pytest
from conftest import status_text
from synthetic import square, write_roi_zip

import spatial_sc_tools as sst
from spatial_sc_tools.config import CROPS_SUBDIR
from spatial_sc_tools.crops import _get_crop_offset, _save_crops


@pytest.fixture
def roi_zip(tmp_path):
    return write_roi_zip(
        tmp_path / "RoiSet.zip",
        {
            "a": square(0, 0, 10),
            "b": square(7, 2, 10),  # overlaps "a"
            "c": square(30, 30, 8, clockwise=True),
            "d": square(50, 50, 4),
        },
    )


def test_missing_roi_file_lists_zips(roi_zip):
    with pytest.raises(FileNotFoundError, match="RoiSet.zip"):
        sst.load_polys_from_roi("Wrong.zip", subdir=roi_zip.parent)


def test_pipeline_removes_all_overlap(roi_zip):
    polygons = sst.load_polys_from_roi(roi_zip.name, subdir=roi_zip.parent)
    assert [name for name, _ in polygons] == ["a", "b", "c", "d"]

    corrected = sst.correct_polygons(polygons)
    assert all(p.exterior.is_ccw and p.is_valid for _, p in corrected)

    result = sst.subdivide_overlaps(list(corrected), plot=False)
    overlap = sum(
        a.intersection(b).area for i, (_, a) in enumerate(result) for _, b in result[i + 1 :]
    )
    assert overlap == pytest.approx(0, abs=1e-9)
    assert len(result) == 4


def test_correct_polygons_threshold(roi_zip):
    polygons = sst.load_polys_from_roi(roi_zip.name, subdir=roi_zip.parent)
    # "a" and "b" overlap by 24 % of the smaller one: kept at 0.6, merged at 0.2.
    assert len(sst.correct_polygons(polygons)) == 4
    assert len(sst.correct_polygons(polygons, overlap_threshold=0.2)) == 3


def test_crops_manifest_round_trip(tmp_path, rgb_image):
    boxes = [(0, 100, 0, 100), (100, 200, 50, 150)]  # (top, bottom, left, right)
    saved, manifest = _save_crops(rgb_image, boxes, CROPS_SUBDIR, "slide.tif", "test")
    assert [p.name for p in saved] == [
        "slide_cropped (0 x 0).tif",
        "slide_cropped (50 x 100).tif",
    ]
    records = json.loads(manifest.read_text())
    assert [r["filename"] for r in records] == ["slide.tif", *[p.name for p in saved]]
    assert records[0]["crop_mode"] == "original" and records[0]["crop_x"] == 0
    assert _get_crop_offset(saved[1].name, manifest.parent) == (50, 100)

    # Saving the same crop again replaces its record (the file is overwritten too)...
    _save_crops(rgb_image, boxes[:1], CROPS_SUBDIR, "slide.tif", "test")
    names = [r["filename"] for r in json.loads(manifest.read_text())]
    assert sorted(names) == sorted(["slide.tif", *[p.name for p in saved]])
    # ...while a new crop is added.
    _save_crops(rgb_image, [(150, 200, 150, 200)], CROPS_SUBDIR, "slide.tif", "test")
    assert len(json.loads(manifest.read_text())) == 4


def test_to_original_coordinates_uses_manifest(tmp_path, rgb_image, roi_zip):
    saved, manifest = _save_crops(rgb_image, [(100, 200, 50, 150)], CROPS_SUBDIR, "slide.tif", "t")
    polygons = sst.load_polys_from_roi(roi_zip.name, subdir=roi_zip.parent)
    moved, dx, dy = sst.to_original_coordinates(polygons, saved[0].name)  # default crops_subdir
    assert (dx, dy) == (50, 100)
    np.testing.assert_allclose(
        np.array(moved[0][1].bounds), np.array(polygons[0][1].bounds) + [50, 100, 50, 100]
    )


@pytest.mark.parametrize(
    "kwargs, expected",
    [({}, {"small", "detailed"}), ({"max_vertices": 40}, {"small"}),  # default 1000
     ({"max_vertices": 60}, {"small", "detailed"}),
     ({"max_vertices": None}, {"small", "detailed"}), ({"max_vertices": 3}, set())],
)  # fmt: skip
def test_vertex_limit(tmp_path, kwargs, expected):
    angles = np.linspace(0, 2 * np.pi, 45, endpoint=False)
    circle = np.c_[50 + 20 * np.cos(angles), 50 + 20 * np.sin(angles)].round()
    path = write_roi_zip(tmp_path / "r.zip", {"small": square(0, 0, 10), "detailed": circle})
    polygons = sst.load_polys_from_roi(path.name, subdir=path.parent, **kwargs)
    assert {name for name, _ in polygons} == expected


def test_crops_open_directly_in_imagej(tmp_path, rgb_image):
    # The structure ImageJ's own TIFF reader opens without Bio-Formats: one page, 8-bit RGB
    # with samples stored together, LZW (lossless), no tiles, no JPEG/YCbCr.
    import tifffile

    (path,), _ = _save_crops(rgb_image, [(10, 110, 20, 150)], CROPS_SUBDIR, "slide.tif", "test")
    with tifffile.TiffFile(path) as tif:
        assert len(tif.pages) == 1
        page = tif.pages[0]
        assert page.photometric == tifffile.PHOTOMETRIC.RGB
        assert page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        assert page.compression == tifffile.COMPRESSION.LZW
        assert not page.is_tiled and not tif.is_bigtiff
        assert page.dtype == np.uint8 and page.shape == (100, 130, 3)
        np.testing.assert_array_equal(page.asarray(), rgb_image[10:110, 20:150])  # lossless


def test_jpeg_crops(tmp_path, rgb_image):
    from PIL import Image

    from spatial_sc_tools.images import open_image, read_thumbnail

    (path,), manifest = _save_crops(
        rgb_image, [(10, 110, 20, 150)], CROPS_SUBDIR, "slide.tif", "test", file_format="jpeg"
    )
    assert path.name == "slide_cropped (20 x 10).jpg"
    with Image.open(path) as im:  # a plain JPEG file, as ImageJ opens directly
        assert im.format == "JPEG" and im.mode == "RGB" and im.size == (130, 100)
    assert json.loads(manifest.read_text())[-1]["filename"] == path.name

    # Read back like any crop: whole, by region, as a thumbnail; JPEG is lossy but close.
    crop = open_image(path)
    assert crop.shape == (100, 130, 3)
    assert np.abs(crop.astype(int) - rgb_image[10:110, 20:150]).mean() < 3
    thumb, h, w = read_thumbnail(path, max_px=50)
    assert (h, w) == (100, 130) and max(thumb.shape[:2]) <= 50

    # The offset is found from the manifest, with or without the extension.
    folder = path.parent
    assert _get_crop_offset(path.name, folder) == (20, 10)
    assert _get_crop_offset("slide_cropped (20 x 10)", folder) == (20, 10)


def test_crop_format_errors(tmp_path, rgb_image):
    with pytest.raises(ValueError, match="file_format"):
        _save_crops(
            rgb_image, [(0, 10, 0, 10)], CROPS_SUBDIR, "slide.tif", "test", file_format="png"
        )


def test_slicer_format_toggle(tmp_path, tiff_files):
    from spatial_sc_tools.widgets import _ImageSlicer

    slicer = _ImageSlicer(tiff_files["plain"], crop_format="jpeg")
    slicer.mode.value = "Slice"  # crops from the grid (replaced below)
    assert [v for _, v in slicer.format.options] == ["tiff", "jpeg"]
    assert slicer.format.value == "jpeg"
    slicer._grid_boxes = lambda: [(0, 50, 0, 50)]
    slicer._on_save_clicked(None)
    crops = (
        tmp_path / "processed microscopy images"
    )  # in the project directory (tmp_path in the tests)
    assert (crops / "plain_cropped (0 x 0).jpg").is_file()
    slicer.format.value = "tiff"
    slicer._on_save_clicked(None)
    assert (crops / "plain_cropped (0 x 0).tif").is_file()


def test_find_crop_offset_sources(tmp_path, rgb_image):
    from spatial_sc_tools.crops import find_crop_offset

    (crop,), manifest = _save_crops(
        rgb_image, [(10, 60, 20, 80)], CROPS_SUBDIR, "slide.tif", "test"
    )
    assert manifest.parent == tmp_path / "processed microscopy images"
    # The crop and its original, both from the manifest in the crops folder (the default).
    assert find_crop_offset(crop.name) == ((20, 10), "manifest")
    assert find_crop_offset("slide.tif") == ((0, 0), "original")
    assert find_crop_offset("other_cropped (5 x 7).tif") == ((5, 7), "filename")
    assert find_crop_offset("other.tif") == (None, "unknown")
    # Another crops folder: nothing found there.
    assert find_crop_offset(crop.name, "elsewhere") == ((20, 10), "filename")

    # Manifests without the original entry: the original is recognised from file_origin.
    old = [r for r in json.loads(manifest.read_text()) if r["crop_mode"] != "original"]
    manifest.write_text(json.dumps(old))
    assert find_crop_offset("slide.tif") == ((0, 0), "original")


def test_get_crop_offset_quiet_for_originals_and_crops(tmp_path, rgb_image, recwarn):
    (crop,), manifest = _save_crops(
        rgb_image, [(10, 60, 20, 80)], CROPS_SUBDIR, "slide.tif", "test"
    )
    assert _get_crop_offset("slide.tif") == (0, 0)
    assert _get_crop_offset(crop.name, manifest.parent) == (20, 10)  # absolute path works too
    assert len(recwarn) == 0


def test_overwriting_a_crop_of_another_size_warns_and_is_recorded(tmp_path, rgb_image, recwarn):
    # Same corner (20, 10), so the same file name, but another size.
    _save_crops(rgb_image, [(10, 60, 20, 80)], CROPS_SUBDIR, "slide.tif", "test")
    _save_crops(rgb_image, [(10, 60, 20, 80)], CROPS_SUBDIR, "slide.tif", "test")  # same size
    assert len(recwarn) == 0  # identical crop: nothing lost

    with pytest.warns(UserWarning, match=r"60 x 50 px at x=20, y=10"):
        (path,), manifest = _save_crops(
            rgb_image, [(10, 110, 20, 120)], CROPS_SUBDIR, "slide.tif", "test"
        )
    with pytest.warns(UserWarning, match=r"100 x 100 px"):
        _save_crops(rgb_image, [(10, 40, 20, 50)], CROPS_SUBDIR, "slide.tif", "test")

    (record,) = [r for r in json.loads(manifest.read_text()) if r["filename"] == path.name]
    assert (record["crop_width"], record["crop_height"]) == (30, 30)
    assert [(o["crop_width"], o["crop_height"]) for o in record["overwritten"]] == [
        (60, 50),
        (100, 100),
    ]
    assert all(o["date"] and (o["crop_x"], o["crop_y"]) == (20, 10) for o in record["overwritten"])


def test_slicer_shows_overwrite_warning(tiff_files):
    from spatial_sc_tools.widgets import _ImageSlicer

    slicer = _ImageSlicer(tiff_files["plain"])
    slicer.mode.value = "Slice"  # crops from the grid (replaced below)
    slicer._grid_boxes = lambda: [(0, 50, 0, 50)]
    slicer._on_save_clicked(None)
    slicer._grid_boxes = lambda: [(0, 80, 0, 80)]  # same corner, another size
    slicer._on_save_clicked(None)
    # shown in the slicer's status box, as a warning (amber)
    assert "50 x 50 px" in status_text(slicer.status)
    assert "color:#b9770e'>&#9888;" in slicer.status.value


# ---------------------------------------------------------------- crops of 16-bit images


def _fluo_image():
    """16-bit: background 1000, a bright top band (2000, rows 0-99) and one hot pixel."""
    img = np.full((300, 200), 1000, np.uint16)
    img[:100] = 2000
    img[250, 150] = 60000  # a single hot pixel, outside both crops below
    return img


def test_percentile_range_exact_and_strip_by_strip(monkeypatch):
    from spatial_sc_tools import crops

    rng = np.random.default_rng(0)
    img = rng.integers(0, 4000, (301, 97), dtype=np.uint16)
    for q in [(0, 100), (0.1, 99.9), (2, 98)]:
        expected = tuple(float(np.percentile(img, p, method="inverted_cdf")) for p in q)
        assert crops._image_range(img, q) == expected
        monkeypatch.setattr(crops, "_RANGE_STRIP_BYTES", 97 * 2 * 7)  # 7 rows per strip
        assert crops._image_range(img, q) == expected  # same, read in 44 strips
        monkeypatch.undo()
    floats = rng.normal(100, 10, (200, 50)).astype(np.float32)
    low, high = crops._image_range(floats, (1, 99))  # binned: close to the exact values
    assert low == pytest.approx(np.percentile(floats, 1), abs=0.01)
    assert high == pytest.approx(np.percentile(floats, 99), abs=0.01)
    with pytest.raises(ValueError, match="percentiles"):
        crops._check_percentiles((99, 1))


def test_16bit_crops_global_scaling_ignores_a_hot_pixel(tmp_path):
    import tifffile

    boxes = [(0, 100, 0, 100), (150, 200, 0, 100)]  # the bright band; background only
    (top, low), manifest = _save_crops(_fluo_image(), boxes, CROPS_SUBDIR, "f.tif", "test")
    a, b = tifffile.imread(top), tifffile.imread(low)
    # global, the clip rule: 1000..2000 (the hot pixel is ignored) -> 0..255
    assert a.dtype == np.uint8 and a.max() == 255 and b.max() == 0
    record = json.loads(manifest.read_text())[-1]
    assert record["intensity_scaling"] == "global" and record["intensity_range"] == [1000, 2000]
    assert record["intensity_clip"] == "0.05 % of the pixels at each end, at most 100"
    assert "intensity_percentiles" not in record

    # min..max (0, 100): the hot pixel squeezes everything (2000 of 1000..60000 -> 4)
    (top, _), _ = _save_crops(_fluo_image(), boxes, CROPS_SUBDIR, "g.tif", "test",
                              intensity_percentiles=(0, 100))  # fmt: skip
    assert tifffile.imread(top).max() == 255 * 1000 // 59000


def test_16bit_crops_local_scaling(tmp_path):
    import tifffile

    boxes = [(0, 100, 0, 100), (150, 200, 0, 100)]
    img = _fluo_image()
    img[150:200, :100] = np.arange(100, dtype=np.uint16) + 1000  # a gradient in crop 2
    (top, low), manifest = _save_crops(img, boxes, CROPS_SUBDIR, "f.tif", "test",
                                       intensity_scaling="local")  # fmt: skip
    records = json.loads(manifest.read_text())
    # each crop its own range: the uniform top crop has no range (all 0), crop 2 0..255
    assert records[-2]["intensity_range"] == [2000, 2000] and tifffile.imread(top).max() == 0
    assert records[-1]["intensity_range"] == [1000, 1099] and tifffile.imread(low).max() == 255
    with pytest.raises(ValueError, match="intensity_scaling"):
        _save_crops(img, boxes, CROPS_SUBDIR, "f.tif", "test", intensity_scaling="both")


def test_8bit_crops_untouched(tmp_path, rgb_image):
    (path,), manifest = _save_crops(rgb_image, [(0, 50, 0, 50)], CROPS_SUBDIR, "he.tif", "t")
    record = json.loads(manifest.read_text())[-1]
    assert "intensity_range" not in record and "intensity_scaling" not in record


def test_slicer_reads_the_global_range_once(tmp_path, monkeypatch):
    import tifffile

    from spatial_sc_tools import widgets
    from spatial_sc_tools.widgets import _ImageSlicer

    tifffile.imwrite(tmp_path / "fluo16.tif", _fluo_image())
    calls = []
    original = widgets._image_range
    monkeypatch.setattr(widgets, "_image_range", lambda *a: calls.append(1) or original(*a))
    slicer = _ImageSlicer("fluo16.tif")  # relative: in the project directory (tmp_path)
    slicer.mode.value = "Slice"
    for box in [(0, 100, 0, 100), (150, 200, 0, 100)]:
        slicer._grid_boxes = lambda box=box: [box]
        slicer._on_save_clicked(None)
    assert calls == [1]  # read once for both saves
    manifest = tmp_path / CROPS_SUBDIR / "fluo16_crops_metadata.json"
    assert {tuple(r["intensity_range"]) for r in json.loads(manifest.read_text())
            if "intensity_range" in r} == {(1000, 2000)}  # fmt: skip
    with pytest.raises(ValueError, match="intensity_scaling"):
        _ImageSlicer("fluo16.tif", intensity_scaling="nope")


def test_16bit_crops_keep_a_sparse_signal(tmp_path):
    """The clip rule leaves out at most 100 pixels at each end: a sparse bright signal (a few
    hundred pixels in a large image) keeps its range in the 8-bit crop."""
    import tifffile

    img = np.full((2000, 2000), 1000, np.uint16)
    img[100:120, 100:120] = np.linspace(20000, 40000, 400).reshape(20, 20).astype(np.uint16)
    (crop,), _ = _save_crops(img, [(0, 300, 0, 300)], CROPS_SUBDIR, "sparse.tif", "test")
    saved = tifffile.imread(crop)
    assert saved[100, 100] < 200 and saved[119, 119] > 240  # graded, not all saturated


def test_rois_over_the_vertex_limit_named_in_one_warning(tmp_path):
    """ROIs with more vertices than max_vertices (default 1000) are left out with one warning
    naming each, with its vertex count."""
    from synthetic import square, write_roi_zip

    t = np.linspace(0, 2 * np.pi, 1200, endpoint=False)
    big = np.c_[500 + 100 * np.cos(t), 500 + 100 * np.sin(t)]
    write_roi_zip(tmp_path / "r.zip", {"small": square(0, 0, 10), "big": big})
    with pytest.warns(UserWarning, match=r"left out: big \(1200 vertices\)\. To read them"):
        polys = sst.load_polys_from_roi("r.zip", subdir=tmp_path)
    assert [n for n, _ in polys] == ["small"]
    assert len(sst.load_polys_from_roi("r.zip", subdir=tmp_path, max_vertices=None)) == 2
