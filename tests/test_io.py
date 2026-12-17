import numpy as np
import pytest
import tifffile

from spatial_sc_tools import open_image, read_region
from spatial_sc_tools.images import _crop_image, read_thumbnail


@pytest.mark.parametrize("kind", ["plain", "pyramid"])
def test_open_image_is_lazy_and_exact(tiff_files, rgb_image, kind):
    img = open_image(tiff_files[kind])
    assert not isinstance(img, np.ndarray) or isinstance(img, np.memmap)
    assert img.shape == rgb_image.shape
    np.testing.assert_array_equal(read_region(img, (10, 20, 50, 70)), rgb_image[20:70, 10:50])
    np.testing.assert_array_equal(read_region(tiff_files[kind], (0, 0, 5, 5)), rgb_image[0:5, 0:5])


def test_thumbnail_uses_pyramid(tiff_files):
    thumb, h, w = read_thumbnail(tiff_files["pyramid"], max_px=100)
    assert (h, w) == (200, 200)
    assert thumb.shape == (100, 100, 3)  # level 1 is exactly 100 px: no extra striding


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        open_image("does_not_exist.tif")


@pytest.mark.parametrize("kind", ["plain", "pyramid"])
@pytest.mark.parametrize("as_str", [False, True])
@pytest.mark.parametrize("bbox", [None, (10, 20, 50, 70)])
@pytest.mark.parametrize("max_px", [None, 30])
def test_crop_image_accepts_paths(tiff_files, rgb_image, kind, as_str, bbox, max_px):
    path = str(tiff_files[kind]) if as_str else tiff_files[kind]
    expected, expected_extent = _crop_image(rgb_image, bbox, max_px)
    region, extent = _crop_image(path, bbox, max_px)
    np.testing.assert_array_equal(region, expected)
    assert extent == expected_extent


# read_region cuts the bbox to the image, as the plots do


def test_read_region_bbox_reaching_past_the_edges():
    img = np.arange(20 * 30).reshape(20, 30)
    np.testing.assert_array_equal(read_region(img, (-10, -5, 4, 3)), img[0:3, 0:4])
    np.testing.assert_array_equal(read_region(img, (25, 15, 40, 40)), img[15:20, 25:30])
    np.testing.assert_array_equal(read_region(img, (5, 5, 10, 10)), img[5:10, 5:10])
    assert read_region(img, (100, 100, 120, 120)).size == 0  # entirely outside


def test_read_region_of_a_file_stored_channels_first(tmp_path):
    stack = np.arange(5 * 20 * 30, dtype=np.uint16).reshape(5, 20, 30)
    tifffile.imwrite(tmp_path / "stack.tif", stack, imagej=True, metadata={"axes": "CYX"})
    with pytest.warns(UserWarning, match="stored channels first"):
        region = read_region(tmp_path / "stack.tif", (2, 3, 12, 8))
    np.testing.assert_array_equal(region, np.moveaxis(stack[:, 3:8, 2:12], 0, -1))


def test_display_ready_with_nan():
    from spatial_sc_tools.images import _display_ready

    region = np.linspace(0, 1, 400, dtype=np.float32).reshape(20, 20)
    clean = _display_ready(region)
    region[3, 4] = np.nan
    shown = _display_ready(region)
    assert np.isfinite(shown).all() and shown[3, 4] == 0  # NaN shown black, the rest visible
    assert np.abs(np.delete(shown.ravel(), 64) - np.delete(clean.ravel(), 64)).max() < 0.01
    assert (_display_ready(np.full((5, 5), np.nan, np.float32)) == 0).all()
    uint8 = np.zeros((4, 4), np.uint8)
    assert _display_ready(uint8) is uint8  # 8-bit: as it is


def test_bbox_display_uses_the_same_stretch(tmp_path):
    from spatial_sc_tools.images import _display_ready
    from spatial_sc_tools.widgets import _bbox_load_display

    img = (np.arange(40 * 50, dtype=np.uint16).reshape(40, 50) * 7) % 3000
    tifffile.imwrite(tmp_path / "g16.tif", img)
    disp, h, w = _bbox_load_display(tmp_path / "g16.tif", 2000)
    assert (h, w) == (40, 50)
    np.testing.assert_array_equal(disp, _display_ready(img))


def test_clip_rule():
    """At each end, 0.05 % of the values are left out, at most 100."""
    from spatial_sc_tools.images import _clip_count, _clip_limits

    assert _clip_count(4_000_000) == 100  # capped
    assert _clip_count(100_000) == 50  # 0.05 %
    assert _clip_count(500) == 0  # small: min..max
    values = np.arange(1_000_000, dtype=np.float32)
    assert _clip_limits(values) == (100.0, 999_899.0)  # 100 left out at each end
    assert _clip_limits(values, (1, 99)) == pytest.approx((9999.99, 989999.01))  # percentiles
    assert _clip_limits(np.array([np.nan, 1.0, 2.0])) == (1.0, 2.0)  # NaN left out


def test_display_keeps_a_sparse_bright_signal_in_range(tmp_path):
    """A sparse real signal (a 'nucleus' of 400 px in 4 million) keeps its range: only stray
    pixels are clipped (with any fixed percentile of 0.01 % or more it would be clipped whole,
    and the background stretched to white)."""
    from spatial_sc_tools.images import _display_ready
    from spatial_sc_tools.widgets import _bbox_load_display, _make_thumbnail

    img = np.full((2000, 2000), 1000, np.uint16)
    img[1000:1020, 1000:1020] = np.linspace(20000, 40000, 400).reshape(20, 20).astype(np.uint16)
    img[5, 5] = 65535  # a hot pixel
    shown = _display_ready(img)
    assert shown[5, 5] == 1  # the hot pixel saturated
    assert shown[1000, 1000] < 0.6 and shown[1019, 1019] > 0.95  # the nucleus keeps its range
    assert shown[0, 0] == 0  # background dark
    tifffile.imwrite(tmp_path / "g.tif", img)
    disp, _, _ = _bbox_load_display(tmp_path / "g.tif", 4000)
    np.testing.assert_array_equal(disp, shown)  # draw_bboxes: the same
    thumb = _make_thumbnail(img, target_width=2000)  # the slicer's preview: the same
    assert abs(int(thumb[1000, 1000, 0]) / 255 - shown[1000, 1000]) < 0.01
