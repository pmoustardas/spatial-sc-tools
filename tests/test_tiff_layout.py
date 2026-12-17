"""TIFFs written with their layout stated: images with several channels (not RGB)
as ImageJ hyperstacks, channels first, axes "CYX"; greyscale and RGB as one page."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.crops import _save_crops, _write_imagej_tiff
from spatial_sc_tools.images import _crop_image

RNG = np.random.default_rng(0)


@pytest.mark.parametrize("channels", [2, 5])
def test_channels_last_written_channels_first_with_axes(tmp_path, channels):
    data = RNG.integers(0, 60000, (40, 50, channels)).astype(np.uint16)
    _write_imagej_tiff(tmp_path / "m.tif", data)
    with tifffile.TiffFile(tmp_path / "m.tif") as tif:
        assert tif.is_imagej and tif.series[0].axes == "CYX"
        assert tif.series[0].shape == (channels, 40, 50)
    with pytest.warns(UserWarning, match="stored channels first"):
        back, _ = _crop_image(tmp_path / "m.tif")
    np.testing.assert_array_equal(back, data)


@pytest.mark.parametrize("shape", [(40, 50), (40, 50, 3), (40, 50, 4)])
def test_greyscale_and_colour_one_page_as_before(tmp_path, shape):
    data = RNG.integers(0, 256, shape).astype(np.uint8)
    _write_imagej_tiff(tmp_path / "g.tif", data)
    with tifffile.TiffFile(tmp_path / "g.tif") as tif:
        assert len(tif.pages) == 1 and not tif.is_imagej and tif.pages[0].description == ""
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "g.tif"), data)


def test_type_imagej_cannot_store_gets_axes_anyway(tmp_path):
    data = RNG.integers(0, 10, (20, 30, 5)).astype(np.int32)
    _write_imagej_tiff(tmp_path / "i.tif", data)
    with tifffile.TiffFile(tmp_path / "i.tif") as tif:
        assert tif.series[0].axes == "CYX" and tif.series[0].shape == (5, 20, 30)


def test_repository_package_of_a_channels_last_stack(tmp_path):
    image = RNG.integers(0, 4000, (300, 400, 5)).astype(np.uint16)  # (H, W, C) array
    gdf = sst.polygons_to_geodataframe([("a", box(100, 100, 150, 150))])
    cells = ad.AnnData(np.ones((1, 1)), obs=pd.DataFrame({"id": ["Cell_1"]}, index=["Cell_1"]))
    paths = sst.export_for_repository(cells, gdf, image, "pkg", margin=5)
    with tifffile.TiffFile(paths["image"]) as tif:
        assert tif.series[0].axes == "CYX" and tif.series[0].shape == (5, 60, 60)
    np.testing.assert_array_equal(
        tifffile.imread(paths["image"]), np.moveaxis(image[95:155, 95:155], -1, 0)
    )
    assert "5 channels, stored channels first (axes CYX)" in paths["readme"].read_text()


def test_slicer_crop_of_a_two_channel_image(tmp_path):
    image = RNG.integers(0, 256, (100, 120, 2)).astype(np.uint8)
    tifffile.imwrite(tmp_path / "two.tif", image)  # stored channels last (axes YXS)
    saved, _ = _save_crops(
        sst.open_image("two.tif"), [(10, 40, 20, 70)], "crops", "two.tif", "manual_box"
    )
    with tifffile.TiffFile(saved[0]) as tif:
        assert tif.series[0].axes == "CYX" and tif.series[0].shape == (2, 30, 50)
    np.testing.assert_array_equal(
        tifffile.imread(saved[0]), np.moveaxis(image[10:40, 20:70], -1, 0)
    )
