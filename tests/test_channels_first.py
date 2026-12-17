"""Images stored channels first (C, H, W): read as (H, W, C) by the plots, the editor and the
exports, with a warning; images stored channels last are not touched."""

import warnings

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.images import _clip_limits
from spatial_sc_tools.widgets import PolygonEditor

RNG = np.random.default_rng(0)
RGB = RNG.integers(0, 256, (300, 400, 3), dtype=np.uint8)
STACK = RNG.integers(0, 4000, (5, 300, 400), dtype=np.uint16)  # eg CosMx Morphology2D
CELLS = ad.AnnData(np.ones((1, 1)), obs=pd.DataFrame({"id": ["Cell_1"]}, index=["Cell_1"]))
GDF = sst.polygons_to_geodataframe([("a", box(100, 100, 150, 150))])
WARNING = "stored channels first"


@pytest.fixture(params=["array", "tif"])
def as_given(request):
    """The image as an array or as a TIFF path (with its axis letters)."""

    def give(image):
        if request.param == "array":
            return image
        tifffile.imwrite(sst.project_path("img.tif"), image, metadata={"axes": "CYX"})
        return sst.project_path("img.tif")

    return give


def _shown(func, *args, **kwargs):
    func(*args, **kwargs)
    array = np.asarray(plt.gcf().axes[0].images[0].get_array())
    plt.close("all")
    return array


def test_rgb_stored_channels_first_shown_in_colour(as_given):
    image = as_given(np.moveaxis(RGB, -1, 0).copy())
    with pytest.warns(UserWarning, match=WARNING + r".*400 x 300 px with 3 channels; shown as a"):
        shown = _shown(sst.plot_overlay_filtered, "t", GDF, image, bbox=(50, 50, 250, 250))
    np.testing.assert_array_equal(shown, RGB[50:250, 50:250])


def test_stack_first_channel_shown_with_advice(as_given):
    image = as_given(STACK)
    with pytest.warns(UserWarning, match=WARNING + r".*only the first channel.*composite"):
        shown = _shown(sst.plot_overlay_filtered, "t", GDF, image, bbox=(50, 50, 250, 250))
    expected = STACK[0, 50:250, 50:250].astype(float)
    lo, hi = _clip_limits(expected)  # the clip rule
    np.testing.assert_allclose(shown, np.clip((expected - lo) / (hi - lo + 1e-9), 0, 1), 1e-5)


def test_every_image_plot_takes_it():
    cells = CELLS.copy()
    cells.obs["clusters"] = ["0"]
    transcripts = pd.DataFrame({"x": [110.0], "y": [110.0], "gene": ["A"]})
    for call in (
        lambda: sst.plot_overlay_filtered("t", GDF, STACK),
        lambda: sst.plot_transcripts("t", GDF, STACK, transcripts),
        lambda: sst.plot_by_obs("t", GDF, STACK, cells),
    ):
        with pytest.warns(UserWarning, match=WARNING):
            assert _shown(call).shape == (300, 400)


def test_spatial_anndata_and_repository_package(as_given):
    image = as_given(STACK)
    with pytest.warns(UserWarning, match=WARNING):
        spatial = sst.make_spatial_anndata(CELLS, GDF, image, margin=0)
    assert spatial.uns["spatial"]["tissue"]["images"]["hires"].shape == (50, 50)
    with pytest.warns(UserWarning, match=WARNING):
        package = sst.export_for_repository(CELLS, GDF, image, "pkg", margin=0)
    # the image file in its own layout, original values
    np.testing.assert_array_equal(tifffile.imread(package["image"]), STACK[:, 100:150, 100:150])
    assert "5 channels, stored channels first" in package["readme"].read_text()


def test_editor_reads_it(as_given):
    image = as_given(STACK)
    with pytest.warns(UserWarning, match=WARNING):
        editor = PolygonEditor(polygons=[("a", box(100, 100, 150, 150))], img=image)
    assert editor._img.shape == (300, 400, 5) and editor._bg is not None


def test_thumbnail_and_size_of_a_stack():
    """read_thumbnail (draw_bboxes) gives the right size for 5 channels stored first."""
    path = sst.project_path("stack.tif")
    tifffile.imwrite(path, STACK, metadata={"axes": "CYX"})
    thumb, height, width = sst.read_thumbnail(path, max_px=200)
    assert (height, width) == (300, 400) and thumb.shape[-1] == 5


def test_channels_last_images_untouched():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
        shown = _shown(sst.plot_overlay_filtered, "t", GDF, RGB, bbox=(50, 50, 250, 250))
        grey = _shown(sst.plot_overlay_filtered, "t", GDF, RGB[..., 0])
        assert PolygonEditor(polygons=[], img=RGB)._img is RGB
    np.testing.assert_array_equal(shown, RGB[50:250, 50:250])
    assert grey.shape == (300, 400)
