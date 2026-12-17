"""Shared pytest fixtures. Plots are rendered off-screen (Agg backend)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402
from shapely.geometry import box  # noqa: E402
from synthetic import write_visium_dir  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def _project_dir(tmp_path):
    """Every test runs with its own temporary folder as the project directory."""
    from spatial_sc_tools import set_project_dir

    set_project_dir(tmp_path)
    yield tmp_path
    set_project_dir(None)


@pytest.fixture
def in_tmp_dir(tmp_path, monkeypatch):
    """Run the test with the working directory set to an empty temporary folder."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def visium_dir(tmp_path):
    """20 x 20 bins of 10 px (centres at 5, 15, ..., 195); 15 bins not in the matrix."""
    return write_visium_dir(tmp_path / "visium", n_not_in_matrix=15)


@pytest.fixture
def polygons_gdf():
    """Two overlapping squares (4 bins in the overlap) and one separate square."""
    gdf = gpd.GeoDataFrame(
        geometry=[box(0, 0, 60, 60), box(40, 40, 100, 100), box(150, 150, 190, 190)]
    )
    gdf["id"] = ["ID_1", "ID_2", "ID_3"]
    return gdf


@pytest.fixture
def rgb_image():
    """A 200 x 200 RGB uint8 image with a gradient, so crops are distinguishable."""
    y, x = np.mgrid[0:200, 0:200]
    return np.stack([x, y, (x + y) // 2], axis=-1).astype(np.uint8)


@pytest.fixture
def tiff_files(tmp_path, rgb_image):
    """The same image as an uncompressed TIFF and as a tiled, compressed pyramid TIFF."""
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(plain, rgb_image, photometric="rgb")
    pyramid = tmp_path / "pyramid.tif"
    with tifffile.TiffWriter(pyramid) as tw:
        opts = dict(tile=(64, 64), compression="zlib", photometric="rgb")
        tw.write(rgb_image, subifds=1, **opts)
        tw.write(rgb_image[::2, ::2], subfiletype=1, **opts)
    return {"plain": plain, "pyramid": pyramid}


def status_text(widget_html):
    """The text of an HTML message widget (eg the slicer's status box), tags removed."""
    import html
    import re

    return html.unescape(re.sub(r"<[^>]+>", " ", widget_html.value))
