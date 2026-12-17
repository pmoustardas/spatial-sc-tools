"""make_spatial_anndata: cells + polygons + image in the Space Ranger AnnData layout."""

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import shapely

import spatial_sc_tools as sst


@pytest.fixture
def cells(visium_dir, polygons_gdf):
    bins, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    cells.obs["clusters"] = pd.Categorical(["0", "1", "0"])
    return cells


def test_cropped(cells, polygons_gdf, rgb_image):
    adata = sst.make_spatial_anndata(cells, polygons_gdf, rgb_image, margin=5)
    # Polygons span x, y = 0..190 (fixture): crop from (0, 0) (clipped) to (195, 195).
    meta = adata.uns["spatial"]["tissue"]
    assert meta["metadata"]["crop_offset"] == [0.0, 0.0]
    image = meta["images"]["hires"]
    np.testing.assert_array_equal(image, rgb_image[:195, :195])
    assert meta["scalefactors"]["tissue_hires_scalef"] == 1.0

    centroids = np.array([[g.centroid.x, g.centroid.y] for g in polygons_gdf.geometry])
    np.testing.assert_allclose(adata.obsm["spatial_fullres"], centroids)
    np.testing.assert_allclose(adata.obsm["spatial"], centroids)  # offset 0 here
    np.testing.assert_allclose(adata.obs["area"], polygons_gdf.area)
    assert shapely.from_wkt(adata.obs["polygon_wkt"].iloc[2]).equals(polygons_gdf.geometry.iloc[2])
    assert "spatial" not in cells.obsm and "area" not in cells.obs  # input unchanged


def test_crop_offset_shifts_positions(cells, polygons_gdf, rgb_image):
    shifted = polygons_gdf.copy()
    shifted["geometry"] = shifted.translate(30, 40)  # so the crop does not start at 0
    image = np.zeros((300, 300, 3), dtype=np.uint8)
    adata = sst.make_spatial_anndata(cells, shifted, image, margin=5)
    offset = adata.uns["spatial"]["tissue"]["metadata"]["crop_offset"]
    assert offset == [25.0, 35.0]
    np.testing.assert_allclose(adata.obsm["spatial"] + offset, adata.obsm["spatial_fullres"])


def test_whole_image_and_downsampling(cells, polygons_gdf, rgb_image):
    whole = sst.make_spatial_anndata(cells, polygons_gdf, rgb_image, crop=False, max_image_px=50)
    meta = whole.uns["spatial"]["tissue"]
    assert meta["metadata"]["crop_offset"] == [0.0, 0.0]
    assert meta["scalefactors"]["tissue_hires_scalef"] == 0.25  # 200 px stored as 50
    assert meta["images"]["hires"].shape[:2] == (50, 50)


def test_scanpy_spatial_plot_puts_cells_on_the_image(cells, polygons_gdf, rgb_image):
    adata = sst.make_spatial_anndata(cells, polygons_gdf, rgb_image, max_image_px=100)
    with pytest.warns(FutureWarning):  # scanpy recommends squidpy.pl.spatial_scatter now
        ax = sc.pl.spatial(adata, color="clusters", show=False)[0]
    # scanpy draws one circle per cell, in stored-image pixels: obsm["spatial"] * scalef
    scalef = adata.uns["spatial"]["tissue"]["scalefactors"]["tissue_hires_scalef"]
    (circles,) = [c for c in ax.collections if len(c.get_paths()) == adata.n_obs]
    centres = np.array([(p.vertices.min(0) + p.vertices.max(0)) / 2 for p in circles.get_paths()])
    np.testing.assert_allclose(centres, adata.obsm["spatial"] * scalef)


def test_h5ad_round_trip(tmp_path, cells, polygons_gdf, rgb_image):
    adata = sst.make_spatial_anndata(cells, polygons_gdf, rgb_image)
    adata.write_h5ad(tmp_path / "cells.h5ad")
    back = sc.read_h5ad(tmp_path / "cells.h5ad")
    np.testing.assert_allclose(back.obsm["spatial"], adata.obsm["spatial"])
    assert back.uns["spatial"]["tissue"]["images"]["hires"].shape == (
        adata.uns["spatial"]["tissue"]["images"]["hires"].shape
    )


def test_polygons_must_be_the_geodataframe_and_missing_polygon(cells, polygons_gdf, rgb_image):
    as_list = list(zip(polygons_gdf["id"], polygons_gdf.geometry, strict=True))
    with pytest.raises(TypeError, match="polygons must be a GeoDataFrame"):
        sst.make_spatial_anndata(cells, as_list, rgb_image)  # a list: not taken
    with pytest.raises(KeyError, match="no polygon"):
        sst.make_spatial_anndata(cells, polygons_gdf.iloc[:2], rgb_image)
