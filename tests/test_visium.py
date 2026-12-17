import logging

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

import spatial_sc_tools as sst

# Fixture layout (see conftest.py): ID_1 holds 36 bins, ID_2 36, ID_3 16;
# 4 bins lie in both ID_1 and ID_2. With default settings they stay in ID_1.


def test_defaults(visium_dir, polygons_gdf):
    adata, joined, overlapping = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    assert len(overlapping) == 4
    assert adata.obs["id"].value_counts().to_dict() == {"ID_1": 36, "ID_2": 32, "ID_3": 16}
    assert adata.obs_names.is_unique
    assert {"id", "is_within_polygon", "gene_counts", "index"} <= set(adata.obs)
    assert "geometry" not in adata.obs  # bin centres are in .obsm["spatial"] (saveable)
    np.testing.assert_allclose(adata.obs["gene_counts"], np.asarray(adata.X.sum(axis=1)).ravel())
    # gene_counts in the join: set exactly for the bins kept in adata.
    assert joined["gene_counts"].notna().sum() == adata.n_obs


def test_keep_one_overlap_false_drops_overlapping_bins(visium_dir, polygons_gdf):
    adata, _, overlapping = sst.assign_bins_to_polygons(
        polygons_gdf, visium_dir, keep_one_overlap=False
    )
    assert adata.n_obs == 84 - 4
    assert not adata.obs["index"].isin(overlapping).any()


def test_remove_overlaps_false_keeps_all_assignments(visium_dir, polygons_gdf):
    adata, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir, remove_overlaps=False)
    assert adata.obs["id"].value_counts().to_dict() == {"ID_1": 36, "ID_2": 36, "ID_3": 16}
    assert adata.obs_names.is_unique


@pytest.mark.parametrize("as_str", [True, False])
def test_path_forms(visium_dir, polygons_gdf, as_str):
    folder = str(visium_dir) if as_str else visium_dir  # no trailing slash needed
    adata, _, _ = sst.assign_bins_to_polygons(polygons_gdf, folder)
    assert adata.n_obs == 84


def test_positions_in_spatial_subfolder(visium_dir, polygons_gdf):
    (visium_dir / "spatial").mkdir()
    (visium_dir / "tissue_positions.parquet").rename(
        visium_dir / "spatial" / "tissue_positions.parquet"
    )
    adata, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    assert adata.n_obs == 84


def test_aggregate_matches_groupby_sum(visium_dir, polygons_gdf):
    adata, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir, remove_overlaps=False)
    cells = sst.aggregate_counts_by_polygon(adata)
    expected = (
        pd.DataFrame(adata.X.toarray(), index=adata.obs["id"].to_numpy()).groupby(level=0).sum()
    )
    assert list(cells.obs_names) == list(expected.index)
    np.testing.assert_array_equal(cells.X.toarray(), expected.to_numpy())
    assert cells.X.dtype == adata.X.dtype


def _rename_files(folder, target, h5="matrix.h5", positions="positions.parquet"):
    target.mkdir(parents=True, exist_ok=True)
    (folder / "filtered_feature_bc_matrix.h5").rename(target / h5)
    (folder / "tissue_positions.parquet").rename(target / positions)


def test_folder_and_filenames(visium_dir, polygons_gdf):
    _rename_files(visium_dir, visium_dir)
    adata, _, _ = sst.assign_bins_to_polygons(
        polygons_gdf, visium_dir, h5_filename="matrix.h5", positions_filename="positions.parquet"
    )
    assert adata.n_obs == 84


@pytest.mark.parametrize("subfolder", ["", "spatial"])
def test_filenames_only_searches_working_dir(
    in_tmp_dir, visium_dir, polygons_gdf, subfolder, caplog, monkeypatch
):
    _rename_files(visium_dir, in_tmp_dir / subfolder)
    monkeypatch.setattr(logging.getLogger("spatial_sc_tools"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="spatial_sc_tools"):
        adata, _, _ = sst.assign_bins_to_polygons(
            polygons_gdf, h5_filename="matrix.h5", positions_filename="positions.parquet"
        )
    assert adata.n_obs == 84
    assert f"Found matrix.h5 in {(in_tmp_dir / subfolder).resolve()}" in caplog.text


def test_defaults_search_working_dir(in_tmp_dir, visium_dir, polygons_gdf):
    _rename_files(
        visium_dir, in_tmp_dir, "filtered_feature_bc_matrix.h5", "tissue_positions.parquet"
    )
    adata, _, _ = sst.assign_bins_to_polygons(polygons_gdf)
    assert adata.n_obs == 84


def test_filename_with_folder_part(visium_dir, polygons_gdf):
    _rename_files(visium_dir, visium_dir / "elsewhere")
    adata, _, _ = sst.assign_bins_to_polygons(
        polygons_gdf,
        visium_dir,
        h5_filename="elsewhere/matrix.h5",
        positions_filename=visium_dir / "elsewhere" / "positions.parquet",  # absolute
    )
    assert adata.n_obs == 84


def test_missing_file_lists_searched_paths(visium_dir, polygons_gdf):
    with pytest.raises(FileNotFoundError) as err:
        sst.assign_bins_to_polygons(polygons_gdf, visium_dir, h5_filename="nope.h5")
    message = str(err.value)
    assert str((visium_dir / "nope.h5").resolve()) in message
    assert str((visium_dir / "spatial" / "nope.h5").resolve()) in message


# ---------------------------------------------------------------- polygon columns


def _described_polygons(polygons_gdf):
    """The fixture's three squares as (name, Polygon, group, region) tuples."""
    rows = [("roi_a", "A", "inner"), ("roi_b", "A", "outer"), ("roi_c", "B", None)]
    return [
        (name, geom, group, region)
        for (name, group, region), geom in zip(rows, polygons_gdf.geometry, strict=True)
    ]


def test_polygon_fields_reach_bins_and_cells(visium_dir, polygons_gdf):
    polygons = _described_polygons(polygons_gdf)
    gdf = sst.polygons_to_geodataframe(polygons, field_names=["group", "region"])
    gdf["area"] = gdf.area
    bins, joined, _ = sst.assign_bins_to_polygons(gdf, visium_dir)
    assert bins.uns["polygon_columns"] == ["name", "group", "region", "area"]
    first = bins.obs[bins.obs["id"] == "Cell_2"].iloc[0]
    assert (first["name"], first["group"], first["region"]) == ("roi_b", "A", "outer")
    assert {"name", "group", "region"} <= set(joined.columns)  # the join too

    cells = sst.aggregate_counts_by_polygon(bins)
    assert list(cells.obs.columns) == ["id", "name", "group", "region", "area"]
    assert cells.obs.loc["Cell_1", "name"] == "roi_a"
    assert cells.obs.loc["Cell_3", "group"] == "B"
    assert pd.isna(cells.obs.loc["Cell_3", "region"])
    assert cells.obs["area"].tolist() == pytest.approx([3600, 3600, 1600])

    # Without polygon columns: only the id
    assert list(sst.aggregate_counts_by_polygon(bins, polygon_columns=[]).obs.columns) == ["id"]


def test_polygon_columns_with_used_names_get_a_prefix(visium_dir, polygons_gdf):
    gdf = polygons_gdf.copy()
    gdf["in_tissue"] = ["x", "y", "z"]  # also a column of the bin positions
    bins, _, _ = sst.assign_bins_to_polygons(gdf, visium_dir)
    assert "polygon_in_tissue" in bins.uns["polygon_columns"]
    assert set(bins.obs["in_tissue"]) == {1}  # the bins' own column is kept
    cells = sst.aggregate_counts_by_polygon(bins)
    assert cells.obs["polygon_in_tissue"].tolist() == ["x", "y", "z"]


def test_columns_varying_within_a_polygon_are_left_out(visium_dir, polygons_gdf):
    bins, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    with pytest.warns(UserWarning, match="gene_counts"):
        cells = sst.aggregate_counts_by_polygon(bins, polygon_columns=["gene_counts"])
    assert "gene_counts" not in cells.obs


def test_cells_with_polygon_columns_save_and_plot(tmp_path, visium_dir, polygons_gdf, rgb_image):
    import matplotlib.pyplot as plt

    gdf = sst.polygons_to_geodataframe(
        _described_polygons(polygons_gdf), field_names=["group", "region"]
    )
    bins, _, _ = sst.assign_bins_to_polygons(gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    cells.write_h5ad(tmp_path / "cells.h5ad")  # strings and missing values can be saved
    # Colour by a polygon field that is in gdf too (no name clash in the merge)
    sst.plot_by_obs("t", gdf, rgb_image, cells, color_by="group", figsize=(3, 3))
    texts = [t.get_text() for t in plt.gcf().axes[0].get_legend().get_texts()]
    assert texts == ["A", "B"]


def test_y_direction_up_flips_the_bins(visium_dir, polygons_gdf):
    """Default "down": positions as Space Ranger gives them. "up": y = height - row."""
    from shapely.affinity import affine_transform

    down, joined_down, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    with pytest.raises(ValueError, match="image_height_px"):
        sst.assign_bins_to_polygons(polygons_gdf, visium_dir, y_direction="up")
    # The polygons flipped the same way find the same bins
    flipped_gdf = polygons_gdf.copy()
    flipped_gdf.geometry = [
        affine_transform(g, [1, 0, 0, -1, 0, 200]) for g in polygons_gdf.geometry
    ]
    up, joined_up, _ = sst.assign_bins_to_polygons(
        flipped_gdf, visium_dir, y_direction="up", image_height_px=200
    )
    np.testing.assert_allclose(
        joined_up["pxl_row_in_fullres"].to_numpy(),
        200 - joined_down["pxl_row_in_fullres"].to_numpy(),
    )
    np.testing.assert_allclose(
        up.obs["pxl_row_in_fullres"].to_numpy(), 200 - down.obs["pxl_row_in_fullres"].to_numpy()
    )
    assert list(up.obs["id"]) == list(down.obs["id"])
    with pytest.raises(ValueError, match="'down' or 'up'"):
        sst.assign_bins_to_polygons(polygons_gdf, visium_dir, y_direction="flipped")


def test_y_direction_up_not_for_other_bins(polygons_gdf):
    import anndata as ad

    bins = ad.AnnData(np.ones((1, 1)))
    bins.obs["pxl_col_in_fullres"], bins.obs["pxl_row_in_fullres"] = [5.0], [5.0]
    with pytest.raises(ValueError, match="read_cosmx_fov"):
        sst.assign_bins_to_polygons(polygons_gdf, bins=bins, y_direction="up", image_height_px=10)


def test_bin_centres_in_obsm_spatial_and_saveable(tmp_path, visium_dir, polygons_gdf):
    import anndata

    adata, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    xy = adata.obsm["spatial"]
    assert xy.shape == (adata.n_obs, 2) and xy.dtype.kind == "f"
    np.testing.assert_allclose(xy[:, 0], adata.obs["pxl_col_in_fullres"])
    np.testing.assert_allclose(xy[:, 1], adata.obs["pxl_row_in_fullres"])
    adata.write_h5ad(tmp_path / "bins.h5ad")  # plain numbers in .obsm
    back = anndata.read_h5ad(tmp_path / "bins.h5ad")
    np.testing.assert_allclose(back.obsm["spatial"], xy)
    cells = sst.aggregate_counts_by_polygon(adata)  # the same cells
    assert cells.obs["id"].tolist() == ["ID_1", "ID_2", "ID_3"]


def test_bin_centres_follow_y_direction(visium_dir, polygons_gdf):
    down, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    flipped = polygons_gdf.set_geometry(polygons_gdf.geometry.scale(1, -1, origin=(0, 100)))
    up, _, _ = sst.assign_bins_to_polygons(
        flipped, visium_dir, y_direction="up", image_height_px=200
    )  # the same bins, counted with y upwards
    y_down = pd.Series(down.obsm["spatial"][:, 1], index=down.obs["index"])
    y_up = pd.Series(up.obsm["spatial"][:, 1], index=up.obs["index"])
    common = y_down.index.intersection(y_up.index)
    assert len(common) and np.allclose(y_up[common], 200 - y_down[common])


def test_polygons_with_an_index_column(visium_dir, polygons_gdf):
    """gdf.reset_index() adds a column "index", the name of the bins' barcode column in the
    join: it is a polygon column like others."""
    plain = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    reset = polygons_gdf.reset_index()
    assert "index" in reset.columns
    bins, joined, overlapping = sst.assign_bins_to_polygons(reset, visium_dir)
    assert list(bins.obs_names) == list(plain[0].obs_names)
    assert (bins.X != plain[0].X).nnz == 0
    np.testing.assert_array_equal(overlapping, plain[2])
    assert bins.obs["polygon_index"].tolist() == [int(i[-1]) - 1 for i in bins.obs["id"]]
    assert "polygon_index" in joined.columns and (joined["index"] == joined.index).all()
    cells = sst.aggregate_counts_by_polygon(bins)
    assert "polygon_index" in cells.obs.columns
    # without such a column, the join's barcode column is "index"
    assert (plain[1]["index"] == plain[1].index).all()


def test_cosmx_bins_with_polygons_with_an_index_column():
    import pandas as pd

    tx = pd.DataFrame({"x": [5.0, 15.0, 25.0], "y": [5.0, 5.0, 5.0], "gene": ["A", "B", "A"]})
    bins = sst.bin_transcripts(tx, pixel_size_um=1, bin_size_um=10)
    gdf = sst.polygons_to_geodataframe([("a", box(0, 0, 20, 10))]).reset_index()
    cells_bins, _, _ = sst.assign_bins_to_polygons(gdf, bins=bins)
    assert cells_bins.n_obs == 2 and set(cells_bins.obs["id"]) == {"Cell_1"}
