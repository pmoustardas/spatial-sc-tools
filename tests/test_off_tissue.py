"""Bins marked outside the tissue (in_tissue = 0), the raw matrix and its probe-set genes, and
polygons that get no counts (Visium HD and CosMx)."""

import logging
import warnings

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box
from synthetic import write_cosmx_export, write_visium_dir

import spatial_sc_tools as sst

# 20 x 20 bins of 10 px; the last 10 bins (row 19, x = 105 ... 195) are marked in_tissue = 0
# and are not in the filtered matrix. "edge" holds 5 tissue bins (row 18) and 5 off-tissue
# bins (row 19); "outside" holds only off-tissue bins; "inner" only tissue bins.


@pytest.fixture
def edge_dir(tmp_path):
    return write_visium_dir(
        tmp_path / "visium", n_not_in_matrix=10, off_tissue=True, probe_set=True,
        raw_extra_genes=4,
    )  # fmt: skip


@pytest.fixture
def edge_gdf():
    gdf = gpd.GeoDataFrame(
        geometry=[box(0, 0, 50, 50), box(100, 180, 150, 200), box(150, 190, 200, 200)]
    )
    gdf["id"] = ["ID_1", "ID_2", "ID_3"]
    gdf["name"] = ["inner", "edge", "outside"]
    return gdf


def _messages(record):
    """The UserWarnings recorded. pytest.warns also records other warnings raised meanwhile,
    eg a ResourceWarning for a file left open by an earlier test, emitted whenever garbage
    collection happens to run: counted, they made these tests fail now and then."""
    return [str(w.message) for w in record if issubclass(w.category, UserWarning)]


def test_filtered_matrix_warns_about_off_tissue_bins(edge_dir, edge_gdf):
    with pytest.warns(UserWarning) as record:
        bins, _, _ = sst.assign_bins_to_polygons(edge_gdf, edge_dir)
    off, empty = _messages(record)
    assert off.startswith("10 bins inside 2 polygon(s) are not in the expression matrix")
    assert "1 of these polygon(s) hold no other bins" in off
    assert "h5_filename='raw_feature_bc_matrix.h5'" in off
    assert empty.startswith("1 of 3 polygon(s) contain no bins of the expression matrix")
    assert empty.endswith("ID_3 (outside)")
    assert sorted(bins.obs["id"].unique()) == ["ID_1", "ID_2"]


def test_raw_matrix_includes_off_tissue_bins(edge_dir, edge_gdf, caplog):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning: every polygon gets bins
        # (except anndata's, while reading: the raw file repeats a gene name)
        warnings.filterwarnings("ignore", message="Variable names are not unique")
        with caplog.at_level(logging.INFO, logger="spatial_sc_tools"):
            raw, _, _ = sst.assign_bins_to_polygons(
                edge_gdf, edge_dir, h5_filename="raw_feature_bc_matrix.h5"
            )
    assert "10 bins inside polygons are marked as outside the tissue" in caplog.text
    assert "4 genes outside it removed" in caplog.text
    assert sorted(raw.obs["id"].unique()) == ["ID_1", "ID_2", "ID_3"]
    assert (raw.obs.loc[raw.obs["id"] == "ID_3", "in_tissue"] == 0).all()

    # same genes as the filtered matrix, and the same counts for the bins in both
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        filtered, _, _ = sst.assign_bins_to_polygons(edge_gdf, edge_dir)
    assert list(raw.var_names) == list(filtered.var_names)  # "Gene1" is the probe-set gene
    assert list(raw.var["gene_ids"]) == list(filtered.var["gene_ids"])
    shared = filtered.obs_names
    np.testing.assert_array_equal(raw[shared].X.toarray(), filtered.X.toarray())


def test_probe_set_genes_only_false_keeps_every_gene(edge_dir, edge_gdf):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw, _, _ = sst.assign_bins_to_polygons(
            edge_gdf, edge_dir, h5_filename="raw_feature_bc_matrix.h5", probe_set_genes_only=False
        )
    assert raw.n_vars == 6 + 4


def test_file_without_probe_set_keeps_every_gene(tmp_path, edge_gdf, caplog):
    folder = write_visium_dir(tmp_path / "v3", n_not_in_matrix=10, raw_extra_genes=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with caplog.at_level(logging.INFO, logger="spatial_sc_tools"):
            raw, _, _ = sst.assign_bins_to_polygons(
                edge_gdf, folder, h5_filename="raw_feature_bc_matrix.h5"
            )
    assert raw.n_vars == 10
    assert "records no probe set: all 10 genes kept" in caplog.text


def test_filtered_matrix_unchanged_by_the_probe_set(edge_dir, polygons_gdf):
    """A filtered matrix holds only probe-set genes: the cut removes nothing."""
    a, _, _ = sst.assign_bins_to_polygons(polygons_gdf, edge_dir)
    b, _, _ = sst.assign_bins_to_polygons(polygons_gdf, edge_dir, probe_set_genes_only=False)
    assert list(a.var_names) == list(b.var_names)
    np.testing.assert_array_equal(a.X.toarray(), b.X.toarray())


def test_bins_of_other_platforms_only_get_the_no_counts_warning(edge_gdf):
    """CosMx bins (bins=): no in_tissue, so no off-tissue check; empty polygons listed."""
    import anndata as ad
    import pandas as pd

    obs = pd.DataFrame(
        {"pxl_col_in_fullres": [25.0, 125.0], "pxl_row_in_fullres": [25.0, 185.0]},
        index=["b1", "b2"],
    )
    bins = ad.AnnData(X=np.ones((2, 1), np.float32), obs=obs)
    with pytest.warns(UserWarning) as record:
        sst.assign_bins_to_polygons(edge_gdf, bins=bins)
    (message,) = _messages(record)
    assert message.startswith("1 of 3 polygon(s) contain no bins of the expression matrix")


def test_polygons_without_transcripts_are_listed(tmp_path):
    write_cosmx_export(tmp_path / "CosMx source")
    fov = sst.read_cosmx_fov(1, pixel_size_um=0.12, load_cells=False)
    gdf = sst.polygons_to_geodataframe(
        [("cell", box(10, 10, 30, 30)), ("empty", box(0, 50, 5, 55))]
    )
    with pytest.warns(
        UserWarning, match=r"1 of 2 polygon\(s\) contain no transcripts.*Cell_2 \(empty\)"
    ):
        cells = sst.aggregate_transcripts_by_polygon(fov.transcripts, gdf)
    assert list(cells.obs["id"]) == ["Cell_1"]


@pytest.mark.parametrize("mode", ["none", "color", "size", "colorsize", "text"])
def test_bin_plot_leaves_bins_without_counts_out_of_the_count_modes(edge_dir, edge_gdf, mode):
    """Off-tissue bins inside polygons have no count (filtered matrix): every count mode leaves
    them out, "none" draws them as bins in a polygon."""
    import matplotlib.pyplot as plt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, joined, overlapping = sst.assign_bins_to_polygons(edge_gdf, edge_dir)
    in_polygons = joined[joined["is_within_polygon"]]
    with_counts = int(in_polygons["gene_counts"].notna().sum())
    assert with_counts == len(in_polygons) - 10
    image = np.zeros((200, 200), np.uint8)
    sst.plot_barcode_overlay(
        "t", edge_gdf, image, overlapping, joined, visualize_counts=mode, figsize=(4, 4)
    )
    ax = plt.gcf().axes[0]
    if mode == "text":
        assert len(ax.texts) == with_counts
    else:
        drawn = [len(c.get_offsets()) for c in ax.collections if len(c.get_offsets())]
        assert (len(in_polygons) if mode == "none" else with_counts) in drawn
