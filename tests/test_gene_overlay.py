"""plot_gene_overlay (one gene, double staining) and plot_gene_overlays_for_list."""

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb
from matplotlib.legend import Legend

import spatial_sc_tools as sst
from spatial_sc_tools.plots import _gene_expression


@pytest.fixture
def cells():
    # Three polygons (conftest polygons_gdf): GeneA high in ID_1, GeneB high in ID_2,
    # both in ID_3. Raw counts; e - 1 so that log1p gives round numbers (0, 1, 2).
    e = np.e
    x = np.array([[e**2 - 1, 0, 1], [0, e**2 - 1, 1], [e**2 - 1, e**2 - 1, 1]], dtype=float)
    adata = anndata.AnnData(
        X=x,
        obs=pd.DataFrame({"id": ["ID_1", "ID_2", "ID_3"]}, index=["ID_1", "ID_2", "ID_3"]),
        var=pd.DataFrame(index=["GeneA", "GeneB", "GeneC"]),
    )
    adata.obs["clusters"] = pd.Categorical(["0", "1", "1"])
    adata.layers["raw"] = x * 2
    return adata


def _fills(ax):
    """Facecolours (RGB) of the filled polygons, in drawing order."""
    coll = [c for c in ax.collections if len(c.get_paths()) == 3 and c.get_facecolor().size]
    return [tuple(np.round(f[:3], 3)) for f in coll[0].get_facecolor()]


def _plot(polygons_gdf, rgb_image, cells, gene="GeneA", **kwargs):
    fig, ax = sst.plot_gene_overlay(polygons_gdf, rgb_image, cells, gene, figsize=(4, 4), **kwargs)
    return fig, ax


def test_default_black_to_green(polygons_gdf, rgb_image, cells):
    _, ax = _plot(polygons_gdf, rgb_image, cells)
    green = tuple(np.round(to_rgb("#00ff00"), 3))
    assert _fills(ax) == [green, (0.0, 0.0, 0.0), green]  # log1p: 2, 0, 2 on a 0..2 range
    assert len(ax.get_xticks()) == 0 and not ax.get_frame_on()  # clean figure by default
    assert ax.get_title() == "GeneA"
    colorbar_label = ax.figure.axes[1].get_ylabel()
    assert colorbar_label == "GeneA (log1p)"


def test_double_staining(polygons_gdf, rgb_image, cells):
    _, ax = _plot(polygons_gdf, rgb_image, cells, second_gene="GeneB")
    # ID_1: GeneA only → green; ID_2: GeneB only → red; ID_3: both → yellow
    assert _fills(ax) == [(0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
    assert ax.get_title() == "GeneA + GeneB"
    labels = [t.get_text() for t in ax.texts]
    assert "GeneA (green)" in labels and "GeneB (red)" in labels
    (key,) = ax.child_axes  # the 2-D colour key replaces the colour bar
    assert key.get_title() == "both: yellow"
    with pytest.raises(ValueError, match="Double staining"):
        _plot(polygons_gdf, rgb_image, cells, second_gene="GeneB", norm_mode="zscore")


def test_fixed_range_and_layer(polygons_gdf, rgb_image, cells):
    _, ax = _plot(polygons_gdf, rgb_image, cells, vmin=0, vmax=4)
    half = np.array(to_rgb("#00ff00")) * 0.5
    np.testing.assert_allclose(_fills(ax)[0], half, atol=0.01)  # 2 on a 0..4 range (256-step map)
    x = _gene_expression(cells, "GeneC", layer="raw", log1p=False)
    np.testing.assert_allclose(x, [2, 2, 2])


def test_clusters_outlines_filter_and_legend(polygons_gdf, rgb_image, cells):
    cells.uns["clusters_colors"] = ["#123456", "#abcdef"]  # as scanpy stores them
    _, ax = _plot(polygons_gdf, rgb_image, cells, cluster_key="clusters")
    (legend,) = [c for c in ax.get_children() if isinstance(c, Legend)]
    assert [t.get_text() for t in legend.get_texts()] == ["0", "1"]
    faces = [to_rgb(h.get_facecolor()) for h in legend.legend_handles]
    assert faces == [to_rgb("#123456"), to_rgb("#abcdef")]

    _, ax = _plot(polygons_gdf, rgb_image, cells, cluster_key="clusters", cluster_filter="1")
    assert ax.get_title() == "GeneA — clusters, Clust. 1"
    fills = [c for c in ax.collections if c.get_facecolor().size and len(c.get_paths()) == 2]
    assert fills  # only the two polygons of cluster 1 are drawn


def test_bin_level_data_refused(polygons_gdf, rgb_image, cells):
    bins = anndata.concat([cells, cells])
    bins.obs_names_make_unique()
    with pytest.raises(ValueError, match="aggregate_counts_by_polygon"):
        _plot(polygons_gdf, rgb_image, bins)


def test_list_global_scaling_and_pairs(in_tmp_dir, polygons_gdf, rgb_image, cells, monkeypatch):
    calls = []
    original = sst.plots.plot_gene_overlay

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(sst.plots, "plot_gene_overlay", spy)
    regions = [("left", (0, 0, 70, 70)), ("right", (140, 140, 200, 200))]
    paths = sst.plot_gene_overlays_for_list(
        polygons_gdf, rgb_image, cells, ["GeneA", ("GeneA", "GeneB")], regions,
        cluster_key="clusters", cluster_filter=["0", "1"], figsize=(3, 3),
    )  # fmt: skip
    assert [p.name for p in paths] == [
        "gene_overlay_left_GeneA_Clust_0-1.jpg",
        "gene_overlay_right_GeneA_Clust_0-1.jpg",
        "gene_overlay_left_GeneA+GeneB_Clust_0-1.jpg",
        "gene_overlay_right_GeneA+GeneB_Clust_0-1.jpg",
    ]
    assert all(p.is_file() for p in paths)
    # Same colour range for a gene in every region (global scaling: 0..max over all cells)
    assert {(c["vmin"], c["vmax"]) for c in calls} == {(0.0, 2.0)}
    assert calls[2]["second_gene"] == "GeneB" and (
        calls[2]["second_vmin"],
        calls[2]["second_vmax"],
    ) == (0.0, 2.0)
    assert plt.get_fignums() == []  # every figure closed after saving
