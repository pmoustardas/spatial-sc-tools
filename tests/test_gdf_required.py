"""Functions that need the polygons' GeoDataFrame say so when given a polygon list
(a clear error, not an AttributeError)."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

import spatial_sc_tools as sst

POLYGONS = [("a", box(0, 0, 10, 10)), ("b", box(10, 0, 20, 10))]
IMG = np.zeros((30, 30, 3), np.uint8)
CELLS = ad.AnnData(
    np.ones((2, 2)),
    obs=pd.DataFrame(
        {"id": ["Cell_1", "Cell_2"], "clusters": ["0", "1"]}, index=["Cell_1", "Cell_2"]
    ),
    var=pd.DataFrame(index=["G1", "G2"]),
)
TX = pd.DataFrame({"x": [5.0], "y": [5.0], "gene": ["G1"]})

CALLS = {
    "plot_overlay_filtered": lambda p: sst.plot_overlay_filtered("t", p, IMG),
    "plot_barcode_overlay": lambda p: sst.plot_barcode_overlay("t", p, IMG, [], None),
    "plot_transcripts": lambda p: sst.plot_transcripts("t", p, IMG, TX),
    "plot_by_obs": lambda p: sst.plot_by_obs("t", p, IMG, CELLS),
    "plot_gene_overlay": lambda p: sst.plot_gene_overlay(p, IMG, CELLS, "G1"),
    "plot_gene_overlays_for_list": lambda p: sst.plot_gene_overlays_for_list(
        p, IMG, CELLS, ["G1"], [("r", (0, 0, 30, 30))]
    ),
    "make_spatial_anndata": lambda p: sst.make_spatial_anndata(CELLS, p, IMG),
    "export_for_repository": lambda p: sst.export_for_repository(CELLS, p, IMG, "pkg"),
    "assign_transcripts_to_polygons": lambda p: sst.assign_transcripts_to_polygons(TX, p),
    "aggregate_transcripts_by_polygon": lambda p: sst.aggregate_transcripts_by_polygon(TX, p),
    "assign_bins_to_polygons": lambda p: sst.assign_bins_to_polygons(p, "no such folder"),
}


@pytest.mark.parametrize("name", CALLS)
def test_a_polygon_list_is_refused_with_a_clear_message(name):
    with pytest.raises(TypeError, match="must be a GeoDataFrame of polygons .* not a list"):
        CALLS[name](POLYGONS)
