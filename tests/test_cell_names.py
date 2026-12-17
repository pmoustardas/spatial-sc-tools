"""Cell names (polygon ids) with a tissue name, the tissue and image recorded per cell,
repeated ids refused, transcripts always assigned anew."""

import pandas as pd
import pytest
from shapely.geometry import box
from synthetic import write_cosmx_export

import spatial_sc_tools as sst

POLYGONS = [("a", box(0, 0, 60, 60)), ("b", box(60, 0, 120, 60)), ("c", box(150, 150, 190, 190))]


def test_ids_are_cell_numbers_by_default():
    gdf = sst.polygons_to_geodataframe(POLYGONS)
    assert list(gdf["id"]) == ["Cell_1", "Cell_2", "Cell_3"]
    assert list(gdf.columns) == ["geometry", "id", "name"]  # no tissue or image column


def test_tissue_name_and_source_image():
    gdf = sst.polygons_to_geodataframe(
        POLYGONS, tissue_name="sample_A", source_image="/data/slides/sample A.tif"
    )
    assert list(gdf["id"]) == ["sample_A_Cell_1", "sample_A_Cell_2", "sample_A_Cell_3"]
    assert set(gdf["tissue_name"]) == {"sample_A"}
    assert set(gdf["source_image"]) == {"sample A.tif"}  # the file name only, no folders


@pytest.mark.parametrize("bad", ["", "  ", 201])
def test_tissue_name_must_be_text(bad):
    with pytest.raises(ValueError, match="tissue_name"):
        sst.polygons_to_geodataframe(POLYGONS, tissue_name=bad)


def test_reserved_field_names():
    with pytest.raises(ValueError, match="reserved"):
        sst.polygons_to_geodataframe(
            [("a", box(0, 0, 1, 1), "x")], field_names=["tissue_name"], tissue_name="T"
        )


def test_tissue_and_image_reach_the_cells_visium(visium_dir):
    gdf = sst.polygons_to_geodataframe(POLYGONS, tissue_name="S1", source_image="slide.tif")
    bins, _, _ = sst.assign_bins_to_polygons(gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    assert list(cells.obs_names) == ["S1_Cell_1", "S1_Cell_2", "S1_Cell_3"]
    assert set(cells.obs["tissue_name"]) == {"S1"}
    assert set(cells.obs["source_image"]) == {"slide.tif"}


def test_tissue_and_image_reach_the_cells_cosmx(tmp_path):
    write_cosmx_export(tmp_path / "CosMx source")
    fov = sst.read_cosmx_fov(1, pixel_size_um=0.12, load_cells=False)
    gdf = sst.polygons_to_geodataframe(
        [("cell", box(10, 10, 30, 30))], tissue_name="fov_001", source_image="F001.jpg"
    )
    cells = sst.aggregate_transcripts_by_polygon(fov.transcripts, gdf)
    assert list(cells.obs_names) == ["fov_001_Cell_1"]
    assert cells.obs.loc["fov_001_Cell_1", "tissue_name"] == "fov_001"


def test_repeated_ids_refused(visium_dir, tmp_path):
    gdf = sst.polygons_to_geodataframe(POLYGONS[:2])
    joined = pd.concat(
        [gdf, gdf.translate(150, 150).to_frame("geometry").join(gdf[["id", "name"]])]
    )
    joined = joined.set_geometry("geometry")
    with pytest.raises(ValueError, match="2 polygon id\\(s\\) are used more than once: Cell_1"):
        sst.assign_bins_to_polygons(joined, visium_dir)
    write_cosmx_export(tmp_path / "CosMx source")
    fov = sst.read_cosmx_fov(1, pixel_size_um=0.12, load_cells=False)
    for function in (sst.assign_transcripts_to_polygons, sst.aggregate_transcripts_by_polygon):
        with pytest.raises(ValueError, match="used more than once"):
            function(fov.transcripts, joined)
    # with a tissue name each, tables can be joined
    one = sst.polygons_to_geodataframe(POLYGONS[:2], tissue_name="A")
    two = sst.polygons_to_geodataframe(POLYGONS[2:], tissue_name="B")
    bins, _, _ = sst.assign_bins_to_polygons(pd.concat([one, two]), visium_dir)
    assert sorted(bins.obs["id"].unique()) == ["A_Cell_1", "A_Cell_2", "B_Cell_1"]


def test_transcripts_assigned_anew_not_from_an_old_id_column(tmp_path):
    write_cosmx_export(tmp_path / "CosMx source")
    fov = sst.read_cosmx_fov(1, pixel_size_um=0.12, load_cells=False)
    tx = fov.transcripts
    first = sst.polygons_to_geodataframe([("big", box(0, 0, 100, 100)), ("x", box(0, 0, 1, 1))])
    located = sst.assign_transcripts_to_polygons(tx, first)  # an 'id' column of other polygons
    other = sst.polygons_to_geodataframe([("small", box(10, 10, 30, 30))])
    fresh = sst.aggregate_transcripts_by_polygon(tx, other)
    again = sst.aggregate_transcripts_by_polygon(located, other)
    assert list(again.obs["id"]) == list(fresh.obs["id"]) == ["Cell_1"]
    assert again.obs.loc["Cell_1", "name"] == "small"
    assert again.X.sum() == fresh.X.sum()
