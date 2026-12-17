"""export_to_10x, summarize_anndata, and shift_polygons for GeoDataFrames."""

import gzip

import numpy as np
import pandas as pd
import pytest
import scanpy as sc
from shapely.geometry import box

import spatial_sc_tools as sst


@pytest.fixture
def cells(visium_dir, polygons_gdf):
    bins, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    cells.obs["clusters"] = pd.Categorical(["0", "1", "0"])
    return cells


def test_export_round_trip_with_scanpy(tmp_path, cells):
    files = sst.export_to_10x(cells, tmp_path / "export")
    assert sorted(f.name for f in files) == ["barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"]
    assert sorted(p.name for p in (tmp_path / "export").iterdir()) == sorted(f.name for f in files)

    back = sc.read_10x_mtx(tmp_path / "export")  # the 10x reader
    assert list(back.obs_names) == list(cells.obs_names)
    assert list(back.var_names) == list(cells.var_names)
    np.testing.assert_array_equal(back.X.toarray(), cells.X.toarray())
    with gzip.open(tmp_path / "export" / "matrix.mtx.gz", "rt") as f:
        assert "integer" in f.readline()  # whole numbers written as integers
    with gzip.open(tmp_path / "export" / "features.tsv.gz", "rt") as f:
        gene_id, name, kind = f.readline().rstrip("\n").split("\t")
    assert (gene_id, name, kind) == ("ENSG00000", "Gene0", "Gene Expression")


def test_export_file_variants(tmp_path, cells):
    both = sst.export_to_10x(cells, tmp_path / "both", remove_uncompressed=False)
    assert len(both) == 6 and {f.suffix for f in both} == {".gz", ".mtx", ".tsv"}
    plain = sst.export_to_10x(cells, tmp_path / "plain", gzip_output=False)
    assert sorted(f.name for f in plain) == ["barcodes.tsv", "features.tsv", "matrix.mtx"]
    np.testing.assert_array_equal(
        sc.read_10x_mtx(tmp_path / "plain", compressed=False).X.toarray(), cells.X.toarray()
    )


def test_export_warns_for_normalised_data_and_uses_layer(tmp_path, cells):
    cells.layers["counts"] = cells.X.copy()
    sc.pp.normalize_total(cells)
    sc.pp.log1p(cells)
    with pytest.warns(UserWarning, match="non-integer"):
        sst.export_to_10x(cells, tmp_path / "normalised")
    sst.export_to_10x(cells, tmp_path / "counts", layer="counts")  # no warning
    back = sc.read_10x_mtx(tmp_path / "counts")
    np.testing.assert_array_equal(back.X.toarray(), cells.layers["counts"].toarray())


def test_summarize_anndata(cells, capsys):
    cells.layers["counts"] = cells.X.copy()
    summary = sst.summarize_anndata(cells, "cells")
    assert summary["shape"] == cells.shape and summary["object_name"] == "cells"
    assert summary["X"]["integer_valued"] and summary["X"]["sparse"]
    assert list(summary["layers"]) == ["counts"]
    assert summary["possible_clustering_or_annotation_columns"] == ["clusters"]
    assert summary["categorical_obs"] == {"clusters": ["0", "1"]}
    assert summary["expression_sample"].shape == (3, 6)  # fewer than 8 cells/genes exist
    sst.print_anndata_summary(summary)
    out = capsys.readouterr().out
    assert "Cells: 3" in out and "integer_valued: True" in out


def test_shift_polygons_geodataframe_and_extra_fields(polygons_gdf):
    shifted = sst.shift_polygons(polygons_gdf, -10, -20)
    assert shifted.geometry.iloc[0].equals(box(-10, -20, 50, 40))
    assert polygons_gdf.geometry.iloc[0].equals(box(0, 0, 60, 60))  # input unchanged
    assert list(shifted["id"]) == list(polygons_gdf["id"])
    (moved,) = sst.shift_polygons([("a", box(0, 0, 1, 1), "Epi")], 5, 5)
    assert moved[0] == "a" and moved[2] == "Epi" and moved[1].equals(box(5, 5, 6, 6))


# ---------------------------------------------------------------- repository package


def _package(tmp_path, cells, polygons_gdf, img, **kwargs):
    return sst.export_for_repository(cells, polygons_gdf, img, "pkg", subdir=tmp_path, **kwargs)


def test_repository_package(tmp_path, cells, polygons_gdf, rgb_image):
    import anndata
    import geopandas as gpd
    import tifffile

    gdf = polygons_gdf.copy()
    gdf["name"] = ["roi_a", "roi_b", "roi_c"]
    paths = _package(tmp_path, cells, gdf, rgb_image, description="Sample A, tissue section.")
    assert sorted(p.name for p in (tmp_path / "pkg").iterdir()) == [
        "README.txt", "pkg.h5ad", "pkg_image.tif", "pkg_polygons.parquet",
    ]  # fmt: skip

    adata = anndata.read_h5ad(paths["anndata"])
    shapes = gpd.read_parquet(paths["polygons"])
    image = tifffile.imread(paths["image"])
    # Polygons span (0, 0)-(190, 190) + margin 50, clipped to the 200 x 200 image
    assert list(adata.uns["crop_offset"]) == [0, 0] and image.shape == (200, 200, 3)
    np.testing.assert_array_equal(image, rgb_image)  # lossless, original values
    assert shapes["id"].tolist() == adata.obs["id"].astype(str).tolist()
    assert shapes["name"].tolist() == ["roi_a", "roi_b", "roi_c"]
    assert adata.uns["X_description"] == "Integer raw UMI counts"
    assert [k for k in adata.layers if k is not None] == []  # (recent anndata lists X as None)
    readme = paths["readme"].read_text()
    assert "Sample A, tissue section." in readme and readme == adata.uns["dataset_description"]


def test_repository_package_crop_moves_polygons(tmp_path, cells, polygons_gdf, rgb_image):
    import geopandas as gpd
    import tifffile

    paths = _package(tmp_path, cells[cells.obs["id"] == "ID_3"], polygons_gdf, rgb_image, margin=5)
    shapes = gpd.read_parquet(paths["polygons"])
    image = tifffile.imread(paths["image"])
    # ID_3: box(150, 150, 190, 190); crop (145, 145)-(195, 195)
    assert len(shapes) == 1 and shapes.geometry.iloc[0].bounds == (5, 5, 45, 45)
    np.testing.assert_array_equal(image, rgb_image[145:195, 145:195])
    assert "original coordinates = these + (145, 145)" in paths["readme"].read_text()


def test_repository_package_counts_from_layer_and_checks(tmp_path, cells, polygons_gdf):
    import anndata

    normalised = cells.copy()
    normalised.layers["counts"] = cells.X.copy()
    normalised.X = normalised.X / 3.0
    with pytest.warns(UserWarning, match="non-integer"):
        _package(tmp_path, normalised, polygons_gdf, None)
    paths = _package(tmp_path, normalised, polygons_gdf, None, layer="counts")
    adata = anndata.read_h5ad(paths["anndata"])
    assert abs(adata.X - cells.X).max() == 0
    assert "image" not in paths and "No image is included" in paths["readme"].read_text()
    with pytest.raises(KeyError, match="no polygon"):
        _package(tmp_path, cells, polygons_gdf.iloc[:1], None, layer="counts")


@pytest.mark.filterwarnings("error::FutureWarning")
def test_repository_package_drops_layers_without_anndata_warning(tmp_path, cells, polygons_gdf):
    import anndata

    with_layers = cells.copy()
    with_layers.layers["counts"] = cells.X.copy()
    with_layers.layers["other"] = cells.X.copy()
    paths = _package(tmp_path, with_layers, polygons_gdf, None, layer="counts")
    adata = anndata.read_h5ad(paths["anndata"])
    assert [k for k in adata.layers if k is not None] == []  # layers dropped
    assert abs(adata.X - cells.X).max() == 0  # .X kept: the raw counts
    assert [k for k in with_layers.layers if k is not None] == ["counts", "other"]  # input kept
