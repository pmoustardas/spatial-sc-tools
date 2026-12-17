"""The project directory: where inputs are looked for and outputs saved (set_project_dir)."""

import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.crops import _save_crops, remove_crops
from spatial_sc_tools.widgets import _bbox_widget


def test_default_is_the_notebook_folder_or_its_parent_for_notebooks(tmp_path, monkeypatch):
    sst.set_project_dir(None)  # back to the default
    monkeypatch.chdir(tmp_path)
    assert sst.get_project_dir() == tmp_path
    notebooks = tmp_path / "notebooks"
    notebooks.mkdir()
    monkeypatch.chdir(notebooks)
    assert sst.get_project_dir() == tmp_path  # one level up from "notebooks"


def test_set_project_dir(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    monkeypatch.chdir(tmp_path)
    assert sst.set_project_dir("data") == tmp_path / "data"  # relative to the notebook
    assert sst.get_project_dir() == tmp_path / "data"
    assert sst.project_path("Exports", "x.h5ad") == tmp_path / "data/Exports/x.h5ad"
    assert sst.project_path("/abs/x.h5ad").as_posix() == "/abs/x.h5ad"  # used as given
    with pytest.raises(FileNotFoundError, match="nope"):
        sst.set_project_dir("nope")


def test_relative_inputs_are_found_in_the_project_dir(tmp_path, rgb_image, polygons_gdf):
    data = tmp_path / "project"
    (data / "images").mkdir(parents=True)
    tifffile.imwrite(data / "images/slide.tif", rgb_image, photometric="rgb")
    sst.set_project_dir(data)
    assert sst.open_image("images/slide.tif").shape == (200, 200, 3)
    sst.plot_overlay_filtered("t", polygons_gdf, "images/slide.tif", output_name="o.png")
    assert (data / "Overlay plots/o.png").is_file()


def test_visium_files_in_a_subdir(tmp_path, visium_dir, polygons_gdf):
    assert visium_dir.parent == tmp_path  # the project directory in the tests
    bins, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir.name)
    assert bins.n_obs > 0


def test_export_to_10x_subdir(tmp_path, visium_dir, polygons_gdf):
    bins, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    files = sst.export_to_10x(cells, "sample")
    assert {f.parent for f in files} == {tmp_path / "Exports" / "sample"}
    files = sst.export_to_10x(cells, "sample", subdir="shared")
    assert {f.parent for f in files} == {tmp_path / "shared" / "sample"}


def test_gene_overlays_and_grid_subdir(tmp_path, visium_dir, polygons_gdf, rgb_image):
    bins, _, _ = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    cells.obs["clusters"] = pd.Categorical(["0", "1", "0"])
    paths = sst.plot_gene_overlays_for_list(
        polygons_gdf, rgb_image, cells, ["Gene0"], [("r", (0, 0, 100, 100))],
        subdir="genes", figsize=(3, 3),
    )  # fmt: skip
    assert paths == [tmp_path / "genes" / "gene_overlay_r_Gene0_Clust_all.jpg"]
    assert paths[0].is_file()
    sst.build_gene_grid(paths, output_name="grid.png", subdir="genes")
    assert (tmp_path / "genes/grid.png").is_file()


def test_one_crops_subdir_shared_by_slicer_and_readers(tmp_path, rgb_image):
    _save_crops(rgb_image, [(10, 60, 20, 80)], "my crops", "slide.tif", "test")
    crop = "slide_cropped (20 x 10).tif"
    assert (tmp_path / "my crops" / crop).is_file()
    assert sst.to_original_coordinates([], crop, crops_subdir="my crops")[1:] == (20, 10)
    path = sst.polygons_to_imagej_rois(
        [("a", box(30, 20, 40, 30))], "r.zip", offset_rois_to_crop=crop, crops_subdir="my crops"
    )
    assert sst.load_polys_from_roi(path.name)[0][1].bounds == (10, 10, 20, 20)
    # draw_bboxes shows the images in the crops folder by default and finds their offsets
    result = _bbox_widget(None, crop, "single", 500, (3, 3), crops_subdir="my crops", min_box_px=10)
    assert result.widget is not None and result.mode == "single"

    manifest = "slide_crops_metadata.json"
    records = json.loads((tmp_path / "my crops" / manifest).read_text())
    remove_crops(records, manifest, [1], crops_subdir="my crops")
    assert not (tmp_path / "my crops" / crop).exists()
    assert [r["filename"] for r in json.loads((tmp_path / "my crops" / manifest).read_text())] == [
        "slide.tif"
    ]


def test_slicer_reads_relative_image_and_saves_in_project(tmp_path, rgb_image):
    from spatial_sc_tools.widgets import _ImageSlicer

    (tmp_path / "raw").mkdir()
    tifffile.imwrite(tmp_path / "raw/slide.tif", rgb_image, photometric="rgb")
    slicer = _ImageSlicer("raw/slide.tif")
    slicer.mode.value = "Slice"  # crops from the grid (replaced below)
    slicer._grid_boxes = lambda: [(0, 50, 0, 50)]
    slicer._on_save_clicked(None)
    # In the project's crops folder, not next to the image
    assert (tmp_path / sst.CROPS_SUBDIR / "slide_cropped (0 x 0).tif").is_file()
    assert np.asarray(sst.open_image(f"{sst.CROPS_SUBDIR}/slide_cropped (0 x 0).tif")).shape == (
        50,
        50,
        3,
    )


def test_every_folder_argument_has_a_default():
    """Every folder argument of a public function has a default folder name (a string), so
    a notebook can leave it out, or pass another name."""
    import inspect

    found = {}
    for name in sst.__all__:
        function = getattr(sst, name)
        if not callable(function) or isinstance(function, type):
            continue
        for p in inspect.signature(function).parameters.values():
            if p.name.endswith("subdir"):
                found[f"{name}({p.name})"] = p.default
    assert len(found) >= 25
    not_str = {k: v for k, v in found.items() if not isinstance(v, str)}
    assert not_str == {"draw_bboxes(image_subdir)": None}  # None: the crops folder


def test_every_saver_writes_into_the_folder_given(tmp_path, visium_dir, polygons_gdf, rgb_image):
    """Each function that saves files, called with another folder name, saves there."""
    bins, joined, overlapping = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    cells.obs["clusters"] = pd.Categorical(["0", "1", "0"])
    transcripts = pd.DataFrame({"x": [10.0, 70.0], "y": [10.0, 70.0], "gene": ["A", "B"]})
    small = {"figsize": (3, 3)}
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, output_name="o.png", subdir="my o")
    sst.plot_barcode_overlay(
        "t", polygons_gdf, rgb_image, overlapping, joined, output_name="b.png", subdir="my b",
        **small,
    )  # fmt: skip
    sst.plot_by_obs("t", polygons_gdf, rgb_image, cells, output_name="c.png", subdir="my c")
    sst.plot_gene_overlay(
        polygons_gdf, rgb_image, cells, "Gene0", output_name="g.png", subdir="my g", **small
    )
    sst.plot_transcripts(
        "t", polygons_gdf, rgb_image, transcripts, output_name="t.png", subdir="my t", **small
    )
    sst.save_polys_to_geojson([("a", box(0, 0, 5, 5))], "p.geojson", subdir="my p")
    assert sst.load_polys_from_geojson("p.geojson", subdir="my p")[0][0] == "a"
    sst.export_for_repository(cells, polygons_gdf, rgb_image, "pkg", subdir="my r")
    sst.make_composite_image(rgb_image, output_name="comp.tif", crops_subdir="my images")
    for path in [
        "my o/o.png",
        "my b/b.png",
        "my c/c.png",
        "my g/g.png",
        "my t/t.png",
        "my p/p.geojson",
        "my r/pkg",
        "my images/comp.tif",
        "my images/comp_crops_metadata.json",
    ]:
        assert (tmp_path / path).exists(), path
    # ... and nothing went into a default folder
    for default in ["Overlay plots", "Bin overlays", "Cluster overlays",
                    "Gene overlays", "Transcript plots", "Polygon files", "Exports",
                    sst.CROPS_SUBDIR]:  # fmt: skip
        assert not (tmp_path / default).exists(), default
