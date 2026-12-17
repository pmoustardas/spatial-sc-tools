"""CosMx: one FOV as the image; transcripts, cell segmentation, bins, cells."""

import shutil
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Point, box
from synthetic import COSMX_CELLS, COSMX_FOV_POSITIONS, COSMX_SIZE, write_cosmx_export

import spatial_sc_tools as sst

WIDTH, HEIGHT = COSMX_SIZE


@pytest.fixture
def export(tmp_path):
    """The synthetic export in <project>/cosmx; returns the FOV 1 transcripts as written."""
    return write_cosmx_export(tmp_path / "cosmx")


def _read(fov=1, **kwargs):
    return sst.read_cosmx_fov(fov, pixel_size_um=0.18, source_subdir="cosmx", **kwargs)


def test_transcripts_in_image_coordinates(export, caplog):
    fov = _read()
    assert "y_direction='down'" in caplog.text  # the y flip is reported
    t = fov.transcripts
    np.testing.assert_allclose(t["x"], export["x_img"])
    np.testing.assert_allclose(t["y"], export["y_img"])
    assert (fov.width, fov.height) == COSMX_SIZE
    assert fov.position_px == COSMX_FOV_POSITIONS[1]
    assert set(fov.images) == {"CellLabels", "CellComposite"}
    assert fov.images["CellComposite"].name == "CellComposite_F001.jpg"
    # Control probes are kept, and marked
    assert set(t.loc[t["gene"] == "NegPrb1", "feature_type"]) == {"Negative Control Probe"}
    assert set(t.loc[t["gene"] == "GeneA", "feature_type"]) == {"Gene Expression"}
    # Global coordinates are kept as they are
    np.testing.assert_allclose(t["x_global_px"], export["x_global_px"])


def test_parquet_cache_and_second_fov(tmp_path, export):
    first = _read(1)
    assert (tmp_path / "CosMx cache").is_dir()  # in the project, not the source folder
    assert not (tmp_path / "cosmx" / "CosMx cache").exists()
    second = _read(2)  # from the cache
    assert len(second.transcripts) == len(first.transcripts)
    assert second.position_px == COSMX_FOV_POSITIONS[2]


def test_cells_from_the_label_mask(export):
    fov = _read()
    assert [name for name, _ in fov.cells] == ["c_1_1", "c_1_2"]
    for (_, outline), (rows, cols) in zip(fov.cells, COSMX_CELLS.values(), strict=True):
        assert outline.area == pytest.approx(
            (rows.stop - rows.start) * (cols.stop - cols.start), rel=0.01
        )
        assert outline.within(
            box(cols.start - 0.01, rows.start - 0.01, cols.stop + 0.01, rows.stop + 0.01)
        )
    assert list(fov.cell_metadata.index) == ["c_1_1", "c_1_2"]
    # Every transcript of a cell lies in its traced outline
    t = fov.transcripts
    outlines = dict(fov.cells)
    for cell in (1, 2):
        inside = t[t["cell_ID"] == cell]
        assert all(
            outlines[f"c_1_{cell}"].contains(Point(x, y))
            for x, y in zip(inside.x, inside.y, strict=True)
        )


def test_y_direction_up_keeps_cosmx_coordinates(export):
    fov = _read(y_direction="up")
    np.testing.assert_allclose(fov.transcripts["y"], export["y_local_px"])
    # cells flipped the same way: still around their transcripts
    outlines = dict(fov.cells)
    t = fov.transcripts[fov.transcripts["cell_ID"] == 1]
    assert all(outlines["c_1_1"].contains(Point(x, y)) for x, y in zip(t.x, t.y, strict=True))
    with pytest.raises(ValueError, match="y_direction"):
        _read(y_direction="sideways")


def test_to_global(export):
    fov = _read()
    (_, cell), *_ = fov.to_global(fov.cells)
    rows, cols = COSMX_CELLS[1]
    x0, y0 = COSMX_FOV_POSITIONS[1]
    # image x -> local x - 0.5; image y -> height + 0.5 - local y
    minx, miny, maxx, maxy = cell.bounds
    assert minx == pytest.approx(x0 + cols.start - 0.5)
    assert maxy == pytest.approx(y0 + HEIGHT + 0.5 - rows.start)


def test_aggregate_transcripts_by_polygon(export):
    fov = _read()
    gdf = sst.polygons_to_geodataframe(fov.cells)
    cells = sst.aggregate_transcripts_by_polygon(fov.transcripts, gdf)
    assert cells.obs["name"].tolist() == ["c_1_1", "c_1_2"]
    expected = (
        export[export["cell_ID"] > 0].groupby(["cell_ID", "target"]).size().unstack(fill_value=0)
    )
    got = cells.to_df()[expected.columns]
    np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())
    assert cells.var.loc["NegPrb1", "feature_types"] == "Negative Control Probe"


def test_transcripts_in_overlapping_polygons(export):
    fov = _read()
    gdf = sst.polygons_to_geodataframe([("a", box(10, 10, 30, 30)), ("b", box(20, 10, 30, 30))])
    in_both = int(((fov.transcripts.x > 20) & (fov.transcripts.x < 30) & (fov.transcripts.y < 30)
                   & (fov.transcripts.y > 10)).sum())  # fmt: skip
    keep = sst.assign_transcripts_to_polygons(fov.transcripts, gdf)
    every = sst.assign_transcripts_to_polygons(fov.transcripts, gdf, remove_overlaps=False)
    drop = sst.assign_transcripts_to_polygons(fov.transcripts, gdf, keep_one_overlap=False)
    assert len(every) == len(keep) + in_both and len(drop) == len(keep) - in_both


def test_bins_feed_the_visium_functions(export):
    fov = _read()
    bins = sst.bin_transcripts(fov.transcripts, pixel_size_um=fov.pixel_size_um, bin_size_um=1.8)
    # 1.8 µm at 0.18 µm/px: bins of 10 px
    assert bins.X.sum() == len(fov.transcripts)
    assert set(bins.obs["pxl_col_in_fullres"] % 10) == {5.0}  # bin centres
    assert bins.obs_names[0].startswith("s_1p8um_")
    gdf = sst.polygons_to_geodataframe(fov.cells)
    assigned, joined, overlapping = sst.assign_bins_to_polygons(gdf, bins=bins)
    assert set(assigned.obs["name"]) == {"c_1_1", "c_1_2"}
    sst.plot_barcode_overlay("t", gdf, np.zeros((HEIGHT, WIDTH, 3), np.uint8), overlapping, joined,
                             figsize=(3, 3))  # fmt: skip


def test_missing_files_and_other_names(tmp_path, export):
    folder = tmp_path / "cosmx"
    (folder / "Sample_tx_file.csv").rename(folder / "transcripts.csv")
    with pytest.raises(FileNotFoundError, match="files="):
        _read()
    fov = _read(files={"transcripts": "transcripts.csv"})
    assert len(fov.transcripts) == len(export)
    with pytest.raises(ValueError, match="image_size_px"):
        sst.read_cosmx_fov(3, pixel_size_um=0.18, source_subdir="cosmx",
                           files={"transcripts": "transcripts.csv"})  # fmt: skip


def test_plot_transcripts(tmp_path, export):
    import matplotlib.pyplot as plt

    fov = _read()
    gdf = sst.polygons_to_geodataframe(fov.cells)
    image = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    sst.plot_transcripts("t", gdf, image, fov.transcripts, figsize=(3, 3))
    ax = plt.gcf().axes[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    n_in = int((fov.transcripts["cell_ID"] > 0).sum())
    assert labels == [
        f"outside polygons ({len(fov.transcripts) - n_in})",
        f"inside polygons ({n_in})",
    ]

    bbox = sst.zoom_bbox((0, 0, WIDTH, HEIGHT), 2)
    sst.plot_transcripts("t", gdf, image, fov.transcripts, bbox=bbox, genes=["GeneA", "GeneB"],
                         output_name="tx.png")  # fmt: skip
    assert (tmp_path / "Transcript plots" / "tx.png").is_file()


def test_cell_holes_and_simplified_cells(tmp_path):
    import shapely
    import tifffile

    folder = tmp_path / "cosmx"
    write_cosmx_export(folder)
    # cell 3 inside a hole of cell 2
    labels = tifffile.imread(folder / "CellLabels" / "CellLabels_F001.tif")
    labels[38:42, 50:55] = 3
    tifffile.imwrite(folder / "CellLabels" / "CellLabels_F001.tif", labels)
    fov = _read()
    cells = dict(fov.cells)
    assert len(cells["c_1_2"].interiors) == 1  # the hole is kept
    assert cells["c_1_2"].intersection(cells["c_1_3"]).area == 0
    assert shapely.coverage_is_valid([p for _, p in fov.cells])
    simple = _read(cell_simplify_px=1.0)
    assert shapely.coverage_is_valid([p for _, p in simple.cells])


def test_atomx_format_reads_the_same(tmp_path, export):
    """AtoMx SIP exports (synthetic, as NanoString describes them) give the same result."""
    from synthetic import to_atomx_format

    legacy = _read()
    legacy_cells = sst.aggregate_transcripts_by_polygon(
        legacy.transcripts, sst.polygons_to_geodataframe(legacy.cells)
    )
    to_atomx_format(tmp_path / "cosmx")
    shutil.rmtree(tmp_path / "CosMx cache")
    atomx = _read()
    t = atomx.transcripts
    np.testing.assert_allclose(t["x"], export["x_img"])
    np.testing.assert_allclose(t["y"], export["y_img"])
    assert atomx.position_px == COSMX_FOV_POSITIONS[1]
    assert set(t.loc[t["gene"] == "Negative1", "feature_type"]) == {"Negative Control Probe"}
    assert set(t["CellComp"]) == {"Nuclear", "None"}
    assert list(atomx.cell_metadata.index) == ["c_1_1", "c_1_2"]
    assert "cell_id" in atomx.cell_metadata.columns
    cells = sst.aggregate_transcripts_by_polygon(t, sst.polygons_to_geodataframe(atomx.cells))
    genes = ["GeneA", "GeneB", "GeneC"]
    np.testing.assert_array_equal(
        np.asarray(cells[:, genes].X.todense()), np.asarray(legacy_cells[:, genes].X.todense())
    )


def test_fov_size_of_multichannel_images(tmp_path):
    """The FOV size from a channels-first image, in one page or one page per channel."""
    import tifffile

    from spatial_sc_tools.spatial_join import _image_size

    data = np.zeros((5, 30, 40), np.uint16)
    tifffile.imwrite(tmp_path / "pages.tif", data)
    tifffile.imwrite(
        tmp_path / "planar.tif", data, photometric="minisblack", planarconfig="separate"
    )
    tifffile.imwrite(tmp_path / "rgb.tif", np.zeros((30, 40, 3), np.uint8), photometric="rgb")
    tifffile.imwrite(tmp_path / "labels.tif", np.zeros((30, 40), np.uint16))
    for name in ("pages.tif", "planar.tif", "rgb.tif", "labels.tif"):
        assert _image_size(tmp_path / name) == (40, 30), name


def test_interrupted_cache_conversion_is_redone(tmp_path, export, monkeypatch):
    """A conversion stopped halfway (eg the kernel interrupted) leaves no partial cache taken
    for complete: it is written under another name and renamed when complete."""
    import pyarrow.dataset as ds

    write_dataset = ds.write_dataset

    def interrupted(data, base_dir, **kwargs):  # writes part of the cache, then stops
        (Path(base_dir) / "fov=1").mkdir(parents=True)
        (Path(base_dir) / "fov=1" / "part-0.parquet").write_bytes(b"not finished")
        raise KeyboardInterrupt

    monkeypatch.setattr(ds, "write_dataset", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _read(1)
    cache = tmp_path / "CosMx cache"
    assert not (cache / "Sample_tx_file").exists()  # not taken for the cache
    assert (cache / "Sample_tx_file.incomplete").is_dir()

    monkeypatch.setattr(ds, "write_dataset", write_dataset)
    fov = _read(1)  # converted again, completely
    assert len(fov.transcripts) == len(export)
    assert (cache / "Sample_tx_file").is_dir()
    assert not (cache / "Sample_tx_file.incomplete").exists()


def test_cache_folder_can_be_named(tmp_path, export):
    _read(cache_subdir="my cache")
    assert (tmp_path / "my cache").is_dir()
    assert not (tmp_path / "CosMx cache").exists()


def test_source_folder_of_its_own(tmp_path, export):
    """The export must be in its own folder; the project directory itself is refused."""
    import spatial_sc_tools as sst

    sst.set_project_dir(tmp_path / "cosmx")  # the export folder as the project directory
    with pytest.raises(ValueError, match="folder of its own"):
        sst.read_cosmx_fov(1, pixel_size_um=0.18, source_subdir="")
    sst.set_project_dir(tmp_path)
    with pytest.raises(FileNotFoundError, match="source folder not found"):
        sst.read_cosmx_fov(1, pixel_size_um=0.18)  # default "CosMx source" does not exist


def test_output_folders_in_the_source_are_not_fov_images(tmp_path, export, caplog):
    """Failsafe: images in folders named like the package's outputs are skipped."""
    import tifffile

    for name in (sst.CROPS_SUBDIR, "Exports/pkg"):
        (tmp_path / "cosmx" / name).mkdir(parents=True)
        tifffile.imwrite(tmp_path / "cosmx" / name / "x_F001_crop.tif", np.zeros((5, 5), np.uint8))
    fov = _read()
    assert set(fov.images) == {"CellLabels", "CellComposite"}
    assert "Not used as FOV images" in caplog.text


# The cache records the file it was made from; it is rebuilt when that does not match
# (not by the file name only).


def test_cache_records_its_source_and_is_reused(tmp_path, export, caplog):
    import json

    _read(1)
    record = json.loads((tmp_path / "CosMx cache" / "Sample_tx_file" / "_source.json").read_text())
    assert record["source"] == "cosmx/Sample_tx_file.csv"
    assert record["size"] == (tmp_path / "cosmx" / "Sample_tx_file.csv").stat().st_size
    caplog.clear()
    with caplog.at_level("INFO", logger="spatial_sc_tools"):
        fov = _read(1)  # the same file: the cache is used
    assert "Converting" not in caplog.text and "rebuilt" not in caplog.text
    assert len(fov.transcripts) == len(export)


def test_cache_rebuilt_when_the_transcript_file_changed(tmp_path, export, caplog):
    import pandas as pd

    _read(1)
    csv = tmp_path / "cosmx" / "Sample_tx_file.csv"
    table = pd.read_csv(csv)
    fewer = table[~((table["fov"] == 1) & (table.index % 2 == 0))]  # eg a corrected export
    fewer.to_csv(csv, index=False)
    with caplog.at_level("INFO", logger="spatial_sc_tools"):
        fov = _read(1)
    assert "is rebuilt: the transcript file differs" in caplog.text
    assert len(fov.transcripts) == int((fewer["fov"] == 1).sum()) < len(export)


def test_cache_without_a_record_is_rebuilt(tmp_path, export, caplog):
    _read(1)
    (tmp_path / "CosMx cache" / "Sample_tx_file" / "_source.json").unlink()
    with caplog.at_level("INFO", logger="spatial_sc_tools"):
        fov = _read(1)
    assert "no record of the file it was made from" in caplog.text
    assert (tmp_path / "CosMx cache" / "Sample_tx_file" / "_source.json").is_file()
    assert len(fov.transcripts) == len(export)
