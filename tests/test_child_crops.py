"""Crops of crops (and of composites): positions in the original image, recorded with the
original's crops."""

import json
import warnings

import numpy as np
import pytest
import tifffile
from conftest import status_text
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.crops import _save_crops

CROPS = sst.CROPS_SUBDIR


@pytest.fixture
def slide(tmp_path):
    """A 400 x 600 RGB slide with a distinct value at every pixel position."""
    y, x = np.mgrid[0:400, 0:600]
    img = np.stack([x % 256, y % 256, (x // 256) * 16 + y // 256], axis=-1).astype(np.uint8)
    tifffile.imwrite(tmp_path / "slide.tif", img, photometric="rgb")
    return img


def _crop(image_name, top, bottom, left, right):
    """Crop an image (the slide in the project directory, or a crop in the crops folder), as
    the slicer does."""
    source = sst.project_path(CROPS, image_name)
    if not source.is_file():
        source = sst.project_path(image_name)
    saved, manifest = _save_crops(
        sst.open_image(source), [(top, bottom, left, right)], CROPS, source.name, "manual_box"
    )
    return saved[0], manifest


def _records():
    folder = sst.project_path(CROPS)
    return {m.name: json.loads(m.read_text()) for m in sorted(folder.glob("*_crops_metadata.json"))}


def test_crop_of_a_crop_is_placed_in_the_original(slide):
    parent, _ = _crop("slide.tif", 100, 300, 200, 500)  # offset (200, 100)
    child, manifest = _crop(parent.name, 50, 150, 30, 130)  # (30, 50) within the parent
    assert child.name == "slide_cropped (230 x 150).tif"  # named like a direct crop of the slide
    assert sst.find_crop_offset(child.name) == ((230, 150), "manifest")
    assert sst.find_crop_offset(parent.name) == ((200, 100), "manifest")
    # the pixels: the child's corner is the slide's pixel at (230, 150)
    np.testing.assert_array_equal(tifffile.imread(child)[0, 0], slide[150, 230])
    # one manifest (the original's); the parent got no "original" entry
    records = _records()
    assert list(records) == ["slide_crops_metadata.json"] and manifest.name in records
    (entry,) = [r for r in records[manifest.name] if r["filename"] == child.name]
    assert entry["file_origin"] == "slide.tif"
    assert (entry["parent"], entry["parent_x"], entry["parent_y"]) == (parent.name, 30, 50)
    originals = [r["filename"] for r in records[manifest.name] if r["crop_mode"] == "original"]
    assert originals == ["slide.tif"]


def test_crop_of_a_crop_of_a_crop(slide):
    parent, _ = _crop("slide.tif", 100, 300, 200, 500)
    child, _ = _crop(parent.name, 50, 150, 30, 130)
    grandchild, _ = _crop(child.name, 10, 60, 5, 55)
    assert grandchild.name == "slide_cropped (235 x 160).tif"  # no compound names
    assert sst.find_crop_offset(grandchild.name) == ((235, 160), "manifest")
    np.testing.assert_array_equal(tifffile.imread(grandchild)[0, 0], slide[160, 235])


def test_rois_on_a_child_crop_translate_to_the_original(slide):
    parent, _ = _crop("slide.tif", 100, 300, 200, 500)
    child, _ = _crop(parent.name, 50, 150, 30, 130)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # found in the manifest: no warning
        moved, x_off, y_off = sst.to_original_coordinates([("a", box(0, 0, 10, 10))], child.name)
    assert (x_off, y_off) == (230, 150)
    assert moved[0][1].bounds == (230, 150, 240, 160)


def test_child_crops_shown_and_deleted_with_the_original(slide):
    parent, _ = _crop("slide.tif", 100, 300, 200, 500)
    child, _ = _crop(parent.name, 50, 150, 30, 130)
    table = sst.plot_crop_locations("slide.tif")
    assert list(table["filename"]) == [parent.name, child.name]
    assert tuple(table.iloc[1][["crop_x", "crop_y", "crop_width", "crop_height"]]) == (
        230, 150, 100, 100,
    )  # fmt: skip
    sst.delete_crops("slide.tif", [2])
    assert not child.exists() and parent.exists()


def test_crop_of_a_composite_of_a_crop(slide):
    """A composite has its source's offset; its crops add theirs."""
    parent, _ = _crop("slide.tif", 100, 300, 200, 500)
    composite = sst.make_composite_image(
        sst.project_path(CROPS, parent.name), channels=[0], output_name="composite.tif"
    )
    assert sst.find_crop_offset(composite.name) == ((200, 100), "manifest")
    child, _ = _crop(composite.name, 50, 150, 30, 130)
    assert child.name == "composite_cropped (230 x 150).tif"
    assert sst.find_crop_offset(child.name) == ((230, 150), "manifest")


def test_crops_of_an_original_unchanged(slide):
    """No parent: names, positions and records of a direct crop (no parent keys; a pixel
    sample)."""
    crop, manifest = _crop("slide.tif", 100, 300, 200, 500)
    assert crop.name == "slide_cropped (200 x 100).tif"
    records = json.loads(manifest.read_text())
    assert [r["crop_mode"] for r in records] == ["original", "manual_box"]
    assert set(records[1]) == {
        "date", "filename", "file_origin", "crop_x", "crop_y", "crop_width", "crop_height",
        "crop_mode",
        "pixel_sample",
    }  # fmt: skip


def test_slicer_says_the_image_is_a_crop(slide):
    from spatial_sc_tools.widgets import _ImageSlicer

    parent, _ = _crop("slide.tif", 100, 300, 200, 500)
    slicer = _ImageSlicer(sst.project_path(CROPS, parent.name))
    slicer.mode.value = "Slice"
    slicer._grid_boxes = lambda: [(50, 150, 30, 130)]
    slicer._on_save_clicked(None)
    printed = status_text(slicer.status)
    assert "A cropped image has been loaded instead of an original" in printed
    assert "relative to its original image, not the crop itself." in printed
    assert "Original image: slide.tif" in printed
    assert "This crop sits at (200, 100) in relation to it." in printed
    assert sst.find_crop_offset("slide_cropped (230 x 150).tif") == ((230, 150), "manifest")


def _old_folder_crop():
    """A crop of the slide at (200, 100), made into another folder ("Tiff crops")."""
    saved, _ = _save_crops(
        sst.open_image(sst.project_path("slide.tif")), [(100, 300, 200, 500)], "Tiff crops",
        "slide.tif", "manual_box",
    )  # fmt: skip
    return saved[0]


def test_crop_of_a_crop_recorded_in_its_own_folder(slide):
    parent = _old_folder_crop()
    with pytest.warns(UserWarning, match="Crops and manifests are in two folders"):
        saved, manifest = _save_crops(
            sst.open_image(parent), [(50, 150, 30, 130)], CROPS, parent.name, "manual_box",
            image_folder="Tiff crops",
        )  # fmt: skip
    assert saved[0].name == "slide_cropped (230 x 150).tif"  # the original is known
    assert sst.find_crop_offset(saved[0].name) == ((230, 150), "manifest")
    np.testing.assert_array_equal(tifffile.imread(saved[0])[0, 0], slide[150, 230])
    # recorded with the slide's crops in crops_subdir; the parent got no "original" entry
    assert manifest.name == "slide_crops_metadata.json"
    assert all(r["filename"] != parent.name for r in json.loads(manifest.read_text()))
    # the parent itself: still its offset (from its name, with a warning)
    with pytest.warns(UserWarning, match="from the file name"):
        assert sst.to_original_coordinates([("a", box(0, 0, 1, 1))], parent.name)[1:] == (200, 100)


def test_crop_of_a_crop_in_no_manifest_uses_the_offset_in_its_name(slide):
    parent = _old_folder_crop()
    sst.project_path("Tiff crops", "slide_crops_metadata.json").unlink()  # no record anywhere
    with pytest.warns(UserWarning, match="has an offset in its name, \\(200, 100\\)"):
        saved, manifest = _save_crops(
            sst.open_image(parent), [(50, 150, 30, 130)], CROPS, parent.name, "manual_box",
            image_folder="Tiff crops",
        )  # fmt: skip
    assert saved[0].name == "slide_cropped (200 x 100)_cropped (230 x 150).tif"
    assert sst.find_crop_offset(saved[0].name) == ((230, 150), "manifest")
    (record,) = json.loads(manifest.read_text())  # no "original" entry for the parent
    assert (record["file_origin"], record["parent"]) == (parent.name, parent.name)
    assert record["parent_offset_from"] == "file name"
    # the parent is not taken for an original afterwards: its offset still from its name
    with pytest.warns(UserWarning, match="from the file name"):
        assert sst.to_original_coordinates([("a", box(0, 0, 1, 1))], parent.name)[1:] == (200, 100)


def test_original_in_another_folder_no_warning(slide):
    """An image without an offset in its name and without a record is an original."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        saved, manifest = _save_crops(
            sst.open_image(sst.project_path("slide.tif")), [(0, 10, 0, 10)], CROPS,
            "slide.tif", "manual_box", image_folder="",
        )  # fmt: skip
    assert [r["crop_mode"] for r in json.loads(manifest.read_text())] == ["original", "manual_box"]


def test_slicer_on_a_crop_in_another_folder(slide):
    from spatial_sc_tools.widgets import _ImageSlicer

    parent = _old_folder_crop()
    sst.project_path("Tiff crops", "slide_crops_metadata.json").unlink()
    slicer = _ImageSlicer(parent)  # crops_subdir: the default
    slicer.mode.value = "Slice"
    slicer._grid_boxes = lambda: [(50, 150, 30, 130)]
    slicer._on_save_clicked(None)
    printed = status_text(slicer.status)
    assert "This crop sits at (200, 100) in relation to it, according to its file name" in printed
    assert "The loaded image (slide_cropped (200 x 100).tif) has an offset in its name" in printed
    assert "color:#b9770e'>&#9888;" in slicer.status.value  # a warning: amber
    assert sst.find_crop_offset("slide_cropped (200 x 100)_cropped (230 x 150).tif")[0] == (
        230, 150,
    )  # fmt: skip


# Orphan crops: crops whose original is not known, listed and deleted apart.


def _orphan_by_name(slide):
    """A crop of a crop that is in no manifest: placed by the offset in its parent's name."""
    parent = _old_folder_crop()
    sst.project_path("Tiff crops", "slide_crops_metadata.json").unlink()
    with pytest.warns(UserWarning, match="has an offset in its name"):
        saved, _ = _save_crops(
            sst.open_image(parent), [(50, 150, 30, 130)], CROPS, parent.name, "manual_box",
            image_folder="Tiff crops",
        )  # fmt: skip
    return parent, saved[0]


def test_orphan_crop_listed_and_deleted(slide):
    from spatial_sc_tools.crops import _crop_table

    parent, orphan = _orphan_by_name(slide)
    table = sst.list_orphan_crops()
    assert list(table["filename"]) == [orphan.name] and list(table.index) == [1]
    row = table.loc[1]
    assert (row["parent"], row["crop_x"], row["crop_y"]) == (parent.name, 230, 150)
    assert "offset in the name" in row["reason"] and row["file_exists"]
    # not drawn on the parent's picture at positions of the original
    assert _crop_table(parent.name, CROPS).empty
    with pytest.raises(ValueError, match="There are no crops of .* nothing was deleted"):
        sst.delete_crops(parent.name, [1])
    # a dry run first, then deleted
    dry = sst.delete_orphan_crops([1], dry_run=True)
    assert dry.loc[1, "file_deleted"] and dry.loc[1, "records_removed"] == 1 and orphan.is_file()
    done = sst.delete_orphan_crops(orphan.name)
    assert done.loc[1, "records_removed"] == 1 and not orphan.is_file()
    assert sst.list_orphan_crops().empty


def test_orphan_crop_of_a_composite_of_a_crop(slide):
    crop, _ = _crop("slide.tif", 100, 300, 200, 500)
    sst.make_composite_image(crop, output_name="comp.tif")
    child, _ = _crop("comp.tif", 0, 20, 0, 20)
    assert sst.find_crop_offset(child.name) == ((200, 100), "manifest")  # placed right
    table = sst.list_orphan_crops()
    assert list(table["filename"]) == [child.name]
    assert table.loc[1, "reason"] == f"made from {crop.name}, itself a crop or composite"
    sst.delete_orphan_crops([1], delete="record")
    assert sst.list_orphan_crops().empty and child.is_file()
    # the crop and the composite themselves are untouched
    assert sst.find_crop_offset(crop.name) == ((200, 100), "manifest")
    assert sst.find_crop_offset("comp.tif") == ((200, 100), "manifest")


def test_no_orphans_among_ordinary_crops(slide):
    parent, _ = _crop("slide.tif", 100, 300, 200, 500)
    _crop(parent.name, 50, 150, 30, 130)
    assert sst.list_orphan_crops().empty
    with pytest.raises(ValueError, match="There are no orphan crops in .*asked for \\[1\\]"):
        sst.delete_orphan_crops([1])
    with pytest.raises(ValueError, match="Not crops of slide.tif in .*: \\[9\\]. Crops .*1: "):
        sst.delete_crops("slide.tif", [9])  # some crops, not this number: they are listed


def test_crop_of_a_crop_recorded_in_another_folder_is_not_an_orphan(slide):
    """The slicer itself writes a manifest without the original's entry when the crop cut is
    recorded in another folder: its crops are crops of the original, not orphans."""
    from spatial_sc_tools.crops import _crop_table

    parent = _old_folder_crop()  # the slide's original entry is in "Tiff crops"
    with pytest.warns(UserWarning, match="Crops and manifests are in two folders"):
        saved, manifest = _save_crops(
            sst.open_image(parent), [(50, 150, 30, 130)], CROPS, parent.name, "manual_box",
            image_folder="Tiff crops",
        )  # fmt: skip
    assert [r["crop_mode"] for r in json.loads(manifest.read_text())] == ["manual_box"]
    assert sst.list_orphan_crops().empty
    assert list(_crop_table("slide.tif", CROPS)["filename"]) == [saved[0].name]


# The crop <-> original pair: to_original_coordinates and to_crop_coordinates


def test_to_crop_and_back_to_the_original(slide, caplog):
    crop, _ = _crop("slide.tif", 100, 300, 200, 500)  # offset (200, 100), 300 x 200 px
    on_slide = [("in", box(250, 150, 260, 160)), ("out", box(0, 0, 10, 10))]
    with caplog.at_level("INFO", logger="spatial_sc_tools"):
        on_crop, x, y = sst.to_crop_coordinates(on_slide, crop.name)
    assert (x, y) == (200, 100)
    assert on_crop[0][1].bounds == (50, 50, 60, 60)
    assert "Shifted 2 polygons by x=-200, y=-100; 1 of them on the crop (300 x 200 px)" in (
        caplog.text
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the crop's polygons fit: no warning
        back, _, _ = sst.to_original_coordinates(on_crop[:1], crop.name)
    assert back[0][1].equals(on_slide[0][1])


def test_to_crop_coordinates_of_a_geodataframe(slide):
    crop, _ = _crop("slide.tif", 100, 300, 200, 500)
    gdf = sst.polygons_to_geodataframe([("a", box(250, 150, 260, 160))])
    moved, _, _ = sst.to_crop_coordinates(gdf, crop.name)
    assert list(moved.columns) == list(gdf.columns) and moved.geometry[0].bounds == (50, 50, 60, 60)


def test_shift_polygons_list_and_geodataframe():
    polys = [("a", box(0, 0, 1, 1), "field")]
    assert sst.shift_polygons(polys, 5, -2) == [("a", box(5, -2, 6, -1), "field")]
    gdf = sst.polygons_to_geodataframe(polys)
    assert sst.shift_polygons(gdf, 5, -2).geometry[0].equals(box(5, -2, 6, -1))


# Names of crops of crops: named after the nearest image they show the pixels of


def test_crops_of_a_composite_named_after_the_composite(slide):
    """A composite is another image on the same grid: its crops (and theirs) are named after
    it, not after the original, whose own crops would otherwise share their names."""
    sst.make_composite_image(sst.project_path("slide.tif"), output_name="slide_comp.tif")
    of_comp, _ = _crop("slide_comp.tif", 10, 60, 20, 80)
    assert of_comp.name == "slide_comp_cropped (20 x 10).tif"
    of_of_comp, _ = _crop(of_comp.name, 5, 25, 5, 25)
    assert of_of_comp.name == "slide_comp_cropped (25 x 15).tif"
    assert sst.find_crop_offset(of_of_comp.name) == ((25, 15), "manifest")


def test_crop_of_a_crop_with_the_corner_of_a_direct_crop(slide):
    """Same name as a direct crop with the same corner: the newer replaces it, with the usual
    warning when the size differs (as for any two crops with one corner)."""
    parent, _ = _crop("slide.tif", 100, 300, 200, 500)  # (200, 100), 300 x 200
    direct, _ = _crop("slide.tif", 150, 200, 230, 280)  # (230, 150), 50 x 50
    with pytest.warns(UserWarning, match="overwrote an earlier crop"):
        child, manifest = _crop(parent.name, 50, 150, 30, 130)  # (230, 150), 100 x 100
    assert child.name == direct.name == "slide_cropped (230 x 150).tif"
    (entry,) = [r for r in json.loads(manifest.read_text()) if r["filename"] == child.name]
    assert (entry["crop_width"], entry["parent"]) == (100, parent.name)
    assert entry["overwritten"][0]["crop_width"] == 50


def test_slicer_notes_stay_after_switching_modes(slide):
    """The notes (a crop loaded instead of an original; y upwards for display only) are shown,
    in blue, when the slicer opens and again under each mode's message."""
    from spatial_sc_tools.widgets import _ImageSlicer

    parent, _ = _crop("slide.tif", 100, 300, 200, 500)
    slicer = _ImageSlicer(sst.project_path(CROPS, parent.name), y_direction="up")
    for mode in ("Define box", "Slice", "Define box"):
        slicer.mode.value = mode
        text = status_text(slicer.status)
        assert "A cropped image has been loaded instead of an original" in text
        assert "y_direction up is for display only: Crops are always saved" in text
    assert "color:#1f5fa8'>A cropped image" in slicer.status.value  # a note: blue
    plain = _ImageSlicer(sst.project_path("slide.tif"))  # an original, y down: no notes
    assert plain.parent is None and "display only" not in status_text(plain.status)


def test_slicer_warns_at_once_about_two_folders_and_keeps_notes(slide):
    """The two-folder warning is shown when the slicer opens (not only on
    saving), with short folder names; notes and warnings kept in the closing summary."""
    from spatial_sc_tools.widgets import _ImageSlicer

    parent = _old_folder_crop()
    slicer = _ImageSlicer(sst.project_path("Tiff crops", parent.name), y_direction="up")
    opened = status_text(slicer.status)
    q, p = "\u201c", "\u201d"  # the quotes around a folder
    assert (
        f"The loaded image ({parent.name}) is recorded in the crop manifest in {q}Tiff crops/{p}, "
        f"not in the defined crops_subdir {q}{CROPS}/{p}. Crops and manifests are in two folders."
    ) in opened
    assert str(sst.get_project_dir()) not in opened  # no long paths
    slicer.mode.value = "Slice"
    slicer._grid_boxes = lambda: [(50, 150, 30, 130)]
    assert slicer._on_save_clicked(None)
    assert status_text(slicer.status).count("two folders") == 1  # not repeated by the save
    slicer.close_btn.click()
    summary = status_text(slicer.ui.children[0])
    assert "1 crop(s) saved in this session" in summary
    for text in ("Original image: slide.tif", "two folders", "y_direction up is for display"):
        assert text in summary
