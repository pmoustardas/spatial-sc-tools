"""delete_crops: crops chosen by number (as in plot_crop_locations) or name; file, record, both."""

import json

import pytest

import spatial_sc_tools as sst
from spatial_sc_tools.crops import _crop_table, _save_crops

NAMES = [
    "slide_cropped (20 x 10).tif",
    "slide_cropped (0 x 100).tif",
    "slide_cropped (50 x 50).tif",
]


@pytest.fixture
def crops(tmp_path, rgb_image):
    """Three crops of slide.tif in the default crops folder, plus one of another image."""
    boxes = [(10, 60, 20, 80), (100, 150, 0, 40), (50, 90, 50, 90)]
    _save_crops(rgb_image, boxes, sst.CROPS_SUBDIR, "slide.tif", "test")
    _save_crops(rgb_image, [(0, 10, 0, 10)], sst.CROPS_SUBDIR, "other.tif", "test")
    return tmp_path / sst.CROPS_SUBDIR


def _manifest_names(folder, stem="slide"):
    return [r["filename"] for r in json.loads((folder / f"{stem}_crops_metadata.json").read_text())]


def test_numbers_as_in_the_crop_map(crops):
    assert list(_crop_table("slide.tif", sst.CROPS_SUBDIR)["filename"]) == NAMES
    done = sst.delete_crops("slide.tif", [1, 3])
    assert list(done.index) == [1, 3] and list(done["filename"]) == [NAMES[0], NAMES[2]]
    assert done["file_deleted"].all() and list(done["records_removed"]) == [1, 1]
    assert not (crops / NAMES[0]).exists() and (crops / NAMES[1]).exists()
    assert _manifest_names(crops) == ["slide.tif", NAMES[1]]  # the original entry stays
    assert _manifest_names(crops, "other") == ["other.tif", "other_cropped (0 x 0).tif"]
    # Numbered anew afterwards
    assert list(_crop_table("slide.tif", sst.CROPS_SUBDIR).index) == [1]


def test_by_name_and_mixed(crops):
    done = sst.delete_crops("some/folder/slide.tif", [NAMES[1], 1])  # path: only its name
    assert set(done["filename"]) == {NAMES[0], NAMES[1]}
    assert sst.find_crop_offset(NAMES[2]) == ((50, 50), "manifest")


def test_file_only_and_record_only(crops):
    sst.delete_crops("slide.tif", 1, delete="file")
    assert not (crops / NAMES[0]).exists() and NAMES[0] in _manifest_names(crops)
    sst.delete_crops("slide.tif", NAMES[1], delete="record")
    assert (crops / NAMES[1]).exists() and NAMES[1] not in _manifest_names(crops)
    # The file without a record: its offset now only from its name
    assert sst.find_crop_offset(NAMES[1]) == ((0, 100), "filename")


def test_dry_run_deletes_nothing(crops):
    before = sorted(p.name for p in crops.iterdir())
    manifest = (crops / "slide_crops_metadata.json").read_text()
    done = sst.delete_crops("slide.tif", [1, 2, 3], dry_run=True)
    assert done["file_deleted"].all() and done["records_removed"].sum() == 3
    assert sorted(p.name for p in crops.iterdir()) == before
    assert (crops / "slide_crops_metadata.json").read_text() == manifest


def test_unknown_crops_delete_nothing(crops):
    with pytest.raises(ValueError, match=r"\[7, 'nope.tif'\].*1: slide_cropped \(20 x 10\)"):
        sst.delete_crops("slide.tif", [1, 7, "nope.tif"])
    assert (crops / NAMES[0]).exists()  # nothing deleted
    with pytest.raises(ValueError, match="delete must be"):
        sst.delete_crops("slide.tif", 1, delete="all")


def test_records_of_a_file_saved_again_all_removed(crops, rgb_image):
    # The same crop saved again: the newest record replaces the earlier one in the manifest
    _save_crops(rgb_image, [(10, 60, 20, 80)], sst.CROPS_SUBDIR, "slide.tif", "test")
    assert _manifest_names(crops).count(NAMES[0]) == 1
    done = sst.delete_crops("slide.tif", NAMES[0])
    assert NAMES[0] not in _manifest_names(crops) and done["records_removed"].iloc[0] >= 1
    assert NAMES[0] not in list(_crop_table("slide.tif", sst.CROPS_SUBDIR)["filename"])


def test_deletion_messages_say_what_is_deleted_and_kept():
    """The message names what is deleted and what is kept."""
    import pandas as pd

    from spatial_sc_tools.crops import _deletion_message

    result = pd.DataFrame({"file_deleted": [True], "records_removed": [1]})
    assert _deletion_message("both", True, 1, "orphan crops", result) == (
        "Nothing was deleted (dry_run=True).\nFunction call would delete both files and "
        "manifest records for 1 of the orphan crops - 1 file(s), 1 manifest record(s)."
    )
    assert _deletion_message("both", False, 1, "orphan crops", result) == (
        "Deleted both files and manifest records for 1 of the orphan crops - 1 file(s), "
        "1 manifest record(s)."
    )
    assert _deletion_message("file", True, 1, "crops of a.tif", result).endswith(
        "Function call would delete the files but keep the manifest records for 1 of the "
        "crops of a.tif - 1 file(s)."
    )
    assert _deletion_message("record", False, 1, "crops of a.tif", result) == (
        "Deleted the manifest records but kept the files for 1 of the crops of a.tif - "
        "1 manifest record(s)."
    )
