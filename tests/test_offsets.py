import json

import pytest

from spatial_sc_tools.crops import (
    _crop_filename,
    _get_coord_offset_from_filename,
    _get_crop_offset,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("slide_cropped (1200 x 3400).tif", (1200, 3400)),
        ("slide_cropped (1200x3400).tif", (1200, 3400)),  # without spaces
        ("dir/slide (1) _cropped (5 x 7).tiff", (5, 7)),  # last match wins
        ("slide.tif", None),
    ],
)
def test_offset_from_filename(name, expected):
    assert _get_coord_offset_from_filename(name) == expected


def test_filename_scheme_round_trip():
    assert _get_coord_offset_from_filename(_crop_filename("slide", 12, 34, ".tif")) == (12, 34)


def _write_manifest(folder, filename, x, y):
    folder.mkdir(exist_ok=True)
    record = {"filename": filename, "crop_x": x, "crop_y": y}
    (folder / "slide_crops_metadata.json").write_text(json.dumps([record]))


def test_offset_from_manifest_takes_priority(tmp_path, recwarn):
    # The manifest value deliberately differs from the file name value.
    _write_manifest(tmp_path, "slide_cropped (1 x 2).tif", 100, 200)
    assert _get_crop_offset("slide_cropped (1 x 2).tif", tmp_path) == (100, 200)
    assert _get_crop_offset("slide_cropped (1 x 2)", tmp_path) == (100, 200)  # .tif optional
    assert len(recwarn) == 0


def test_falls_back_to_filename_without_manifest(tmp_path):
    with pytest.warns(UserWarning, match="from the file name"):
        assert _get_crop_offset("slide_cropped (1 x 2).tif", tmp_path) == (1, 2)


def test_falls_back_to_filename_when_not_in_manifest(tmp_path):
    _write_manifest(tmp_path, "other.tif", 100, 200)
    with pytest.warns(UserWarning, match="not listed"):
        assert _get_crop_offset("slide_cropped (1 x 2).tif", tmp_path) == (1, 2)


def test_falls_back_to_zero(tmp_path):
    with pytest.warns(UserWarning, match=r"offset set to \(0, 0\)"):
        assert _get_crop_offset("slide.tif", tmp_path) == (0, 0)
