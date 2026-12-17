"""Multi-channel images to 8-bit RGB composites: make_composite_image, describe_channels,
and the choose_channels widget (driven off-screen)."""

import numpy as np
import pytest
import tifffile

import spatial_sc_tools as sst
from spatial_sc_tools.images import _channel_axis_of
from spatial_sc_tools.widgets import _channel_widget

H, W = 30, 40


@pytest.fixture
def stack():
    """A 3-channel 16-bit image, channels first: channel c has the value 1000 * (c + 1) in
    a band of rows, 0 elsewhere; channel 2 also has a ramp in the last row."""
    data = np.zeros((3, H, W), np.uint16)
    for c in range(3):
        data[c, 10 * c : 10 * c + 10] = 1000 * (c + 1)
    data[2, -1] = np.linspace(0, 3000, W).astype(np.uint16)
    return data


@pytest.fixture
def stack_file(tmp_path, stack):
    """The stack as a CosMx Morphology2D-like TIFF: one page per channel, no metadata."""
    path = tmp_path / "Morphology2D" / "x_F001.TIF"
    path.parent.mkdir()
    for i, page in enumerate(stack):
        tifffile.imwrite(path, page, append=i > 0, metadata=None)
    return path


def test_channel_axis():
    assert _channel_axis_of((H, W)) is None
    assert _channel_axis_of((H, W, 3)) == 2
    assert _channel_axis_of((5, H, W)) == 0
    assert _channel_axis_of((H, W, 5)) == 2
    assert _channel_axis_of((5, H, W), axes="IYX") == 0
    assert _channel_axis_of((5, H, W), axes="QYX") == 0  # tifffile: pages, no metadata
    assert _channel_axis_of((H, W, 3), axes="YXS") == 2
    assert _channel_axis_of((40, 30, 20), channel_axis=-1) == 2
    with pytest.raises(ValueError, match="Cannot tell the channel axis"):
        _channel_axis_of((40, 30, 20))
    with pytest.raises(ValueError, match="no channel axis"):
        _channel_axis_of((5, H, W), axes="ZYX")
    with pytest.raises(ValueError, match="Unsupported image shape"):
        _channel_axis_of((2, 5, H, W))


def test_composite_values(stack):
    out = sst.make_composite_image(
        stack, channels=[0, 1, 2], colors=["red", "green", (0, 0, 1)],
        limits=[(0, 1000), (0, 4000), (0, 3000)],
    )  # fmt: skip
    assert out.shape == (H, W, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out[5, 5], [255, 0, 0])  # channel 0 at its high limit
    np.testing.assert_array_equal(out[15, 5], [0, 128, 0])  # 2000 of 0..4000 ("green": pure green)
    np.testing.assert_array_equal(out[25, 5], [0, 0, 255])  # 3000 of 0..3000
    # Colours add up, and are clipped at 255
    mixed = sst.make_composite_image(
        stack[:, :10] + 500, channels=[0, 1], colors=["white", "white"],
        limits=[(0, 1500), (0, 1000)],
    )  # fmt: skip
    np.testing.assert_array_equal(mixed[0, 0], [255, 255, 255])


def test_defaults_and_names(stack):
    out = sst.make_composite_image(stack)  # all channels, blue/green/red, percentiles
    assert out[5, 5, 2] == 255 and out[15, 5, 1] == 255 and out[25, 5, 0] == 255
    grey = sst.make_composite_image(stack, channels="b", channel_names=["a", "b", "c"])
    assert (grey[15, 5] == grey[15, 5, 0]).all()  # one channel alone: grey
    with pytest.raises(ValueError, match="No channel named"):
        sst.make_composite_image(stack, channels="x", channel_names=["a", "b", "c"])
    with pytest.raises(ValueError, match="2 colours for 3 channels"):
        sst.make_composite_image(stack, colors=["red", "blue"])
    with pytest.raises(ValueError, match="chosen twice"):
        sst.make_composite_image(stack, channels=[0, 0])
    with pytest.raises(ValueError, match="must exceed"):
        sst.make_composite_image(stack, channels=[0], limits=[(10, 10)])
    with pytest.raises(ValueError, match="channel_names"):
        sst.make_composite_image(stack, channel_names=["a"])


def test_file_lazy_and_saved(tmp_path, stack, stack_file):
    kwargs = {"channels": [2, 0], "colors": ["yellow", "cyan"]}
    from_array = sst.make_composite_image(np.moveaxis(stack, 0, -1), **kwargs)
    from_file = sst.make_composite_image(stack_file, **kwargs)
    np.testing.assert_array_equal(from_array, from_file)
    path = sst.make_composite_image(stack_file, output_name="c.tif", **kwargs)
    assert path == tmp_path / "processed microscopy images" / "c.tif"  # as the crops
    np.testing.assert_array_equal(tifffile.imread(path), from_file)
    with tifffile.TiffFile(path) as tif:  # as the slicer's crops: ImageJ opens it directly
        page = tif.pages[0]
        assert page.compression == tifffile.COMPRESSION.LZW
        assert page.photometric == tifffile.PHOTOMETRIC.RGB and not page.is_tiled
    # The composite is an ordinary image for the rest of the package
    thumb, full_h, full_w = sst.read_thumbnail(path, max_px=20)
    assert (full_h, full_w) == (H, W) and thumb.shape[-1] == 3
    with pytest.raises(ValueError, match=".tif"):
        sst.make_composite_image(stack_file, output_name="c.png")
    # Rows converted block by block give the same result
    from spatial_sc_tools import images

    small_blocks = images._COMPOSITE_BLOCK_PX
    images._COMPOSITE_BLOCK_PX = W * 7
    try:
        np.testing.assert_array_equal(sst.make_composite_image(stack_file, **kwargs), from_file)
    finally:
        images._COMPOSITE_BLOCK_PX = small_blocks


def test_imagej_channel_names_and_describe(tmp_path, stack):
    path = tmp_path / "hyper.tif"
    tifffile.imwrite(
        path, stack, imagej=True, metadata={"axes": "CYX", "Labels": ["DAPI", "PanCK", "CD45"]}
    )
    table = sst.describe_channels(path)
    assert list(table["name"]) == ["DAPI", "PanCK", "CD45"]
    assert list(table["max"]) == [1000, 2000, 3000]
    assert list(table.columns) == ["channel", "name", "dtype", "min", "low", "high", "max"]
    by_name = sst.make_composite_image(path, channels=["CD45"], colors=["red"])
    by_number = sst.make_composite_image(path, channels=[2], colors=["red"])
    np.testing.assert_array_equal(by_name, by_number)


def test_widget_choice_and_save(tmp_path, stack_file):
    result = _channel_widget(stack_file, channel_names=["DAPI", "PanCK", "CD45"])
    rows = result._controls["rows"]
    assert [r["on"].value for r in rows] == [True, True, True]
    assert [r["color"].value for r in rows] == ["blue", "green", "red"]
    rows[1]["on"].value = False
    rows[2]["color"].value = "magenta"
    rows[2]["limits"].value = (0, 1500)
    preview = result._controls["image"].get_array()
    assert preview.shape[:2] == (H, W) and preview[25, 5].tolist() == [255, 0, 255]
    result._controls["save_as"].value = "chosen.tif"
    result._controls["finish"].click()
    assert result.saved and result.widget is None
    assert result.channels == [0, 2] and result.names == ["DAPI", "CD45"]
    assert result.colors == ["blue", "magenta"] and result.limits[1] == (0, 1500)
    assert result.path == tmp_path / "processed microscopy images" / "chosen.tif"
    np.testing.assert_array_equal(
        tifffile.imread(result.path), sst.make_composite_image(stack_file, **result.settings)
    )
    assert "sst.make_composite_image(img, channels=[0, 2]" in result.code()


def test_widget_without_saving_and_with_no_channel(stack_file):
    result = _channel_widget(stack_file, channels=[0], colors=["green"])
    rows = result._controls["rows"]
    assert [r["on"].value for r in rows] == [True, False, False]
    assert rows[0]["color"].value == "green"
    rows[0]["on"].value = False
    result._controls["finish"].click()  # nothing on: refused, the widget stays open
    assert not result.saved and result.widget is not None
    with pytest.raises(RuntimeError, match="Nothing chosen"):
        _ = result.settings
    rows[0]["on"].value = True
    result._controls["finish"].click()  # no file name: the choice is kept, nothing saved
    assert result.saved and result.path is None and result.channels == [0]


def test_choose_channels_needs_widget_backend(stack):
    with pytest.raises(RuntimeError, match="%matplotlib widget"):
        sst.choose_channels(stack)


def test_saved_composite_in_the_manifest(tmp_path, stack_file):
    """A saved composite is listed in its source's crop manifest: offset, source, settings."""
    import json

    path = sst.make_composite_image(
        stack_file, channels=[2, 0], colors=["red", "blue"], limits=[(0, 3000), None],
        channel_names=["DAPI", "PanCK", "CD45"], output_name="F001 composite.tif",
    )  # fmt: skip
    assert sst.find_crop_offset(path.name) == ((0, 0), "manifest")
    assert sst.find_crop_offset(stack_file.name) == ((0, 0), "original")
    manifest = tmp_path / "processed microscopy images" / "x_F001_crops_metadata.json"
    records = {r["filename"]: r for r in json.loads(manifest.read_text())}
    assert records[stack_file.name]["crop_mode"] == "original"
    record = records["F001 composite.tif"]
    assert record["file_origin"] == stack_file.name
    assert record["source_path"] == "Morphology2D/x_F001.TIF"  # inside the project
    assert (record["crop_width"], record["crop_height"]) == (W, H)
    details = record["composite"]
    assert details["channels"] == [2, 0] and details["channel_names"] == ["CD45", "DAPI"]
    assert details["colors"] == ["red", "blue"] and details["limits"][0] == [0, 3000]
    assert details["percentiles"] is None  # the default limits: the clip rule
    assert details["clip"] == "0.05 % of the pixels at each end, at most 100"
    assert details["channel_axis"] == 0 and details["source_dtype"] == "uint16"
    assert details["source_shape"] == [3, H, W]
    assert details["made_by"].startswith("spatial_sc_tools ")
    # Saved again: one record, not two
    sst.make_composite_image(stack_file, channels=[0], output_name="F001 composite.tif")
    names = [r["filename"] for r in json.loads(manifest.read_text())]
    assert names.count("F001 composite.tif") == 1


def test_composite_of_a_crop_gets_the_crop_offset(tmp_path, stack):
    """The composite of a crop sits where the crop sits: the crop's offset."""
    crop = "slide_cropped (100 x 200).tif"
    sst.make_composite_image(stack, output_name="first.tif")  # array: no source to trace
    folder = tmp_path / "processed microscopy images"
    tifffile.imwrite(folder / crop, stack, photometric="minisblack")
    path = sst.make_composite_image(folder / crop, output_name="crop composite.tif")
    assert sst.find_crop_offset(path.name) == ((100, 200), "manifest")
    assert sst.find_crop_offset("first.tif") == ((0, 0), "manifest")


def test_files_are_closed_again(stack_file, monkeypatch):
    """Files are read through _opened_image, which closes them at the end."""
    from spatial_sc_tools import images

    opened = []
    real = images._opened_image

    def tracking(path, level=0):
        opened.append(path)
        return real(path, level)

    monkeypatch.setattr(images, "_opened_image", tracking)
    monkeypatch.setattr(images, "open_image", lambda *a, **k: pytest.fail("left open"))
    sst.make_composite_image(stack_file)
    sst.describe_channels(stack_file)
    _channel_widget(stack_file)
    assert len(opened) == 3


# The limits sliders: the full depth of the data type, knobs at the default
# limits, number boxes for exact values


def test_slider_spans_the_full_depth_and_starts_at_the_default_limits():
    from spatial_sc_tools.images import _clip_limits

    rng = np.random.default_rng(0)
    stack = rng.integers(100, 200, (2, 60, 80)).astype(np.uint16)  # a dim channel: 100-199
    stack[1] = rng.integers(1000, 9000, (60, 80))
    result = _channel_widget(stack, channel_axis=0)
    for c, row in enumerate(result._controls["rows"]):
        slider = row["limits"]
        assert (slider.min, slider.max) == (0, 65535)  # beyond the image's own values
        lo, hi = _clip_limits(stack[c])
        assert slider.value == (int(lo), int(np.ceil(hi)))  # the default limits
        assert (row["low"].value, row["high"].value) == slider.value


def test_number_boxes_and_slider_in_step():
    stack = np.arange(2 * 40 * 50, dtype=np.uint16).reshape(2, 40, 50)
    result = _channel_widget(stack, channel_axis=0)
    row = result._controls["rows"][0]
    row["high"].value = 50000  # past the image's maximum: allowed, the slider follows
    assert row["limits"].value[1] == 50000
    row["limits"].value = (10, 3000)
    assert (row["low"].value, row["high"].value) == (10, 3000)
    row["low"].value = 4000  # above the high: the high is pushed along
    assert row["limits"].value == (4000, 4001) and row["high"].value == 4001
    image = result._controls["image"].get_array()
    assert image.max() > 0  # the preview redrawn


def test_float_image_slider_range():
    stack = np.linspace(-1.0, 3.0, 2 * 30 * 40, dtype=np.float32).reshape(2, 30, 40)
    row = _channel_widget(stack, channel_axis=0)._controls["rows"][0]
    assert row["limits"].min == pytest.approx(-1.0) and row["limits"].max == pytest.approx(
        stack[0].max()
    )
    row["low"].value = 0.5
    assert row["limits"].value[0] == pytest.approx(0.5)
