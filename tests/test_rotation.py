"""Rotated views of the image plots (rotation=, rotation_fit=, rotation_pad=); saving at 300 dpi."""

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from shapely.geometry import box

import spatial_sc_tools as sst
from spatial_sc_tools.plots import _RotatedView, _start_rotation

BBOX = (10, 5, 50, 45)  # 40 x 40, inside the 200 x 200 test image


@pytest.fixture
def random_image():
    """200 x 200 RGB uint8 noise: any misplaced pixel shows."""
    return np.random.default_rng(0).integers(0, 256, (200, 200, 3), dtype=np.uint8)


def _rgb(view):
    return np.round(view.image.rgba[..., :3] * 255).astype(np.uint8)


# ---------------------------------------------------------------- the image


@pytest.mark.parametrize("angle, k", [(90, 1), (-90, -1), (180, 2), (270, 3), (-270, 1)])
def test_right_angles_copy_the_image_exactly(random_image, polygons_gdf, angle, k):
    bbox = (10, 5, 60, 45)  # not square: width and height swap
    view = _RotatedView(random_image, polygons_gdf, bbox, angle, "bbox", 0)
    expected = np.rot90(random_image[5:45, 10:60], k)  # np.rot90: counter-clockwise on screen
    assert _rgb(view).shape == expected.shape
    assert np.array_equal(_rgb(view), expected)
    assert view.image.rgba[..., 3].min() == 1  # fully inside the image: opaque


def test_outside_the_image_is_transparent(rgb_image, polygons_gdf):
    view = _RotatedView(rgb_image, polygons_gdf, (180, 180, 220, 220), 90, "bbox", 0)
    alpha = view.image.rgba[..., 3]
    assert alpha.min() == 0 and alpha.max() == 1  # partly past the image edge


def test_polygons_stay_on_their_pixels_at_any_angle():
    """A dark square painted into a light image stays under its polygon after turning."""
    img = np.full((200, 200, 3), 230, np.uint8)
    img[80:120, 60:110] = 20
    gdf = gpd.GeoDataFrame({"id": ["a"]}, geometry=[box(60, 80, 110, 120)])
    for angle in (30, -37.5, 145, 200):
        view = _RotatedView(img, gdf, (40, 60, 140, 140), angle, "bbox", 0)
        poly = view.geodataframe(gdf).geometry.iloc[0]
        gray = view.image.rgba[..., :3].mean(axis=2)
        for shape, dark in ((poly.buffer(-3), True), (poly.buffer(4).exterior, False)):
            pts = (
                [shape.interpolate(f, normalized=True) for f in np.linspace(0, 1, 40)]
                if not dark
                else [pt for pt in _grid_points(shape)]
            )
            values = [gray[int(p.y), int(p.x)] for p in pts]  # array row = window y (step 1)
            assert (max(values) < 0.2) if dark else (min(values) > 0.8), angle


def _grid_points(polygon, n=12):
    from shapely.geometry import Point

    x0, y0, x1, y1 = polygon.bounds
    pts = [Point(x, y) for x in np.linspace(x0, x1, n) for y in np.linspace(y0, y1, n)]
    return [p for p in pts if polygon.contains(p)]


def test_large_windows_are_read_downsampled(polygons_gdf, monkeypatch):
    import spatial_sc_tools.images as images

    monkeypatch.setattr(images, "MAX_DISPLAY_PX", 50)
    img = np.zeros((200, 200, 3), np.uint8)
    view = _RotatedView(img, polygons_gdf, (0, 0, 200, 200), 30, "bbox", 0)
    assert max(view.image.rgba.shape[:2]) <= 50
    assert view.image.width >= view.width and view.image.width - view.width < 10  # < one step


# ---------------------------------------------------------------- the window


def test_fit_bbox_frames_the_turned_bbox(rgb_image, polygons_gdf):
    view = _RotatedView(rgb_image, polygons_gdf, (0, 0, 100, 40), 90, "bbox", 0)
    assert (view.width, view.height) == pytest.approx((40, 100))
    view = _RotatedView(rgb_image, polygons_gdf, (50, 50, 150, 150), 45, "bbox", 0)
    assert view.width == pytest.approx(100 * np.sqrt(2)) == view.height


def test_fit_cells_frames_the_turned_polygons_plus_pad(rgb_image, polygons_gdf):
    # the bbox touches the first two squares (0..60 and 40..100): 100 x 100 together
    view = _RotatedView(rgb_image, polygons_gdf, (0, 0, 50, 50), 90, "cells", 7)
    assert (view.width, view.height) == pytest.approx((114, 114))
    turned = view.geodataframe(polygons_gdf.iloc[:2]).total_bounds
    assert turned == pytest.approx([7, 7, 107, 107])


def test_fit_cells_needs_a_polygon_in_the_bbox(rgb_image, polygons_gdf):
    with pytest.raises(ValueError, match="no polygon"):
        _RotatedView(rgb_image, polygons_gdf, (110, 110, 140, 140), 30, "cells", 0)


def test_whole_image_without_bbox(rgb_image, polygons_gdf):
    view = _RotatedView(rgb_image, polygons_gdf, None, -90, "bbox", 0)
    assert np.array_equal(_rgb(view), np.rot90(rgb_image, -1))


def test_coordinates_round_trip(rgb_image, polygons_gdf):
    view = _RotatedView(rgb_image, polygons_gdf, BBOX, 33, "bbox", 0)
    x, y = np.array([12.0, 48.5]), np.array([7.0, 30.25])
    assert np.allclose(view.to_original(*view.to_view(x, y)), (x, y))


# ---------------------------------------------------------------- the plotting functions


def _axes(call, **kwargs):
    call(**kwargs)
    return plt.gcf().axes[0]


def test_rotation_zero_leaves_the_plot_unchanged(rgb_image, polygons_gdf):
    assert (
        _start_rotation("f", rgb_image, polygons_gdf, BBOX, 0, "bbox", 0, "down", True, True)[0]
        is None
    )
    assert (
        _start_rotation("f", rgb_image, polygons_gdf, BBOX, 360, "bbox", 0, "down", True, True)[0]
        is None
    )
    plain = _axes(sst.plot_overlay_filtered, title="t", gdf=polygons_gdf, img=rgb_image, bbox=BBOX)
    image = plain.images[0].get_array()
    assert np.array_equal(image, rgb_image[5:45, 10:50])  # the unchanged path


@pytest.mark.parametrize("y_direction, expected", [("down", 90), ("up", -90)])
def test_counter_clockwise_on_screen_in_both_y_directions(
    rgb_image, polygons_gdf, y_direction, expected
):
    view = _start_rotation(
        "f", rgb_image, polygons_gdf, BBOX, 90, "bbox", 0, y_direction, False, False
    )[0]
    assert view.angle == expected


def test_every_image_plot_takes_rotation(in_tmp_dir, polygons_gdf, rgb_image, visium_dir):
    joined_out = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(joined_out[0])
    cells.obs["clusters"] = pd.Categorical(["0", "1", "0"])
    _, joined, overlapping = joined_out
    transcripts = pd.DataFrame({"x": [20.0, 50.0], "y": [20.0, 30.0], "gene": ["A", "B"]})
    common = dict(bbox=(0, 0, 120, 120), rotation=30)
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, output_name="o.png", **common)
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        output_name="b.png",
        figsize=(4, 4),
        **common,
    )
    sst.plot_transcripts("t", polygons_gdf, rgb_image, transcripts, output_name="tr.png", **common)
    sst.plot_by_obs(
        "t",
        polygons_gdf,
        rgb_image,
        cells,
        output_name="c.png",
        figsize=(4, 4),
        show_barcodes=True,
        result_spatial_join=joined,
        barcodes_overlapping=overlapping,
        **common,
    )
    sst.plot_gene_overlay(
        polygons_gdf,
        rgb_image,
        cells,
        cells.var_names[0],
        output_name="g.png",
        figsize=(4, 4),
        **common,
    )
    saved = sst.plot_gene_overlays_for_list(
        polygons_gdf,
        rgb_image,
        cells,
        [cells.var_names[0]],
        [("r", (0, 0, 120, 120))],
        rotation=-90,
        figsize=(3, 3),
    )
    for path in [
        "Overlay plots/o.png",
        "Bin overlays/b.png",
        "Transcript plots/tr.png",
        "Cluster overlays/c.png",
        "Gene overlays/g.png",
    ]:
        assert (in_tmp_dir / path).is_file(), path
    assert saved[0].is_file()


def test_points_follow_the_rotation(polygons_gdf, rgb_image, visium_dir):
    _, joined, overlapping = sst.assign_bins_to_polygons(polygons_gdf, visium_dir)
    ax = _axes(
        sst.plot_barcode_overlay,
        title="t",
        gdf=polygons_gdf,
        img=rgb_image,
        barcodes_overlapping=overlapping,
        result_spatial_join=joined,
        bbox=(0, 0, 120, 120),
        rotation=-90,
        figsize=(4, 4),
    )
    view = _RotatedView(rgb_image, polygons_gdf, (0, 0, 120, 120), -90, "bbox", 0)
    drawn = np.vstack([c.get_offsets() for c in ax.collections if len(c.get_offsets())])
    inside = joined[
        (joined.geometry.x > 0)
        & (joined.geometry.x < 120)
        & (joined.geometry.y > 0)
        & (joined.geometry.y < 120)
    ]
    expected = np.column_stack(view.to_view(inside.geometry.x, inside.geometry.y))
    assert {tuple(np.round(p, 6)) for p in expected} <= {tuple(np.round(p, 6)) for p in drawn}


def test_transcripts_follow_the_rotation(polygons_gdf, rgb_image):
    transcripts = pd.DataFrame(
        {"x": [20.0, 50.0, 300.0], "y": [20.0, 30.0, 5.0], "gene": ["A", "A", "A"]}
    )
    ax = _axes(
        sst.plot_transcripts,
        title="t",
        gdf=polygons_gdf,
        img=rgb_image,
        transcripts=transcripts,
        genes=["A"],
        bbox=(0, 0, 120, 120),
        rotation=90,
    )
    view = _RotatedView(rgb_image, polygons_gdf, (0, 0, 120, 120), 90, "bbox", 0)
    dots = ax.collections[-1].get_offsets()
    assert np.allclose(np.asarray(dots), np.column_stack(view.to_view([20.0, 50.0], [20.0, 30.0])))


# ---------------------------------------------------------------- ticks and grid


def test_right_angle_ticks_give_original_coordinates(polygons_gdf, rgb_image):
    ax = _axes(
        sst.plot_overlay_filtered,
        title="t",
        gdf=polygons_gdf,
        img=rgb_image,
        bbox=(10, 5, 60, 45),
        rotation=-90,
    )
    plt.gcf().canvas.draw()
    view = _RotatedView(rgb_image, polygons_gdf, (10, 5, 60, 45), -90, "bbox", 0)
    tick = ax.get_xticks()[1]
    x, y = view.to_original(tick, 0.0)
    assert ax.xaxis.get_major_formatter()(tick, 0) == f"{float(y):.0f}"  # -90: x axis runs along y
    assert ax.get_xlabel() == "Y (Pixel Coordinate)" and ax.get_ylabel() == "X (Pixel Coordinate)"


def test_other_angles_both_on_gives_x_y_labels(polygons_gdf, rgb_image):
    ax = _axes(
        sst.plot_overlay_filtered,
        title="t",
        gdf=polygons_gdf,
        img=rgb_image,
        bbox=BBOX,
        rotation=30,
        grid=True,
        show_axes=True,
    )
    plt.gcf().canvas.draw()
    label = ax.xaxis.get_major_formatter()(ax.get_xticks()[1], 0)
    assert "\n" in label and ax.xaxis._major_tick_kw.get("gridOn", True)


@pytest.mark.parametrize("grid, show_axes", [(True, False), (False, True)])
def test_other_angles_one_on_switches_both_off(polygons_gdf, rgb_image, grid, show_axes):
    with pytest.warns(UserWarning, match="only together"):
        ax = _axes(
            sst.plot_overlay_filtered,
            title="t",
            gdf=polygons_gdf,
            img=rgb_image,
            bbox=BBOX,
            rotation=30,
            grid=grid,
            show_axes=show_axes,
        )
    assert list(ax.get_xticks()) == [] and not ax.get_frame_on()


def test_both_off_gives_no_warning(polygons_gdf, rgb_image, recwarn):
    _axes(
        sst.plot_gene_overlay,
        gdf=polygons_gdf,
        img=rgb_image,
        adata=_cells_like(polygons_gdf),
        gene="g",
        bbox=BBOX,
        rotation=30,
    )  # grid and show_axes off by default
    assert not [w for w in recwarn if "only together" in str(w.message)]


def _cells_like(gdf):
    import anndata as ad

    return ad.AnnData(
        X=np.array([[1.0], [2.0], [3.0]]),
        obs=pd.DataFrame({"id": list(gdf["id"])}, index=list(gdf["id"])),
        var=pd.DataFrame(index=["g"]),
    )


# ---------------------------------------------------------------- arguments


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(rotation_fit="largest"), "rotation_fit"),
        (dict(rotation=float("nan")), "rotation"),
        (dict(rotation_pad=-1), "rotation_pad"),
    ],
)
def test_rotation_arguments_are_checked(polygons_gdf, rgb_image, kwargs, message):
    with pytest.raises(ValueError, match=message):
        sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, bbox=BBOX, **kwargs)


# ---------------------------------------------------------------- 300 dpi


def test_plot_by_obs_saves_at_300_dpi(in_tmp_dir, polygons_gdf, rgb_image, visium_dir):
    cells = sst.aggregate_counts_by_polygon(
        sst.assign_bins_to_polygons(polygons_gdf, visium_dir)[0]
    )
    cells.obs["clusters"] = pd.Categorical(["0", "1", "0"])
    with plt.rc_context({"figure.dpi": 72}):
        sst.plot_by_obs("t", polygons_gdf, rgb_image, cells, output_name="c.png", figsize=(2, 2))
    dpi = Image.open(in_tmp_dir / "Cluster overlays/c.png").info["dpi"]
    assert dpi == pytest.approx((300, 300), abs=0.5)
