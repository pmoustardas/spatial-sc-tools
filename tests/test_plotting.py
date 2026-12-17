"""Every plotting function runs, and saving creates the output folder if needed."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import tifffile
from matplotlib.colors import to_rgba
from matplotlib.legend import Legend

import spatial_sc_tools as sst

BBOX = (0, 0, 120, 120)


@pytest.fixture
def assigned(visium_dir, polygons_gdf):
    return sst.assign_bins_to_polygons(polygons_gdf, visium_dir)


@pytest.fixture
def cells(assigned):
    cells = sst.aggregate_counts_by_polygon(assigned[0])
    cells.obs["clusters"] = pd.Categorical(["0", "1", "0"])
    return cells


@pytest.mark.parametrize("bbox", [None, BBOX])
def test_polygon_plots_save_into_new_folders(in_tmp_dir, polygons_gdf, rgb_image, cells, bbox):
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, output_name="o.png", bbox=bbox)
    sst.plot_by_obs("t", polygons_gdf, rgb_image, cells, bbox=bbox, output_name="c.png")
    for path in [
        "Overlay plots/o.png",
        "Cluster overlays/c.png",
    ]:
        assert (in_tmp_dir / path).is_file(), path


def test_subdir_chooses_the_folder(tmp_path, polygons_gdf, rgb_image):
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, output_name="o.png", subdir="figs/a")
    assert (tmp_path / "figs/a/o.png").is_file()  # tmp_path: the project directory
    elsewhere = tmp_path / "elsewhere"
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, output_name="o.png", subdir=elsewhere)
    assert (elsewhere / "o.png").is_file()  # an absolute subdir is used as given


@pytest.mark.parametrize("bbox", [None, BBOX])
def test_plot_barcode_overlay(in_tmp_dir, polygons_gdf, rgb_image, assigned, bbox):
    # bbox=None: the whole image.
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        bbox=bbox,
        output_name="b.png",
        figsize=(4, 4),
    )
    assert (in_tmp_dir / "Bin overlays/b.png").is_file()


@pytest.mark.parametrize("mode", ["none", "color", "size", "colorsize", "text"])
def test_barcode_overlay_count_modes(in_tmp_dir, polygons_gdf, rgb_image, assigned, mode):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        bbox=BBOX,
        visualize_counts=mode,
        output_name=f"{mode}.png",
        figsize=(4, 4),
    )
    assert (in_tmp_dir / f"Bin overlays/{mode}.png").is_file()


def test_barcode_overlay_invalid_mode(polygons_gdf, rgb_image, assigned):
    _, joined, overlapping = assigned
    with pytest.raises(ValueError, match="visualize_counts"):
        sst.plot_barcode_overlay(
            "t", polygons_gdf, rgb_image, overlapping, joined, visualize_counts="colour"
        )


def test_barcode_overlay_style_options(polygons_gdf, rgb_image, assigned):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        bbox=BBOX,
        figsize=(4, 4),
        alpha=0.3,
        edge_color="yellow",
        edge_width=2.0,
        edge_alpha=0.9,
        background_alpha=1.0,
        grid=False,
        show_axes=False,
    )
    ax = plt.gcf().axes[0]
    fill, edges = ax.collections[:2]
    assert fill.get_alpha() == 0.3
    np.testing.assert_allclose(edges.get_colors()[0], to_rgba("yellow", 0.9))
    assert edges.get_linewidths()[0] == 2.0
    assert ax.images[0].get_alpha() == 1.0
    assert not any(line.get_visible() for line in ax.get_xgridlines())
    assert len(ax.get_xticks()) == 0 and not ax.get_frame_on()
    labels = ax.get_legend_handles_labels()[1]
    assert {"Assigned Barcodes", "Overlapping Barcodes"} <= set(labels)


def test_gene_overlays_for_list(in_tmp_dir, polygons_gdf, rgb_image, cells):
    with pytest.warns(UserWarning, match="not found"):
        paths = sst.plot_gene_overlays_for_list(
            polygons_gdf,
            rgb_image,
            cells,
            ["Gene0", "Gene1", "NotAGene", ("Gene0", "Gene1")],
            [("region A", BBOX)],
            figsize=(4, 4),
        )
    saved = sorted(p.name for p in (in_tmp_dir / "Gene overlays").iterdir())
    assert saved == [
        "gene_overlay_region_A_Gene0+Gene1_Clust_all.jpg",
        "gene_overlay_region_A_Gene0_Clust_all.jpg",
        "gene_overlay_region_A_Gene1_Clust_all.jpg",
    ]
    assert [p.name for p in paths] == [
        "gene_overlay_region_A_Gene0_Clust_all.jpg",
        "gene_overlay_region_A_Gene1_Clust_all.jpg",
        "gene_overlay_region_A_Gene0+Gene1_Clust_all.jpg",
    ]
    saved = [p.name for p in paths[:2]]

    fig = sst.build_gene_grid(
        [in_tmp_dir / "Gene overlays" / s for s in saved],
        titles=["Gene0", "Gene1"],
        ncols=2,
        output_name="grid.png",
    )
    assert fig is not None
    assert (in_tmp_dir / "Gene overlays/grid.png").is_file()


def test_lazy_image_input(in_tmp_dir, polygons_gdf, tiff_files):
    img = sst.open_image(tiff_files["pyramid"])
    sst.plot_overlay_filtered("t", polygons_gdf, img, output_name="o.png", bbox=BBOX)
    assert (in_tmp_dir / "Overlay plots/o.png").is_file()


def test_image_path_input(in_tmp_dir, polygons_gdf, tiff_files, assigned, cells):
    path = str(tiff_files["pyramid"])
    _, joined, overlapping = assigned
    sst.plot_overlay_filtered("t", polygons_gdf, path, output_name="o.png", bbox=BBOX)
    sst.plot_by_obs("t", polygons_gdf, path, cells, bbox=BBOX, output_name="c.png")
    sst.plot_barcode_overlay(
        "t", polygons_gdf, path, overlapping, joined, output_name="b.png", figsize=(4, 4)
    )
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        path,
        overlapping,
        joined,
        bbox=BBOX,
        figsize=(4, 4),
        visualize_counts="colorsize",
        output_name="b2.png",
    )
    sst.plot_gene_overlays_for_list(
        polygons_gdf, path, cells, ["Gene0"], [("r", BBOX)], figsize=(4, 4)
    )
    for out in [
        "Overlay plots/o.png",
        "Cluster overlays/c.png",
        "Bin overlays/b.png",
        "Bin overlays/b2.png",
        "Gene overlays/gene_overlay_r_Gene0_Clust_all.jpg",
    ]:
        assert (in_tmp_dir / out).is_file(), out


def _overlay_axes(polygons_gdf, rgb_image, **kwargs):
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, bbox=BBOX, **kwargs)
    return plt.gcf().axes[0]


def test_overlay_edges_grid_and_axes(polygons_gdf, rgb_image):
    ax = _overlay_axes(
        polygons_gdf,
        rgb_image,
        alpha=0.3,
        edge_color="yellow",
        edge_width=2.0,
        edge_alpha=0.9,
        background_alpha=1.0,
        grid=False,
        show_axes=False,
    )
    fill, edges = ax.collections
    assert fill.get_alpha() == 0.3
    np.testing.assert_allclose(edges.get_colors()[0], to_rgba("yellow", 0.9))
    assert edges.get_linewidths()[0] == 2.0
    assert ax.images[0].get_alpha() == 1.0
    assert not any(line.get_visible() for line in ax.get_xgridlines())
    assert len(ax.get_xticks()) == 0 and not ax.get_frame_on()
    assert ax.get_xlabel() == "" and ax.get_ylabel() == ""


def test_overlay_defaults_and_no_edges(polygons_gdf, rgb_image):
    ax = _overlay_axes(polygons_gdf, rgb_image)
    edges = ax.collections[1]
    np.testing.assert_allclose(
        edges.get_colors()[0], to_rgba("black", 0.7)
    )  # edge_alpha=alpha (default 0.7)
    assert all(line.get_visible() for line in ax.get_xgridlines())
    assert ax.get_xlabel() and ax.get_frame_on()

    ax = _overlay_axes(polygons_gdf, rgb_image, edge_color="none")
    assert len(ax.collections) == 1


def _overlapping_dots(ax):
    return [c for c in ax.collections if c.get_label() == "Overlapping Barcodes"]


@pytest.mark.parametrize(
    "kwargs, color, size",
    [({}, "red", 50), ({"overlapping_color": "magenta", "overlapping_size": 120}, "magenta", 120)],
)
def test_barcode_overlay_overlapping_style(polygons_gdf, rgb_image, assigned, kwargs, color, size):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t", polygons_gdf, rgb_image, overlapping, joined, bbox=BBOX, figsize=(4, 4), **kwargs
    )
    (dots,) = _overlapping_dots(plt.gcf().axes[0])
    assert len(dots.get_offsets()) == len(overlapping) == 4
    np.testing.assert_allclose(dots.get_facecolors()[0], to_rgba(color))
    assert dots.get_sizes()[0] == size


def test_barcode_overlay_overlapping_off(polygons_gdf, rgb_image, assigned):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t", polygons_gdf, rgb_image, overlapping, joined, bbox=BBOX, show_overlapping=False
    )
    ax = plt.gcf().axes[0]
    assert not _overlapping_dots(ax)
    assert "Overlapping Barcodes" not in ax.get_legend_handles_labels()[1]


@pytest.mark.parametrize("show, expected", [(True, "magenta"), (False, "black")])
def test_barcode_overlay_overlapping_text_mode(polygons_gdf, rgb_image, assigned, show, expected):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        bbox=BBOX,
        visualize_counts="text",
        show_overlapping=show,
        overlapping_color="magenta",
    )
    ax = plt.gcf().axes[0]
    colors = [t.get_color() for t in ax.texts]
    assert colors.count(expected) == (4 if show else len(colors))


def test_barcode_overlay_text_size(polygons_gdf, rgb_image, assigned):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        bbox=BBOX,
        visualize_counts="text",
        text_size=4,
    )
    sizes = {t.get_fontsize() for t in plt.gcf().axes[0].texts}
    assert sizes == {4}


@pytest.mark.parametrize("figsize", [(4, 4), (12, 6)])
@pytest.mark.parametrize("mode", ["none", "color", "size", "colorsize", "text"])
def test_barcode_overlay_legends(polygons_gdf, rgb_image, assigned, mode, figsize):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        bbox=BBOX,
        visualize_counts=mode,
        figsize=figsize,
    )
    fig = plt.gcf()
    ax = fig.axes[0]
    assert len(fig.axes) == 1  # no colorbar: colour is explained by a legend
    fig.canvas.draw()
    legends = [c for c in ax.get_children() if isinstance(c, Legend)]
    has_count_legend = mode in ("color", "size", "colorsize")
    assert len(legends) == (2 if has_count_legend else 1)

    # Order: bin groups first (top), then gene counts.
    groups = [t.get_text() for t in legends[0].get_texts()]
    assert "Unassigned Barcodes" in groups
    assert any(label.startswith("Overlapping Barcodes") for label in groups)
    assert ("Assigned Barcodes" in groups) == (mode == "none")
    if has_count_legend:
        counts = [t.get_text() for t in legends[1].get_texts()]
        assert counts and all(label.endswith("counts") for label in counts)
        assert len(set(counts)) == len(counts)

    # Layout: inside the axes, right-aligned at the top, stacked with a small gap.
    ax_box = ax.get_window_extent()
    boxes = [leg.get_window_extent() for leg in legends]
    for box in boxes:
        assert box.x1 <= ax_box.x1 + 0.5  # (a legend wider than a tiny plot sticks out left)
        assert ax_box.y0 <= box.y0 and box.y1 <= ax_box.y1 + 0.5
    assert abs(boxes[0].x1 - boxes[-1].x1) < 0.5
    assert ax_box.y1 - boxes[0].y1 < 10  # close to the top edge
    if has_count_legend:
        gap = boxes[0].y0 - boxes[1].y1
        assert 0 < gap < 10  # pixels at 100 dpi

    # Legend samples must not be drawn on the plot as empty scatter artists.
    assert all(len(c.get_offsets()) for c in ax.collections if hasattr(c, "get_offsets"))


@pytest.mark.parametrize("mode", ["none", "color", "colorsize", "text"])
def test_barcode_overlay_show_legend_false(polygons_gdf, rgb_image, assigned, mode):
    _, joined, overlapping = assigned
    sst.plot_barcode_overlay(
        "t",
        polygons_gdf,
        rgb_image,
        overlapping,
        joined,
        bbox=BBOX,
        visualize_counts=mode,
        show_legend=False,
    )
    ax = plt.gcf().axes[0]
    assert not [c for c in ax.get_children() if isinstance(c, Legend)]


def test_overlay_options_are_keyword_only(polygons_gdf, rgb_image, assigned):
    _, joined, overlapping = assigned
    with pytest.raises(TypeError):
        sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, "tab20")
    with pytest.raises(TypeError):
        sst.plot_barcode_overlay("t", polygons_gdf, rgb_image, overlapping, joined, BBOX)


def test_shared_plot_arguments_in_same_order():
    """Options that several plotting functions share appear in the same order in each."""
    import inspect

    convention = [
        "title", "gdf", "img", "bbox", "output_name", "subdir", "figsize", "cmap", "alpha",
        "edge_color", "edge_width", "edge_alpha", "background_alpha", "grid", "show_axes",
        "show_legend", "y_direction", "rotation", "rotation_fit", "rotation_pad",
    ]  # fmt: skip
    for func in (
        sst.plot_overlay_filtered,
        sst.plot_barcode_overlay,
        sst.plot_by_obs,
        sst.plot_transcripts,
    ):
        params = list(inspect.signature(func).parameters)
        shared = [p for p in params if p in convention]
        assert shared == [p for p in convention if p in params], func.__name__
    # Gene plots: the title is optional and given by name; the rest follows the convention.
    without_title = [p for p in convention if p != "title"]
    for func in (sst.plot_gene_overlay, sst.plot_gene_overlays_for_list):
        params = list(inspect.signature(func).parameters)
        shared = [p for p in params if p in without_title]
        assert shared == [p for p in without_title if p in params], func.__name__


# ---------------------------------------------------------------- plot_by_obs


@pytest.fixture
def labelled(cells):
    cells = cells.copy()
    cells.obs["clusters"] = pd.Categorical(["a", "Unassigned", "b"])
    return cells


def _plot_by_obs(polygons_gdf, rgb_image, cells, **kwargs):
    sst.plot_by_obs("t", polygons_gdf, rgb_image, cells, figsize=(4, 4), **kwargs)
    return plt.gcf().axes[0]


def _legend_texts(ax, index=0):
    legends = [c for c in ax.get_children() if isinstance(c, Legend)]
    return [t.get_text() for t in legends[index].get_texts()]


def test_plot_by_obs_colours_and_legend_cover_all_categories(polygons_gdf, rgb_image, labelled):
    # The region shows only ID_1 ("a"), but the legend lists every category, in category
    # order, with the default palette's first colours.
    ax = _plot_by_obs(polygons_gdf, rgb_image, labelled, bbox=(0, 0, 30, 30))
    assert _legend_texts(ax) == ["Unassigned", "a", "b"]
    assert ax.get_xlim() == (0, 30) and ax.get_ylim() == (30, 0)  # bbox; y down (default)
    legend = [c for c in ax.get_children() if isinstance(c, Legend)][0]
    faces = [to_rgba(h.get_facecolor(), None)[:3] for h in legend.legend_handles]
    assert faces == [to_rgba(c)[:3] for c in ("#1f77b4", "#ff7f0e", "#279e68")]
    (fill,) = [c for c in ax.collections if len(c.get_paths()) == 1 and c.get_facecolor().size]
    assert to_rgba(fill.get_facecolor()[0])[:3] == to_rgba("#ff7f0e")[:3]  # "a" keeps its colour


def test_plot_by_obs_legend_counts_and_unassigned(polygons_gdf, rgb_image, labelled):
    ax = _plot_by_obs(polygons_gdf, rgb_image, labelled, legend_counts=True, unassigned="gray")
    assert _legend_texts(ax) == ["Unassigned (1, 33.3%)", "a (1, 33.3%)", "b (1, 33.3%)"]
    legend = [c for c in ax.get_children() if isinstance(c, Legend)][0]
    assert to_rgba(legend.legend_handles[0].get_facecolor())[:3] == to_rgba("#bdbdbd")[:3]

    ax = _plot_by_obs(polygons_gdf, rgb_image, labelled, unassigned="skip")
    assert _legend_texts(ax) == ["a", "b"]
    fills = [c for c in ax.collections if c.get_facecolor().size and len(c.get_paths()) > 0]
    assert sum(len(c.get_paths()) for c in fills[:1]) == 2  # ID_2 ("Unassigned") not drawn


def test_plot_by_obs_custom_colours_and_clean_figure(polygons_gdf, rgb_image, labelled):
    ax = _plot_by_obs(
        polygons_gdf, rgb_image, labelled, color_list=["#000000"], grid=False, show_axes=False
    )
    legend = [c for c in ax.get_children() if isinstance(c, Legend)][0]
    faces = [to_rgba(h.get_facecolor())[:3] for h in legend.legend_handles]
    assert faces[0] == (0, 0, 0) and faces[1] == to_rgba("#1f77b4")[:3]  # extended from palette
    assert len(ax.get_xticks()) == 0 and not ax.get_frame_on()


def test_plot_by_obs_with_barcodes_has_two_legends(polygons_gdf, rgb_image, labelled, assigned):
    _, joined, overlapping = assigned
    ax = _plot_by_obs(
        polygons_gdf, rgb_image, labelled, bbox=BBOX, show_barcodes=True,
        result_spatial_join=joined, barcodes_overlapping=overlapping,
    )  # fmt: skip
    assert _legend_texts(ax, 0) == ["Unassigned", "a", "b"]
    assert "Overlapping Barcodes" in _legend_texts(ax, 1)
    with pytest.raises(ValueError, match="result_spatial_join"):
        _plot_by_obs(polygons_gdf, rgb_image, labelled, show_barcodes=True)


def test_plot_by_obs_closes_figure_after_saving(in_tmp_dir, polygons_gdf, rgb_image, labelled):
    before = len(plt.get_fignums())
    sst.plot_by_obs("t", polygons_gdf, rgb_image, labelled, output_name="c.png", figsize=(3, 3))
    assert (in_tmp_dir / "Cluster overlays/c.png").is_file()
    assert len(plt.get_fignums()) == before  # closed after saving
    sst.plot_by_obs("t", polygons_gdf, rgb_image, labelled, figsize=(3, 3))
    assert len(plt.get_fignums()) == before + 1  # shown: kept open


def test_build_gene_grid(in_tmp_dir, tmp_path):
    from PIL import Image

    # Six wide images (2000 x 1000 px), as from two genes x three regions
    paths = []
    for k in range(6):
        path = tmp_path / f"img{k}.jpg"
        Image.new("RGB", (2000, 1000), (40 * k, 0, 0)).save(path)
        paths.append(path)

    fig = sst.build_gene_grid(paths, ncols=3, panel_width=2, dpi=100)
    assert fig.get_size_inches() == pytest.approx((6, 2))  # 3 x 2 panels, width:height 2:1
    shown = [ax.images[0].get_array().shape for ax in fig.axes if ax.images]
    assert shown == [(100, 200, 3)] * 6  # shrunk to the panel (2 in at 100 dpi) when read
    assert all(ax.get_title() == "" for ax in fig.axes)  # no titles by default

    fig = sst.build_gene_grid(paths[:2], titles="filename", output_name="grid.png")
    assert [ax.get_title() for ax in fig.axes] == ["img0", "img1"]
    assert (in_tmp_dir / "Gene overlays/grid.png").is_file()
    assert plt.get_fignums() == [] or fig.number not in plt.get_fignums()  # closed after saving

    with pytest.raises(ValueError, match="one per image"):
        sst.build_gene_grid(paths, titles=["a"])
    with pytest.raises(ValueError, match="empty"):
        sst.build_gene_grid([])


def test_plot_polygon_area(polygons_gdf):
    gdf = polygons_gdf.copy()
    gdf["area"] = gdf.area  # 3600, 3600, 1600
    sst.plot_polygon_area(gdf, area_cut_off=2000)
    all_ax, below_ax = plt.gcf().axes
    assert sum(p.get_height() for p in all_ax.patches) == 3
    assert sum(p.get_height() for p in below_ax.patches) == 1  # only the 1600 px² polygon
    assert "2000" in below_ax.get_title()


def test_zoom_bbox():
    assert sst.zoom_bbox((0, 0, 100, 60), 2) == (25, 15, 75, 45)  # half the size, same centre
    assert sst.zoom_bbox((0, 0, 100, 60), 0.5) == (-50, -30, 150, 90)
    assert sst.zoom_bbox((10, 20, 30, 40), 1) == (10, 20, 30, 40)
    with pytest.raises(ValueError, match="positive"):
        sst.zoom_bbox((0, 0, 1, 1), 0)


# ---------------------------------------------------------------- y direction


def _y_limits_of_saved_plots(monkeypatch, call):
    """Run a plotting call; the y limits of the axes of the figure it made."""
    limits = []

    def keep(fig, *args, **kwargs):
        limits.extend(ax.get_ylim() for ax in fig.axes)

    monkeypatch.setattr("spatial_sc_tools.plots._save_or_show", keep)
    call()
    return limits


@pytest.mark.parametrize("y_direction", ["down", "up"])
def test_y_direction_of_every_image_plot(
    monkeypatch, polygons_gdf, rgb_image, assigned, cells, y_direction
):
    """Default "down": y grows downwards (top of the image at the top, as in ImageJ);
    "up": y grows upwards. Only the axis is flipped."""
    _, joined, overlapping = assigned
    transcripts = pd.DataFrame({"x": [10.0, 70.0], "y": [10.0, 70.0], "gene": ["A", "B"]})
    kw = {} if y_direction == "down" else {"y_direction": "up"}  # default is "down"
    calls = {
        "overlay": lambda: sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, bbox=BBOX, **kw),
        "bins": lambda: sst.plot_barcode_overlay(
            "t", polygons_gdf, rgb_image, overlapping, joined, bbox=BBOX, figsize=(3, 3), **kw
        ),
        "transcripts": lambda: sst.plot_transcripts(
            "t", polygons_gdf, rgb_image, transcripts, bbox=BBOX, figsize=(3, 3), **kw
        ),
        "by_obs": lambda: sst.plot_by_obs("t", polygons_gdf, rgb_image, cells, bbox=BBOX, **kw),
        "gene": lambda: sst.plot_gene_overlay(
            polygons_gdf, rgb_image, cells, "Gene0", bbox=BBOX, figsize=(3, 3), **kw
        ),
        "gene pair": lambda: sst.plot_gene_overlay(
            polygons_gdf, rgb_image, cells, "Gene0", second_gene="Gene1", bbox=BBOX,
            figsize=(3, 3), **kw,
        ),
    }  # fmt: skip
    for name, call in calls.items():
        limits = _y_limits_of_saved_plots(monkeypatch, call)
        main = limits[:1]  # not the double-staining key
        for low_high in main:
            assert (low_high[0] > low_high[1]) == (y_direction == "down"), (name, low_high)
        if name in ("transcripts", "by_obs", "gene"):
            assert sorted(limits[0]) == [BBOX[1], BBOX[3]], name  # still cut at the bbox


def test_y_direction_is_checked(polygons_gdf, rgb_image):
    with pytest.raises(ValueError, match="'down' or 'up'"):
        sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, y_direction="flipped")


def test_image_top_row_is_drawn_at_the_top(polygons_gdf):
    """With y down, row 0 of the image (y = 0) is at the top of the plot."""
    img = np.zeros((100, 100, 3), np.uint8)
    img[:10] = 255  # a white band at the top of the image (rows 0-9)
    fig, ax = plt.subplots()
    from spatial_sc_tools.plots import _draw_image_and_polygons, _finish_axes

    _draw_image_and_polygons(ax, img, polygons_gdf.iloc[:0], None, "tab20", background_alpha=1)
    _finish_axes(ax, "t", y_direction="down")
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    box = ax.get_window_extent()  # display coordinates, y from the bottom of the figure
    h = pixels.shape[0]
    top_row = pixels[int(h - box.y1) + 3, int(box.x0 + box.width / 2)]
    bottom_row = pixels[int(h - box.y0) - 3, int(box.x0 + box.width / 2)]
    assert top_row.mean() > 200 and bottom_row.mean() < 50


# ---------------------------------------------------------------- crop map, subdivide plot


def test_plot_crop_locations(tmp_path, rgb_image, monkeypatch):
    from spatial_sc_tools.crops import _save_crops

    tifffile.imwrite(tmp_path / "slide.tif", rgb_image, photometric="rgb")
    _save_crops(
        rgb_image, [(10, 60, 20, 80), (100, 150, 0, 40)], sst.CROPS_SUBDIR, "slide.tif", "test"
    )
    sst.make_composite_image(rgb_image[..., 0], output_name="comp.tif")  # not a crop of slide
    figures = []
    monkeypatch.setattr(
        "spatial_sc_tools.plots._save_or_show", lambda fig, *a, **k: figures.append(fig)
    )
    table = sst.plot_crop_locations(
        "slide.tif", extra_boxes=[("region", (0, 0, 10, 10))], figsize=(3, 3)
    )
    assert list(table.index) == [1, 2]
    offsets = table[["crop_x", "crop_y", "crop_width", "crop_height"]].to_numpy().tolist()
    assert offsets == [[20, 10, 60, 50], [0, 100, 40, 50]]
    ax = figures[0].axes[0]
    assert len(ax.patches) == 3  # two crops and the extra region
    assert ax.get_ylim() == (200, 0)  # y down by default
    assert [t.get_text() for t in ax.texts] == ["1", "2", "region"]


def test_plot_crop_locations_without_crops(tmp_path, rgb_image, monkeypatch):
    tifffile.imwrite(tmp_path / "slide.tif", rgb_image, photometric="rgb")
    monkeypatch.setattr("spatial_sc_tools.plots._save_or_show", lambda *a, **k: None)
    assert sst.plot_crop_locations("slide.tif").empty


@pytest.mark.parametrize("y_direction", ["down", "up"])
def test_subdivide_overlaps_plot(monkeypatch, y_direction):
    from shapely.geometry import box as square

    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    kw = {} if y_direction == "down" else {"y_direction": "up"}
    sst.subdivide_overlaps([("a", square(0, 0, 10, 10)), ("b", square(5, 0, 15, 10))],
                           figsize=(4, 3), **kw)  # fmt: skip
    (fig,) = shown
    assert tuple(fig.get_size_inches()) == (4, 3)
    low, high = fig.axes[0].get_ylim()
    assert (low > high) == (y_direction == "down")


def test_every_plot_cut_at_the_bbox(monkeypatch, polygons_gdf, rgb_image, assigned, cells):
    """A polygon crossing the bbox edge (ID_2 reaches x, y = 100) is drawn only up to it."""
    _, joined, overlapping = assigned
    bbox = (0, 0, 80, 80)
    transcripts = pd.DataFrame({"x": [10.0, 70.0], "y": [10.0, 70.0], "gene": ["A", "B"]})
    views = []

    def keep(fig, *args, **kwargs):
        ax = fig.axes[0]
        views.append((sorted(ax.get_xlim()), sorted(ax.get_ylim())))
        plt.close(fig)

    monkeypatch.setattr("spatial_sc_tools.plots._save_or_show", keep)
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, bbox=bbox)
    sst.plot_barcode_overlay("t", polygons_gdf, rgb_image, overlapping, joined, bbox=bbox,
                             figsize=(3, 3))  # fmt: skip
    sst.plot_transcripts("t", polygons_gdf, rgb_image, transcripts, bbox=bbox, figsize=(3, 3))
    sst.plot_by_obs("t", polygons_gdf, rgb_image, cells, bbox=bbox)
    sst.plot_gene_overlay(polygons_gdf, rgb_image, cells, "Gene0", bbox=bbox, figsize=(3, 3))
    assert views == [([0, 80], [0, 80])] * 5


@pytest.mark.parametrize(
    "bbox, inside",
    [
        ((150, 150, 260, 240), (150, 150, 200, 200)),  # past the right and bottom edges
        ((-30, -20, 60, 50), (0, 0, 60, 50)),  # a negative corner
        ((300, 300, 400, 400), None),  # entirely outside the 200 x 200 image
    ],
)
def test_every_plot_shows_the_image_in_place_at_its_edge(
    monkeypatch, polygons_gdf, rgb_image, assigned, cells, bbox, inside
):
    """A bbox reaching past the image: only the part inside is shown, at its own position;
    the view is the bbox."""
    _, joined, overlapping = assigned
    transcripts = pd.DataFrame({"x": [10.0, 70.0], "y": [10.0, 70.0], "gene": ["A", "B"]})
    shown = []

    def keep(fig, *args, **kwargs):
        ax = fig.axes[0]
        images = [(np.asarray(im.get_array()), im.get_extent()) for im in ax.images]
        shown.append((images, sorted(ax.get_xlim()), sorted(ax.get_ylim())))
        plt.close(fig)

    monkeypatch.setattr("spatial_sc_tools.plots._save_or_show", keep)
    sst.plot_overlay_filtered("t", polygons_gdf, rgb_image, bbox=bbox)
    sst.plot_barcode_overlay("t", polygons_gdf, rgb_image, overlapping, joined, bbox=bbox,
                             figsize=(3, 3))  # fmt: skip
    sst.plot_transcripts("t", polygons_gdf, rgb_image, transcripts, bbox=bbox, figsize=(3, 3))
    sst.plot_by_obs("t", polygons_gdf, rgb_image, cells, bbox=bbox)
    sst.plot_gene_overlay(polygons_gdf, rgb_image, cells, "Gene0", bbox=bbox, figsize=(3, 3))
    assert len(shown) == 5
    for images, xlim, ylim in shown:
        assert (xlim, ylim) == ([bbox[0], bbox[2]], [bbox[1], bbox[3]])
        if inside is None:
            assert images == []
            continue
        ((array, extent),) = images
        x0, y0, x1, y1 = inside
        assert list(extent) == [x0, x1, y0, y1]  # origin="lower": (left, right, bottom, top)
        np.testing.assert_array_equal(array, rgb_image[y0:y1, x0:x1])


@pytest.mark.parametrize("kind", ["uint8 RGB", "uint16 RGB", "uint16 grey", "uint16 5 channels"])
def test_every_plot_shows_images_that_are_not_8_bit(
    monkeypatch, polygons_gdf, rgb_image, assigned, cells, kind
):
    """16-bit RGB images are stretched between their 1st and 99th percentiles, as in the
    editor. 8-bit images are shown exactly as they are; images with other channels show their
    first one."""
    rng = np.random.default_rng(0)
    image = {
        "uint8 RGB": rgb_image,
        "uint16 RGB": rng.integers(0, 4000, (200, 200, 3), dtype=np.uint16),
        "uint16 grey": rng.integers(0, 4000, (200, 200), dtype=np.uint16),
        "uint16 5 channels": rng.integers(0, 4000, (200, 200, 5), dtype=np.uint16),
    }[kind]
    _, joined, overlapping = assigned
    transcripts = pd.DataFrame({"x": [10.0, 70.0], "y": [10.0, 70.0], "gene": ["A", "B"]})
    shown = []

    def keep(fig, *args, **kwargs):
        shown.append(np.asarray(fig.axes[0].images[0].get_array()))
        plt.close(fig)

    monkeypatch.setattr("spatial_sc_tools.plots._save_or_show", keep)
    sst.plot_overlay_filtered("t", polygons_gdf, image, bbox=BBOX)
    sst.plot_barcode_overlay("t", polygons_gdf, image, overlapping, joined, bbox=BBOX,
                             figsize=(3, 3))  # fmt: skip
    sst.plot_transcripts("t", polygons_gdf, image, transcripts, bbox=BBOX, figsize=(3, 3))
    sst.plot_by_obs("t", polygons_gdf, image, cells, bbox=BBOX)
    sst.plot_gene_overlay(polygons_gdf, image, cells, "Gene0", bbox=BBOX, figsize=(3, 3))
    assert len(shown) == 5
    region = image[BBOX[1] : BBOX[3], BBOX[0] : BBOX[2]]
    for array in shown:
        if kind == "uint8 RGB":
            np.testing.assert_array_equal(array, region)  # as it is
            continue
        assert array.dtype.kind == "f" and array.min() >= 0 and array.max() <= 1
        assert 0.4 < float(array.mean()) < 0.6  # stretched, not white
        assert array.shape == (region.shape[:2] if kind != "uint16 RGB" else region.shape)


@pytest.mark.parametrize(
    "given", [{"vmax": 3}, {"vmin": 1}, {"second_vmax": 2, "second_gene": "Gene1"}]
)
def test_gene_overlay_one_colour_limit_alone_ignored_with_a_warning(
    polygons_gdf, rgb_image, cells, given
):
    with pytest.warns(UserWarning, match="only one of .* was given; .* ignored"):
        fig, _ = sst.plot_gene_overlay(polygons_gdf, rgb_image, cells, "Gene0", **given)
    plt.close(fig)


def test_gene_overlay_both_colour_limits_no_warning(polygons_gdf, rgb_image, cells):
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig, _ = sst.plot_gene_overlay(polygons_gdf, rgb_image, cells, "Gene0", vmin=0, vmax=3)
    plt.close(fig)
    assert not any("only one of" in str(w.message) for w in caught)
