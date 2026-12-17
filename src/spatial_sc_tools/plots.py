"""Plots on the tissue image: polygons, Visium bins, clusters (any obs category), genes.

Plotting functions show the figure, or save it when ``output_name`` is given: the file goes
into ``subdir`` of the project directory (created if needed; each function has its own
default subfolder). See "Argument order in plotting functions" in OVERVIEW.md.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.sparse import issparse
from shapely.errors import GEOSException
from shapely.geometry import box

from ._utils import PathLike, require_geodataframe
from .config import (
    BIN_OVERLAYS_SUBDIR,
    CLUSTER_OVERLAYS_SUBDIR,
    CROPS_SUBDIR,
    GENE_OVERLAYS_SUBDIR,
    OVERLAY_PLOTS_SUBDIR,
    TRANSCRIPT_PLOTS_SUBDIR,
    _output_file,
    project_path,
)
from .images import _check_y_direction, _crop_image, _display_ready, _orient_y, read_thumbnail

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Shared helpers: regions, drawing
# ----------------------------------------------------------------------


def zoom_bbox(bbox, zoom):
    """A bbox ``zoom`` times smaller (``zoom`` > 1) or larger (< 1), around the same centre.

    Parameters
    ----------
    bbox
        (xmin, ymin, xmax, ymax).
    zoom
        Magnification: 2 gives a box of half the width and height (a closer look), 0.5
        one of twice the width and height. Positive.

    Returns
    -------
    tuple
        (xmin, ymin, xmax, ymax), rounded to whole pixels.
    """
    if not zoom > 0:
        raise ValueError(f"zoom must be positive, not {zoom!r}")
    xmin, ymin, xmax, ymax = bbox
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    half_w, half_h = (xmax - xmin) / (2 * zoom), (ymax - ymin) / (2 * zoom)
    return (
        round(cx - half_w),
        round(cy - half_h),
        round(cx + half_w),
        round(cy + half_h),
    )


def _bbox_polygon(bbox):
    """Shapely rectangle for a (xmin, ymin, xmax, ymax) bbox."""
    return box(*bbox)


def _filter_to_bbox(gdf, bbox=None):
    """Rows of a GeoDataFrame whose geometry intersects ``bbox`` (all rows if bbox is None).

    Uses the spatial index, so it stays fast for many polygons. Row order is preserved.
    """
    if bbox is None:
        return gdf
    hits = gdf.sindex.query(_bbox_polygon(bbox), predicate="intersects")
    return gdf.iloc[np.sort(hits)]


def _points_within_bbox(points_gdf, bbox=None):
    """Rows of a GeoDataFrame of Points that lie strictly inside ``bbox``.

    Same result as ``geometry.within(_bbox_polygon(bbox))``, but compares coordinates
    directly, which is much faster for millions of bins.
    """
    if bbox is None:
        return points_gdf
    x_min, y_min, x_max, y_max = bbox
    x = points_gdf.geometry.x
    y = points_gdf.geometry.y
    return points_gdf[(x > x_min) & (x < x_max) & (y > y_min) & (y < y_max)]


def _show_image(ax, img, bbox, background_alpha):
    """Show the ``bbox`` region of ``img`` on ``ax``, in original-image coordinates. Only the
    part inside the image is shown (a bbox reaching past its edges leaves that area blank).
    8-bit images are shown as they are; others (eg 16-bit) stretched between the 0.1th and
    99.9th percentiles of the region (:func:`_display_ready`, as in the widgets)."""
    if isinstance(img, _RotatedImage):  # a rotated view: already turned and display-ready
        ax.imshow(
            img.rgba, origin="lower", extent=[0, img.width, 0, img.height], alpha=background_alpha
        )
        return
    region, extent = _crop_image(img, bbox)
    if region.size:
        ax.imshow(
            _display_ready(region), cmap="gray", origin="lower", extent=extent,
            alpha=background_alpha,
        )  # fmt: skip


def _draw_image_and_polygons(
    ax,
    img,
    gdf,
    bbox,
    cmap,
    alpha=0.5,
    edge_color="black",
    edge_width=1.0,
    edge_alpha=None,
    background_alpha=0.5,
):
    """Show the ``bbox`` region of ``img`` on ``ax`` and draw the polygons inside it.

    Fill and outlines are drawn separately so that each has its own opacity
    (``edge_alpha=None`` uses ``alpha``). ``edge_color="none"`` draws no outlines. The view is
    cut at the bbox: polygons crossing its edge are drawn only up to it (as in every plot).
    """
    _show_image(ax, img, bbox, background_alpha)
    if bbox is not None:  # set before drawing: no autoscaling to polygons sticking out
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
    polygons = _filter_to_bbox(gdf, bbox)
    if polygons.empty:
        return
    polygons.plot(ax=ax, cmap=cmap, alpha=alpha, edgecolor="none")
    if edge_color != "none":
        polygons.boundary.plot(
            ax=ax,
            color=edge_color,
            linewidth=edge_width,
            alpha=alpha if edge_alpha is None else edge_alpha,
        )


def _finish_axes(ax, title, grid=True, show_axes=True, y_direction="up"):
    """Set the title, grid lines, either pixel-coordinate labels or no axes at all, and the
    direction of the y axis (see _orient_y)."""
    _orient_y(ax, y_direction)
    ax.set_title(title)
    ax.grid(grid)
    if show_axes:
        ax.set_xlabel("X (Pixel Coordinate)")
        ax.set_ylabel("Y (Pixel Coordinate)")
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)


# ----------------------------------------------------------------------
# Rotated views (rotation=, rotation_fit=, rotation_pad=)
# ----------------------------------------------------------------------


ROTATION_FITS = ("bbox", "cells")


def _check_rotation(rotation, rotation_fit, rotation_pad):
    """Validate the rotation options; True if the view is to be rotated."""
    if rotation_fit not in ROTATION_FITS:
        raise ValueError(f"rotation_fit must be one of {ROTATION_FITS}, not {rotation_fit!r}")
    if not np.isfinite(rotation):
        raise ValueError(f"rotation must be a finite number of degrees, not {rotation!r}")
    if rotation_pad < 0:
        raise ValueError(f"rotation_pad must be 0 or more pixels, not {rotation_pad!r}")
    return rotation % 360 != 0


class _RotatedImage:
    """The image of a rotated view: an RGBA array covering (0, 0, width, height) in window
    coordinates, possibly at a coarser step (one array pixel = several window pixels).
    Transparent where the window reaches past the image. Recognised by :func:`_show_image`."""

    def __init__(self, rgba, width, height):
        self.rgba, self.width, self.height = rgba, width, height


class _RotatedView:
    """A window of the image turned by ``angle`` degrees counter-clockwise on screen.

    Coordinates in the view ("window coordinates") run from (0, 0) to (width, height) in
    pixels of the original image, x right and y down. ``to_view`` and ``to_original`` convert
    between them and original-image coordinates.
    """

    def __init__(self, img, gdf, bbox, angle, fit, pad):
        from math import ceil

        from .images import MAX_DISPLAY_PX

        self.angle = angle
        t = np.deg2rad(angle)
        self.cos, self.sin = float(np.round(np.cos(t), 12)), float(np.round(np.sin(t), 12))
        self.right_angle = angle % 90 == 0
        if bbox is None:  # the whole image: read one pixel to learn its size
            _, (_, width, _, height) = _crop_image(img, None, max_px=1)
            bbox = (0, 0, width, height)
        x0, y0, x1, y1 = bbox
        self.cx, self.cy = (x0 + x1) / 2, (y0 + y1) / 2

        # The window, in coordinates turned about the bbox centre ("q" below).
        if fit == "cells":
            cells = _filter_to_bbox(gdf, bbox)
            if cells.empty:
                raise ValueError("rotation_fit='cells': no polygon of gdf lies in the bbox.")
            qb = self._turn(cells.geometry).total_bounds
            qx0, qy0, qx1, qy1 = qb[0] - pad, qb[1] - pad, qb[2] + pad, qb[3] + pad
        else:
            qx, qy = self._turn_xy(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]))
            qx0, qy0, qx1, qy1 = qx.min(), qy.min(), qx.max(), qy.max()
        if self.right_angle:  # snap to whole source pixels: the image is then copied exactly
            sx, sy = self._unturn_xy(np.array([qx0, qx1]), np.array([qy0, qy1]))
            sx0, sx1 = np.floor(sx.min()), np.ceil(sx.max())
            sy0, sy1 = np.floor(sy.min()), np.ceil(sy.max())
            qx, qy = self._turn_xy(np.array([sx0, sx1]), np.array([sy0, sy1]))
            qx0, qy0, qx1, qy1 = qx.min(), qy.min(), qx.max(), qy.max()
        self.qx0, self.qy0 = qx0, qy0
        self.width, self.height = qx1 - qx0, qy1 - qy0
        self.bbox = (0.0, 0.0, self.width, self.height)

        # Image: only the source region under the window is read (downsampled like any view
        # larger than MAX_DISPLAY_PX), then turned into the window.
        step = max(1, ceil(max(self.width, self.height) / MAX_DISPLAY_PX))
        wx, wy = self.to_original(
            np.array([0, self.width, self.width, 0]), np.array([0, 0, self.height, self.height])
        )
        self.source_bbox = (wx.min(), wy.min(), wx.max(), wy.max())  # what the window shows
        margin = 0 if self.right_angle else 2 * step  # room for the interpolation
        src = (
            int(np.floor(wx.min())) - margin, int(np.floor(wy.min())) - margin,
            int(np.ceil(wx.max())) + margin, int(np.ceil(wy.max())) + margin,
        )  # fmt: skip
        max_px = ceil(max(src[2] - src[0], src[3] - src[1]) / step)
        region, extent = _crop_image(img, src, max_px=max_px)
        out_w, out_h = max(1, ceil(self.width / step)), max(1, ceil(self.height / step))
        # the array covers out_w * step by out_h * step (at most one step more than the window)
        self.image = _RotatedImage(
            self._warp(region, extent, step, out_w, out_h), out_w * step, out_h * step
        )

    # --- coordinates
    def _turn_xy(self, x, y):
        """Original -> turned about the bbox centre (counter-clockwise on screen, y down)."""
        dx, dy = np.asarray(x, float) - self.cx, np.asarray(y, float) - self.cy
        return self.cos * dx + self.sin * dy, -self.sin * dx + self.cos * dy

    def _unturn_xy(self, qx, qy):
        qx, qy = np.asarray(qx, float), np.asarray(qy, float)
        return self.cx + self.cos * qx - self.sin * qy, self.cy + self.sin * qx + self.cos * qy

    def _turn(self, geoseries):
        c, s = self.cos, self.sin
        return geoseries.affine_transform(
            [c, s, -s, c, -c * self.cx - s * self.cy, s * self.cx - c * self.cy]
        )

    def to_view(self, x, y):
        qx, qy = self._turn_xy(x, y)
        return qx - self.qx0, qy - self.qy0

    def to_original(self, u, v):
        return self._unturn_xy(np.asarray(u, float) + self.qx0, np.asarray(v, float) + self.qy0)

    def geodataframe(self, gdf):
        """A copy of ``gdf`` (polygons or points) in window coordinates."""
        out = gdf.copy()
        out[out.geometry.name] = self._turn(out.geometry).translate(-self.qx0, -self.qy0)
        return out

    def table(self, df, x="x", y="y"):
        """A copy of a table with ``x``, ``y`` columns, in window coordinates."""
        out = df.copy()
        out[x], out[y] = self.to_view(df[x].to_numpy(), df[y].to_numpy())
        return out

    # --- image
    def _warp(self, region, extent, step, out_w, out_h):
        """Turn the source region into the window: RGBA floats, transparent outside the image."""
        from PIL import Image

        shown = _display_ready(region)
        if shown.dtype == np.uint8:
            shown = shown.astype(np.float32) / 255
        if shown.ndim == 2:
            shown = np.repeat(shown[..., None], 3, axis=2)
        channels = [shown[..., k].astype(np.float32) for k in range(shown.shape[2])]
        if len(channels) == 3:
            channels.append(np.ones_like(channels[0]))  # alpha: 1 inside the image
        ex0, ey0 = extent[0], extent[2]
        src_step = (extent[1] - extent[0]) / max(region.shape[1], 1) if region.size else 1
        # Output pixel (X, Y) -> window (X * step, Y * step) -> original -> source array.
        c, s, k = self.cos, self.sin, step / src_step
        coeffs = (
            c * k, -s * k, (self.cx + c * self.qx0 - s * self.qy0 - ex0) / src_step,
            s * k, c * k, (self.cy + s * self.qx0 + c * self.qy0 - ey0) / src_step,
        )  # fmt: skip
        exact = self.right_angle and k == 1
        resample = Image.Resampling.NEAREST if exact else Image.Resampling.BICUBIC
        if not region.size:
            return np.zeros((out_h, out_w, 4), np.float32)
        warped = [
            np.asarray(
                Image.fromarray(ch).transform(
                    (out_w, out_h), Image.Transform.AFFINE, coeffs, resample=resample, fillcolor=0
                )
            )
            for ch in channels
        ]
        return np.clip(np.dstack(warped), 0, 1)

    # --- axes
    def finish_axes(self, ax, grid, show_axes):
        """Axis ticks for a rotated view: original-image coordinates.

        Multiples of 90 degrees: each axis runs along one original axis, so its ticks give that
        coordinate. Other angles: with ``grid`` and ``show_axes`` both on, each tick gives the
        original (x, y) where its grid line meets the axis; otherwise both are switched off.
        """
        from matplotlib.ticker import FuncFormatter, MaxNLocator

        if not (grid and show_axes):
            return
        if self.right_angle:
            # along the window's x axis the original coordinate that changes is x if cos != 0
            names = ("X", "Y") if abs(self.cos) > 0.5 else ("Y", "X")
            for axis, along, name in ((ax.xaxis, "u", names[0]), (ax.yaxis, "v", names[1])):

                def label(value, _pos, along=along, name=name):
                    u, v = (value, 0.0) if along == "u" else (0.0, value)
                    x, y = self.to_original(u, v)
                    return f"{float(x if name == 'X' else y):.0f}"

                axis.set_major_formatter(FuncFormatter(label))
                # ticks at round original values
                lo, hi = sorted(ax.get_xlim() if along == "u" else ax.get_ylim())
                ends = [float(label(w, 0)) for w in (lo, hi)]
                values = MaxNLocator().tick_values(min(ends), max(ends))
                slope = (ends[1] - ends[0]) / (
                    hi - lo
                )  # +1 or -1: original pixels per window pixel
                ticks = sorted(lo + (val - ends[0]) / slope for val in values)
                (ax.set_xticks if along == "u" else ax.set_yticks)(
                    [w for w in ticks if lo - 1e-6 <= w <= hi + 1e-6]
                )
            ax.set_xlabel(f"{names[0]} (Pixel Coordinate)")
            ax.set_ylabel(f"{names[1]} (Pixel Coordinate)")
            return

        def x_label(value, _pos):
            v = max(ax.get_ylim())  # the x axis sits at the bottom (y down) or top (y up) edge
            v = v if ax.yaxis_inverted() else min(ax.get_ylim())
            x, y = self.to_original(value, v)
            return f"{float(x):.0f}\n{float(y):.0f}"

        def y_label(value, _pos):
            x, y = self.to_original(min(ax.get_xlim()), value)
            return f"{float(x):.0f}, {float(y):.0f}"

        ax.xaxis.set_major_formatter(FuncFormatter(x_label))
        ax.yaxis.set_major_formatter(FuncFormatter(y_label))
        ax.set_xlabel("original x, y where the grid line meets the axis")
        ax.set_ylabel("original x, y where the grid line meets the axis")


def _start_rotation(
    func_name, img, gdf, bbox, rotation, rotation_fit, rotation_pad, y_direction, grid, show_axes
):
    """The rotated view for a plotting function, or None without rotation.

    Returns (view, img, gdf, bbox, grid, show_axes): with rotation, the image, polygons and bbox
    of the view (window coordinates) and the grid/axes settings to use.
    """
    if not _check_rotation(rotation, rotation_fit, rotation_pad):
        return None, img, gdf, bbox, grid, show_axes
    _check_y_direction(y_direction)
    grid, show_axes = _rotation_axes_settings(rotation, grid, show_axes, func_name)
    # counter-clockwise on screen: with the y axis pointing up the picture is mirrored, so the
    # data are turned the other way
    angle = rotation if y_direction == "down" else -rotation
    view = _RotatedView(img, gdf, bbox, angle, rotation_fit, rotation_pad)
    return view, view.image, view.geodataframe(gdf), view.bbox, grid, show_axes


def _rotation_axes_settings(rotation, grid, show_axes, func_name):
    """Grid and axes for a rotation that is not a multiple of 90 degrees: both on (ticks give
    original coordinates) or both off; a single one is switched off, with a warning."""
    if rotation % 90 == 0 or grid == show_axes:
        return grid, show_axes
    warnings.warn(
        f"{func_name}: with rotation={rotation} (not a multiple of 90 degrees), grid lines and "
        "axis ticks are shown only together (grid=True, show_axes=True: each tick gives the "
        "original x, y where its grid line meets the axis), so both are switched off.",
        stacklevel=4,
    )
    return False, False


def _split_barcodes(result_spatial_join, overlapping_barcodes, bbox=None):
    """Split the output of assign_bins_to_polygons() into three groups of bins.

    Returns
    -------
    assigned, unassigned, overlapping : GeoDataFrame
        Bins inside a polygon, bins outside all polygons, and assigned bins that were
        inside more than one polygon. Each is limited to ``bbox`` if given.
    """
    is_assigned = result_spatial_join["index_right"].notna()
    assigned = _points_within_bbox(result_spatial_join[is_assigned], bbox)
    unassigned = _points_within_bbox(result_spatial_join[~is_assigned], bbox)
    overlapping = assigned[assigned.index.isin(overlapping_barcodes)]
    return assigned, unassigned, overlapping


# ----------------------------------------------------------------------
# Saving figures
# ----------------------------------------------------------------------


def _save_or_show(
    fig,
    output_name: PathLike | None,
    subdir: PathLike,
    dpi: float | None = None,
    close: bool = False,
) -> Path | None:
    """Save ``fig`` as ``<project>/<subdir>/<output_name>`` if ``output_name`` is given,
    otherwise show it.

    Missing folders are created. An absolute ``subdir`` or ``output_name`` is used as given.

    Parameters
    ----------
    dpi
        Resolution of the saved file; None uses matplotlib's default.
    close
        Close the figure after saving, so it is not also displayed in the notebook.

    Returns
    -------
    The path the figure was saved to, or None if it was shown instead.
    """
    if output_name is None:
        plt.show()
        return None
    path = _output_file(output_name, subdir)
    fig.savefig(path, bbox_inches="tight", dpi=dpi if dpi is not None else "figure")
    logger.info("Saved figure: %s", path)
    if close:
        plt.close(fig)
    return path


# ----------------------------------------------------------------------
# Colours
# ----------------------------------------------------------------------


# Colours for categories (clusters), in order: scanpy's default category colours (the first 12
# of its 20-colour palette), then 30 distinct named colours for larger numbers of categories.
DEFAULT_CLUSTER_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#279e68",
    "#d62728",
    "#aa40fc",
    "#8c564b",
    "#e377c2",
    "#b5bd61",
    "#17becf",
    "#aec7e8",
    "#ffbb78",
    "#98df8a",
    "#7f0000",
    "#808000",
    "#483d8b",
    "#008000",
    "#bc8f8f",
    "#008b8b",
    "#4682b4",
    "#000080",
    "#d2691e",
    "#9acd32",
    "#8fbc8f",
    "#800080",
    "#b03060",
    "#ff4500",
    "#ffa500",
    "#ffff00",
    "#00ff00",
    "#8a2be2",
    "#00ff7f",
    "#dc143c",
    "#00ffff",
    "#0000ff",
    "#ff00ff",
    "#1e90ff",
    "#f0e68c",
    "#90ee90",
    "#add8e6",
    "#ff1493",
    "#7b68ee",
    "#ee82ee",
]

# Gene expression colours: black (no expression) to bright green (highest), like a
# fluorescence image. For double staining, the second gene goes from black to red.
BLACK_GREEN = LinearSegmentedColormap.from_list("black_green", ["black", "#00ff00"])
DOUBLE_STAIN_COLORS = ("#00ff00", "#ff0000")


def _category_colors(n_categories: int, color_list=None) -> list:
    """One colour per category: ``color_list`` first (default: DEFAULT_CLUSTER_COLORS),
    extended with the default palette's other colours if it is too short (and with
    matplotlib's "tab20" colours, repeated, beyond that)."""
    colors = list(DEFAULT_CLUSTER_COLORS if color_list is None else color_list)
    if len(colors) < n_categories:
        colors += [c for c in DEFAULT_CLUSTER_COLORS if c not in colors]
    while len(colors) < n_categories:
        colors += list(plt.cm.tab20.colors)
    return colors[:n_categories]


def _categorical_cmap(n_categories: int, color_list=None) -> ListedColormap:
    """Colormap with one colour per category (see :func:`_category_colors`)."""
    return ListedColormap(_category_colors(n_categories, color_list), name="custom_cmap")


def _default_tab20_cmap() -> ListedColormap:
    """The package's default colormap for polygons: matplotlib's "tab20" colours."""
    return ListedColormap(plt.cm.tab20.colors)


# ----------------------------------------------------------------------
# Polygons
# ----------------------------------------------------------------------


def plot_crop_locations(
    img,
    *,
    crops_subdir: PathLike = CROPS_SUBDIR,
    output_name=None,
    subdir=OVERLAY_PLOTS_SUBDIR,
    figsize=(10, 10),
    extra_boxes=None,
    box_color="red",
    show_labels=True,
    max_px=2000,
    background_alpha=1,
    y_direction="down",
):
    """The whole image, small, with the crops made from it outlined and numbered.

    The crops are those listed in the crop manifests in `crops_subdir` with this image as
    their source (made with :func:`launch_image_slicer`); composites, which cover the whole
    image, are not drawn, nor are crops whose original is not known (see
    :func:`list_orphan_crops`).

    Parameters
    ----------
    img
        Path of the original image (relative: inside the project directory). Its file name
        is looked up in the manifests; the picture is read from its pyramid (little memory).
    crops_subdir
        Folder of the crops and their manifests. Default ``"processed microscopy images"``.
    output_name, subdir
        File name to save to, in `subdir` (default ``"Overlay plots"``), at 300 dpi; None
        shows the plot.
    figsize
        Figure size in inches.
    extra_boxes
        Other regions to outline too (dashed), eg ``draw_bboxes`` regions:
        ``[(name, (xmin, ymin, xmax, ymax)), ...]`` in the image's pixels.
    box_color
        Colour of the crop outlines and numbers.
    show_labels
        Number the crops (the numbers are the rows of the table returned).
    max_px
        Longest side of the picture (pixels read from the file).
    background_alpha
        Opacity of the image.
    y_direction
        ``"down"`` (default): as in ImageJ and image viewers; ``"up"``: upside down.

    Returns
    -------
    pandas.DataFrame
        One row per crop, numbered from 1 as in the plot: ``filename``, ``crop_x``,
        ``crop_y`` (the offset), ``crop_width``, ``crop_height``, ``crop_mode``, ``date``.
    """
    from matplotlib.patches import Rectangle

    from .crops import _crop_table

    _check_y_direction(y_direction)
    path = project_path(img)
    table = _crop_table(path.name, crops_subdir)

    thumb, height, width = read_thumbnail(path, max_px=max_px)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(
        _display_ready(thumb), cmap="gray", extent=[0, width, height, 0], alpha=background_alpha
    )
    for number, row in table.iterrows():
        x, y, w, h = row["crop_x"], row["crop_y"], row["crop_width"], row["crop_height"]
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=box_color, linewidth=1.5))
        if show_labels:
            ax.text(
                x, y, str(number), color=box_color, fontsize=9, ha="left", va="top",
                bbox=dict(facecolor="black", alpha=0.4, pad=1, edgecolor="none"),
            )  # fmt: skip
    for name, (x0, y0, x1, y1) in extra_boxes or []:
        ax.add_patch(
            Rectangle(
                (x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=box_color, linewidth=1.2,
                linestyle="--",
            )
        )  # fmt: skip
        ax.text(x0, y1, str(name), color=box_color, fontsize=8, ha="left", va="bottom")
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_title(f"{path.name}: {width} x {height} px, {len(table)} crop(s)", fontsize=10)
    _orient_y(ax, y_direction)
    _save_or_show(fig, output_name, subdir, dpi=300)
    return table


def plot_overlay_filtered(
    title,
    gdf,
    img,
    *,
    bbox=None,
    output_name=None,
    subdir=OVERLAY_PLOTS_SUBDIR,
    figsize=(8, 8),
    cmap=None,
    alpha=0.7,
    edge_color="black",
    edge_width=1.0,
    edge_alpha=None,
    background_alpha=0.5,
    grid=True,
    show_axes=True,
    y_direction="down",
    rotation=0,
    rotation_fit="bbox",
    rotation_pad=0,
):
    """Draw the polygons on top of the image, in original-image coordinates.

    Arguments after ``img`` must be given by name, e.g. ``bbox=bbox``.

    Parameters
    ----------
    title
        Plot title.
    gdf
        GeoDataFrame of polygons.
    img
        Tissue image: path to the TIFF file, or an array (numpy or from :func:`open_image`).
    bbox
        (xmin, ymin, xmax, ymax) region to show; None for the whole image.
    output_name
        File name to save to (in ``subdir``), at 300 dpi; None shows the plot.
    subdir
        Folder to save in, inside the project directory (see :func:`set_project_dir`);
        created if missing. Default ``"Overlay plots"``.
    figsize
        Figure size in inches.
    cmap
        Colormap for the polygons; default: matplotlib's "tab20" colours.
    alpha
        Opacity of the polygon fill.
    edge_color
        Colour of the polygon outlines, e.g. ``"yellow"``; ``"none"`` draws no outlines.
    edge_width
        Line width of the outlines, in points.
    edge_alpha
        Opacity of the outlines; None uses ``alpha``.
    background_alpha
        Opacity of the tissue image.
    grid
        Draw grid lines.
    show_axes
        Show the axis ticks, labels and frame. False gives a clean figure, e.g. for a paper.
    y_direction
        ``"down"`` (default): y grows downwards, as in ImageJ, image viewers and the widgets,
        so the image looks as in the file. ``"up"``: y grows upwards (the image appears upside
        down). Only the axis is flipped:
        image, polygons and points keep their coordinates and stay aligned.
    rotation
        Turn the view by this many degrees, counter-clockwise on screen (eg ``-90``: a quarter
        turn clockwise); 0 (default) does not turn it. See ``rotation_fit`` for the region
        shown. The image is turned exactly for multiples of 90 degrees and resampled (bicubic)
        otherwise. Ticks then give original-image coordinates; at other angles grid lines and
        ticks are shown only together (each tick: the original x, y where its grid line meets
        the axis), so if only one of ``grid`` and ``show_axes`` is on, both are switched off.
    rotation_fit
        Region shown when rotated: ``"bbox"`` (default) the whole bbox (the whole image if
        ``bbox`` is None), turned, in an upright frame around it, so at other angles than
        multiples of 90 degrees the corners show tissue beyond the bbox; ``"cells"``: an upright
        frame around the polygons that touch the bbox, turned, plus ``rotation_pad``.
    rotation_pad
        Margin in pixels around the polygons with ``rotation_fit="cells"`` (default 0).
    """
    require_geodataframe(gdf)
    view, img, gdf, bbox, grid, show_axes = _start_rotation(
        "plot_overlay_filtered",
        img,
        gdf,
        bbox,
        rotation,
        rotation_fit,
        rotation_pad,
        y_direction,
        grid,
        show_axes,
    )
    cmap = _default_tab20_cmap() if cmap is None else cmap
    fig, ax = plt.subplots(figsize=figsize)
    _draw_image_and_polygons(
        ax, img, gdf, bbox, cmap, alpha, edge_color, edge_width, edge_alpha, background_alpha
    )
    _finish_axes(ax, title, grid, show_axes, y_direction)
    if view is not None:
        view.finish_axes(ax, grid, show_axes)
    _save_or_show(fig, output_name, subdir, dpi=300)


# ----------------------------------------------------------------------
# Visium bins
# ----------------------------------------------------------------------


# Marker sizes (points²) used when bin size shows the gene count.
_MIN_MARKER_SIZE = 10
_MARKER_SIZE_RANGE = 80

# Marker size (points²) of bins coloured by gene count in "color" mode.
_COLOR_MODE_MARKER_SIZE = 22.5

# Number of example values in the gene-count legend.
_N_COUNT_LEGEND_ENTRIES = 6


def _legend_marker(size, facecolor, edgecolor, label):
    """Legend entry for a scatter dot of ``size`` points², without drawing on the axes."""
    return Line2D(
        [],
        [],
        linestyle="",
        marker="o",
        markersize=np.sqrt(size),
        markerfacecolor=facecolor,
        markeredgecolor=edgecolor,
        label=label,
    )


def _darker(rgba, factor=0.8):
    """The same colour, darker (used for marker edges); alpha is kept."""
    return tuple(min(max(c * factor, 0), 1) for c in rgba[:3]) + (rgba[3],)


def _count_legend_handles(min_val, max_val, norm, color_map, by_color, by_size):
    """Legend entries showing how a few gene-count values are drawn."""
    values = np.unique(np.round(np.linspace(min_val, max_val, _N_COUNT_LEGEND_ENTRIES)))
    handles = []
    for val in values:
        size = _marker_sizes(val, min_val, max_val) if by_size else _COLOR_MODE_MARKER_SIZE
        if by_color:
            face = color_map(norm(val))
            edge = _darker(face)
        else:
            face, edge = "blue", "black"
        handles.append(_legend_marker(size, face, edge, f"{int(val)} counts"))
    return handles


def _stack_legends_top_right(ax, legends):
    """Draw legends inside ``ax``, top right, each one just below the previous one.

    ``legends`` is a list of keyword-argument dicts for ``ax.legend``.
    """
    top = 1.0  # top edge of the next legend, in axes coordinates
    ax_height_px = ax.get_window_extent().height
    for i, kwargs in enumerate(legends):
        legend = ax.legend(
            loc="upper right", bbox_to_anchor=(1, top), bbox_transform=ax.transAxes, **kwargs
        )
        if i < len(legends) - 1:
            ax.add_artist(legend)  # keep it when the next legend is added
        # Each legend sits one border pad below its anchor; the pad also separates legends.
        pad_px = legend.borderaxespad * legend.prop.get_size_in_points() * ax.figure.dpi / 72
        top -= (legend.get_window_extent().height + pad_px) / ax_height_px


def _marker_sizes(values, min_val, max_val):
    """Scale values linearly to marker sizes between 10 and 90."""
    span = (max_val - min_val) or 1  # all values equal: avoid dividing by zero
    return _MIN_MARKER_SIZE + (values - min_val) / span * _MARKER_SIZE_RANGE


def plot_barcode_overlay(
    title,
    gdf,
    img,
    barcodes_overlapping,
    result_spatial_join,
    *,
    bbox=None,
    output_name=None,
    subdir=BIN_OVERLAYS_SUBDIR,
    figsize=(35, 30),
    visualize_counts="none",
    text_size=10,
    show_overlapping=True,
    overlapping_color="red",
    overlapping_size=50,
    cmap=None,
    alpha=0.7,
    edge_color="black",
    edge_width=1.0,
    edge_alpha=None,
    background_alpha=0.5,
    grid=True,
    show_axes=True,
    show_legend=True,
    y_direction="down",
    rotation=0,
    rotation_fit="bbox",
    rotation_pad=0,
):
    """Draw polygons and Visium HD bins over the image, optionally showing gene counts.

    Bins outside all polygons are light grey and bins inside a polygon blue. Bins that
    were inside more than one polygon are highlighted (large red dots by default; see
    ``show_overlapping``). Arguments after ``result_spatial_join`` must be given by
    name, e.g. ``bbox=bbox``.

    Parameters
    ----------
    title
        Plot title.
    gdf
        GeoDataFrame of polygons.
    img
        Tissue image: path to the TIFF file, or an array (numpy or from :func:`open_image`).
    barcodes_overlapping, result_spatial_join
        Third and second outputs of ``assign_bins_to_polygons``.
    bbox
        (xmin, ymin, xmax, ymax) region to show; None for the whole image.
    output_name
        File name to save to (in ``subdir``), at 300 dpi; None shows the plot.
    subdir
        Folder to save in, inside the project directory (see :func:`set_project_dir`);
        created if missing. Default ``"Bin overlays"``.
    figsize
        Figure size in inches.
    visualize_counts
        How bins inside a polygon show their total gene count (``'gene_counts'`` column):

        * ``"none"``: plain blue dots (default);
        * ``"color"``: dot colour;
        * ``"size"``: dot size;
        * ``"colorsize"``: both;
        * ``"text"``: the number itself (in ``overlapping_color`` for bins in more than
          one polygon, if ``show_overlapping``).

        In the count modes, bins inside a polygon that have no count (not in the expression
        matrix, eg marked outside the tissue with the filtered matrix) are not drawn.
    text_size
        Font size of the numbers in ``"text"`` mode, in points.
    show_overlapping
        Highlight bins that were inside more than one polygon. False draws them like any
        other bin inside a polygon.
    overlapping_color
        Colour of the highlighted bins (of their number in ``"text"`` mode).
    overlapping_size
        Marker size of the highlighted bins, in points² (as ``s`` in matplotlib's
        ``scatter``). Not used in ``"text"`` mode.
    cmap
        Colormap for the polygons; default: matplotlib's "tab20" colours.
    alpha
        Opacity of the polygon fill.
    edge_color
        Colour of the polygon outlines, e.g. ``"yellow"``; ``"none"`` draws no outlines.
    edge_width
        Line width of the outlines, in points.
    edge_alpha
        Opacity of the outlines; None uses ``alpha``.
    background_alpha
        Opacity of the tissue image.
    grid
        Draw grid lines.
    show_axes
        Show the axis ticks, labels and frame. False gives a clean figure, e.g. for a paper.
    show_legend
        Draw the legends (bin groups and, in the count modes, gene counts).
    y_direction
        ``"down"`` (default): y grows downwards, as in ImageJ, image viewers and the widgets,
        so the image looks as in the file. ``"up"``: y grows upwards (the image appears upside
        down). Only the axis is flipped:
        image, polygons and points keep their coordinates and stay aligned.
    rotation
        Turn the view by this many degrees, counter-clockwise on screen (eg ``-90``: a quarter
        turn clockwise); 0 (default) does not turn it. See ``rotation_fit`` for the region
        shown. The image is turned exactly for multiples of 90 degrees and resampled (bicubic)
        otherwise. Ticks then give original-image coordinates; at other angles grid lines and
        ticks are shown only together (each tick: the original x, y where its grid line meets
        the axis), so if only one of ``grid`` and ``show_axes`` is on, both are switched off.
    rotation_fit
        Region shown when rotated: ``"bbox"`` (default) the whole bbox (the whole image if
        ``bbox`` is None), turned, in an upright frame around it, so at other angles than
        multiples of 90 degrees the corners show tissue beyond the bbox; ``"cells"``: an upright
        frame around the polygons that touch the bbox, turned, plus ``rotation_pad``.
    rotation_pad
        Margin in pixels around the polygons with ``rotation_fit="cells"`` (default 0).
    """
    require_geodataframe(gdf)
    valid_modes = ("none", "color", "size", "colorsize", "text")
    if visualize_counts not in valid_modes:
        raise ValueError(f"visualize_counts must be one of {valid_modes}, not {visualize_counts!r}")
    view, img, gdf, bbox, grid, show_axes = _start_rotation(
        "plot_barcode_overlay",
        img,
        gdf,
        bbox,
        rotation,
        rotation_fit,
        rotation_pad,
        y_direction,
        grid,
        show_axes,
    )
    if view is not None:  # the bins under the window, in window coordinates
        result_spatial_join = view.geodataframe(
            _points_within_bbox(result_spatial_join, view.source_bbox)
        )
    cmap = _default_tab20_cmap() if cmap is None else cmap
    fig, ax = plt.subplots(figsize=figsize)
    _draw_image_and_polygons(
        ax, img, gdf, bbox, cmap, alpha, edge_color, edge_width, edge_alpha, background_alpha
    )
    assigned, unassigned, overlapping = _split_barcodes(
        result_spatial_join, barcodes_overlapping, bbox
    )

    if not unassigned.empty:
        ax.scatter(
            unassigned.geometry.x,
            unassigned.geometry.y,
            s=2,
            color="lightgray",
            label="Unassigned Barcodes",
        )

    count_legend = None  # ax.legend() arguments explaining dot colour/size (count modes)
    if visualize_counts != "none":
        # Bins without a count (in a polygon, but not in the expression matrix, eg marked
        # outside the tissue with a filtered matrix) are left out of the count modes.
        assigned = assigned[assigned["gene_counts"].notna()]
    if not assigned.empty:
        x, y = assigned.geometry.x, assigned.geometry.y
        counts = assigned["gene_counts"]
        min_val, max_val = counts.min(), counts.max()
        norm = Normalize(vmin=min_val, vmax=max_val)
        color_map = plt.colormaps["coolwarm"]

        if visualize_counts == "color":
            edge_colors = color_map(norm(counts)) * 0.8  # slightly darker edges
            ax.scatter(
                x,
                y,
                c=counts,
                cmap="coolwarm",
                norm=norm,
                s=_COLOR_MODE_MARKER_SIZE,
                edgecolors=edge_colors,
                linewidth=0.5,
            )
            count_legend = dict(
                handles=_count_legend_handles(min_val, max_val, norm, color_map, True, False),
                title="Gene Counts (Color)",
            )

        elif visualize_counts == "size":
            ax.scatter(
                x,
                y,
                s=_marker_sizes(counts, min_val, max_val),
                color="blue",
                edgecolors="black",
                linewidth=0.5,
            )
            count_legend = dict(
                handles=_count_legend_handles(min_val, max_val, norm, color_map, False, True),
                title="Gene Counts (Size)",
            )

        elif visualize_counts == "colorsize":
            edge_colors = color_map(norm(counts)) * 0.8
            ax.scatter(
                x,
                y,
                s=_marker_sizes(counts, min_val, max_val),
                c=counts,
                cmap="coolwarm",
                norm=norm,
                edgecolors=edge_colors,
                linewidth=0.5,
            )
            count_legend = dict(
                handles=_count_legend_handles(min_val, max_val, norm, color_map, True, True),
                title="Gene Counts (Size & Color)",
            )

        elif visualize_counts == "text":
            overlapping_set = set(barcodes_overlapping) if show_overlapping else set()
            for idx, row in assigned.iterrows():
                ax.text(
                    row.geometry.x,
                    row.geometry.y,
                    str(int(row["gene_counts"])),
                    fontsize=text_size,
                    ha="center",
                    va="center",
                    color=overlapping_color if idx in overlapping_set else "black",
                )

        else:
            ax.scatter(x, y, s=5, color="blue", label="Assigned Barcodes")

    # In "text" mode, overlapping bins are already shown by the colour of their number.
    if show_overlapping and visualize_counts != "text" and not overlapping.empty:
        ax.scatter(
            overlapping.geometry.x,
            overlapping.geometry.y,
            s=overlapping_size,
            color=overlapping_color,
            label="Overlapping Barcodes",
            edgecolors="black",
            linewidth=0.5,
        )

    # Legends, inside the plot at the top right: the bin groups (unassigned, assigned,
    # overlapping) and, in the count modes, how dot colour/size relate to gene counts.
    handles, labels = ax.get_legend_handles_labels()
    if visualize_counts == "text" and show_overlapping and not overlapping.empty:
        handles.append(Line2D([], [], linestyle="", marker="s", color=overlapping_color))
        labels.append("Overlapping Barcodes (number color)")
    legends = [dict(handles=handles, labels=labels)] if handles else []
    if count_legend is not None:
        legends.append(count_legend)
    if show_legend:
        _stack_legends_top_right(ax, legends)

    _finish_axes(ax, title, grid, show_axes, y_direction)
    if view is not None:
        view.finish_axes(ax, grid, show_axes)
    _save_or_show(fig, output_name, subdir, dpi=300)


def plot_polygon_area(gdf, area_cut_off):
    """Histograms of polygon areas: all, and only those below ``area_cut_off``.

    ``gdf`` needs an ``'area'`` column, e.g. ``gdf["area"] = gdf.area``.
    """
    fig, axs = plt.subplots(1, 2, figsize=(15, 4))
    axs[0].hist(gdf["area"], bins=50, edgecolor="black")
    axs[0].set_title("Cell Area")
    axs[1].hist(gdf[gdf["area"] < area_cut_off]["area"], bins=50, edgecolor="black")
    axs[1].set_title(f"Cell Area Filtered:{area_cut_off}")
    plt.tight_layout()
    plt.show()


# ----------------------------------------------------------------------
# Transcripts (CosMx)
# ----------------------------------------------------------------------


def plot_transcripts(
    title,
    gdf,
    img,
    transcripts,
    *,
    bbox=None,
    output_name=None,
    subdir=TRANSCRIPT_PLOTS_SUBDIR,
    figsize=(10, 8),
    genes=None,
    color_list=None,
    marker_size=3.0,
    inside_color="cyan",
    outside_color="white",
    alpha=0.0,
    edge_color="yellow",
    edge_width=0.8,
    edge_alpha=1.0,
    background_alpha=1.0,
    grid=False,
    show_axes=True,
    show_legend=True,
    y_direction="down",
    rotation=0,
    rotation_fit="bbox",
    rotation_pad=0,
):
    """Transcripts as dots on the tissue image, with the polygons: an alignment check.

    Without ``genes``: all transcripts, coloured by whether they lie inside a polygon of
    ``gdf`` (``inside_color``) or not (``outside_color``). With ``genes``: only those genes,
    one colour each, with a legend giving their counts in the view.

    Parameters
    ----------
    title, gdf, img
        Title, GeoDataFrame of polygons, tissue image (path or array), as in
        :func:`plot_overlay_filtered`.
    transcripts
        Table with ``x``, ``y`` (image pixels) and ``gene``, eg ``CosMxFOV.transcripts``.
    bbox
        (xmin, ymin, xmax, ymax) region to show (eg from :func:`zoom_bbox`); None for the
        whole image (can be slow with millions of transcripts). The view is cut at the bbox.
    output_name
        File name to save to (in ``subdir``), at 300 dpi; None shows the plot.
    subdir
        Folder to save in, inside the project directory. Default ``"Transcript plots"``.
    figsize
        Figure size in inches.
    genes
        Genes to show, eg ``["GeneA", "GeneB"]``; None: all transcripts.
    color_list
        Colours of ``genes``; default: the package's category colours.
    marker_size
        Dot size (points²).
    inside_color, outside_color
        Without ``genes``: colours of transcripts inside / outside the polygons.
    alpha, edge_color, edge_width, edge_alpha, background_alpha, grid, show_axes, show_legend,
    y_direction
        As in :func:`plot_overlay_filtered`; by default the polygons are outlines only
        (``alpha=0``) and the image is shown at full strength (``background_alpha=1``).
    """
    require_geodataframe(gdf)
    from .spatial_join import assign_transcripts_to_polygons

    view, img, gdf, bbox, grid, show_axes = _start_rotation(
        "plot_transcripts",
        img,
        gdf,
        bbox,
        rotation,
        rotation_fit,
        rotation_pad,
        y_direction,
        grid,
        show_axes,
    )
    if view is not None:  # the transcripts under the window, in window coordinates
        sx0, sy0, sx1, sy1 = view.source_bbox
        transcripts = view.table(
            transcripts[transcripts["x"].between(sx0, sx1) & transcripts["y"].between(sy0, sy1)]
        )
    fig, ax = plt.subplots(figsize=figsize)
    _draw_image_and_polygons(
        ax, img, gdf, bbox, _default_tab20_cmap(), alpha, edge_color, edge_width, edge_alpha,
        background_alpha,
    )  # fmt: skip
    shown = transcripts
    if bbox is not None:
        x_min, y_min, x_max, y_max = bbox
        shown = shown[shown["x"].between(x_min, x_max) & shown["y"].between(y_min, y_max)]
    handles = []
    if genes is None:
        located = assign_transcripts_to_polygons(shown, _filter_to_bbox(gdf, bbox))
        inside = located["id"].notna().to_numpy()
        for mask, color, label in (
            (~inside, outside_color, "outside"),
            (inside, inside_color, "inside"),
        ):
            ax.scatter(located["x"][mask], located["y"][mask], s=marker_size, c=color,
                       linewidths=0, rasterized=True)  # fmt: skip
            handles.append(_legend_marker(20, color, "none", f"{label} polygons ({mask.sum()})"))
    else:
        genes = [genes] if isinstance(genes, str) else list(genes)
        colors = _category_colors(len(genes), color_list)
        for gene, color in zip(genes, colors, strict=True):
            dots = shown[shown["gene"] == gene]
            ax.scatter(dots["x"], dots["y"], s=marker_size, c=color, linewidths=0,
                       rasterized=True)  # fmt: skip
            handles.append(_legend_marker(20, color, "none", f"{gene} ({len(dots)})"))
    if bbox is not None:
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
    if show_legend:
        ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.8)
    _finish_axes(ax, title, grid, show_axes, y_direction)
    if view is not None:
        view.finish_axes(ax, grid, show_axes)
    _save_or_show(fig, output_name, subdir, dpi=300)


# ----------------------------------------------------------------------
# Clusters (any category of adata.obs)
# ----------------------------------------------------------------------


UNASSIGNED_MODES = ("palette", "gray", "skip")
UNASSIGNED_GRAY = "#bdbdbd"


def plot_by_obs(
    title,
    gdf,
    img,
    adata,
    *,
    bbox=None,
    output_name=None,
    subdir=CLUSTER_OVERLAYS_SUBDIR,
    figsize=(25, 20),
    color_by="clusters",
    color_list=None,
    unassigned="palette",
    unassigned_label="Unassigned",
    show_barcodes=False,
    result_spatial_join=None,
    barcodes_overlapping=None,
    alpha=0.7,
    edge_color="black",
    edge_width=1.0,
    edge_alpha=None,
    background_alpha=0.5,
    grid=True,
    show_axes=True,
    show_legend=True,
    y_direction="down",
    rotation=0,
    rotation_fit="bbox",
    rotation_pad=0,
    legend_counts=False,
):
    """Draw the polygons filled by a category of ``adata.obs`` (e.g. clusters) over the image.

    Colours and the legend are based on all categories of the whole dataset, so a category
    keeps its colour in every region (``bbox``), and the legend lists all categories, also
    those absent from the region shown. Arguments after ``adata`` must be given by name.

    Parameters
    ----------
    title
        Plot title.
    gdf
        GeoDataFrame of polygons with an ``'id'`` column.
    img
        Tissue image: path to the TIFF/JPEG file, or an array (numpy or from
        :func:`open_image`). Only the shown region is read.
    adata
        AnnData with ``'id'`` and ``color_by`` columns in ``.obs`` (one row per polygon).
        Polygons without a row in ``adata`` (e.g. filtered out) are not drawn.
    bbox
        (xmin, ymin, xmax, ymax) region to show; None for the whole image. Polygons crossing
        its edge are cut off there.
    output_name
        File name to save to (in ``subdir``), at 300 dpi; None shows the plot.
        After saving, the figure is closed to free memory (useful in loops).
    subdir
        Folder to save in, inside the project directory (see :func:`set_project_dir`);
        created if missing. Default ``"Cluster overlays"``.
    figsize
        Figure size in inches.
    color_by
        The ``.obs`` column to colour by (default ``"clusters"``). If it is categorical,
        its category order is used for colours and legend.
    color_list
        Colours of the categories, in order. Default: the package palette, starting with
        '#1f77b4', '#ff7f0e', '#279e68', '#d62728', '#aa40fc', '#8c564b', '#e377c2',
        '#b5bd61', '#17becf', '#aec7e8', '#ffbb78', '#98df8a'. A list shorter than the
        number of categories is extended from the package palette.
    unassigned
        How to draw the category ``unassigned_label``: ``"palette"`` (default: like any
        other category), ``"gray"`` (grey, #bdbdbd) or ``"skip"`` (not drawn, not in the
        legend).
    unassigned_label
        Name of that category (default ``"Unassigned"``).
    show_barcodes
        Also draw the bins (grey: outside polygons, blue: inside, red: in several). Needs
        ``result_spatial_join`` and ``barcodes_overlapping``.
    result_spatial_join, barcodes_overlapping
        Second and third outputs of ``assign_bins_to_polygons`` (only for
        ``show_barcodes``).
    alpha
        Opacity of the polygon fill.
    edge_color, edge_width, edge_alpha
        Colour, line width (points) and opacity (None: ``alpha``) of the outlines;
        ``edge_color="none"`` draws no outlines.
    background_alpha
        Opacity of the tissue image.
    grid, show_axes
        Grid lines; axis ticks, labels and frame. Both False: a clean figure.
    show_legend
        Show the category legend (outside the plot, on the right). The bin legend, with
        ``show_barcodes``, is placed below it.
    y_direction
        ``"down"`` (default): y grows downwards, as in ImageJ, image viewers and the widgets,
        so the image looks as in the file. ``"up"``: y grows upwards (the image appears upside
        down). Only the axis is flipped:
        image, polygons and points keep their coordinates and stay aligned.
    rotation
        Turn the view by this many degrees, counter-clockwise on screen (eg ``-90``: a quarter
        turn clockwise); 0 (default) does not turn it. See ``rotation_fit`` for the region
        shown. The image is turned exactly for multiples of 90 degrees and resampled (bicubic)
        otherwise. Ticks then give original-image coordinates; at other angles grid lines and
        ticks are shown only together (each tick: the original x, y where its grid line meets
        the axis), so if only one of ``grid`` and ``show_axes`` is on, both are switched off.
    rotation_fit
        Region shown when rotated: ``"bbox"`` (default) the whole bbox (the whole image if
        ``bbox`` is None), turned, in an upright frame around it, so at other angles than
        multiples of 90 degrees the corners show tissue beyond the bbox; ``"cells"``: an upright
        frame around the polygons that touch the bbox, turned, plus ``rotation_pad``.
    rotation_pad
        Margin in pixels around the polygons with ``rotation_fit="cells"`` (default 0).
    legend_counts
        Add each category's number of polygons and percentage to the legend:
        "3 (412, 12.5%)". Counted over the whole dataset (not only the region shown);
        percentages are of all polygons, including "Unassigned".
    """
    require_geodataframe(gdf)
    if unassigned not in UNASSIGNED_MODES:
        raise ValueError(f"unassigned must be one of {UNASSIGNED_MODES}, not {unassigned!r}")
    if color_by not in adata.obs:
        raise KeyError(f"'{color_by}' is not a column of adata.obs")
    if show_barcodes and (result_spatial_join is None or barcodes_overlapping is None):
        raise ValueError(
            "show_barcodes=True needs result_spatial_join= and barcodes_overlapping= "
            "(outputs of assign_bins_to_polygons)."
        )

    view, img, gdf, bbox, grid, show_axes = _start_rotation(
        "plot_by_obs",
        img,
        gdf,
        bbox,
        rotation,
        rotation_fit,
        rotation_pad,
        y_direction,
        grid,
        show_axes,
    )
    if view is not None and show_barcodes:  # the bins under the window, in window coordinates
        result_spatial_join = view.geodataframe(
            _points_within_bbox(result_spatial_join, view.source_bbox)
        )

    # Categories, colours and counts from the whole dataset.
    values = adata.obs[color_by]
    categories = list(values.astype("category").cat.categories)
    colors = dict(zip(categories, _category_colors(len(categories), color_list), strict=True))
    if unassigned == "gray" and unassigned_label in colors:
        colors[unassigned_label] = UNASSIGNED_GRAY
    counts = values.value_counts().reindex(categories, fill_value=0)
    total = int(values.notna().sum())
    shown = [c for c in categories if not (unassigned == "skip" and c == unassigned_label)]

    labels = adata.obs[["id", color_by]].astype({"id": str})
    # Polygons and cells are matched on "id" (Cell_1, Cell_2, ...). Polygon columns (eg "name",
    # "region") are also copied to cells.obs by assign_bins_to_polygons /
    # aggregate_counts_by_polygon, so the plotted column can be in both tables. pandas would
    # then keep both copies as "<column>_x" / "<column>_y" and merged[color_by] would not
    # exist. The values are the same; take them from adata and drop gdf's copy.
    polygons = gdf.drop(columns=[color_by], errors="ignore")
    merged = polygons.assign(id=polygons["id"].astype(str)).merge(labels, on="id")
    merged = merged[merged[color_by].isin(shown)]
    in_view = _filter_to_bbox(merged, bbox)

    fig, ax = plt.subplots(figsize=figsize)
    _show_image(ax, img, bbox, background_alpha)

    if not in_view.empty:
        fill = [colors[c] for c in in_view[color_by]]
        in_view.plot(ax=ax, color=fill, alpha=alpha, edgecolor="none")
        if edge_color != "none":
            in_view.boundary.plot(
                ax=ax,
                color=edge_color,
                linewidth=edge_width,
                alpha=alpha if edge_alpha is None else edge_alpha,
            )

    legends = []
    if show_legend and shown:
        handles = [
            Patch(facecolor=colors[c], alpha=alpha, edgecolor=edge_color, label=_label(c))
            for c in shown
        ]
        if legend_counts:
            for handle, c in zip(handles, shown, strict=True):
                n = int(counts[c])
                pct = 100.0 * n / total if total else 0.0
                handle.set_label(f"{_label(c)} ({n}, {pct:.1f}%)")
        legends.append(
            ax.legend(handles=handles, title=color_by, loc="upper left", bbox_to_anchor=(1.02, 1))
        )

    if show_barcodes:
        assigned, unassigned_bins, overlapping = _split_barcodes(
            result_spatial_join, barcodes_overlapping, bbox
        )
        bin_handles = []
        for group, size, color, label, extra in [
            (unassigned_bins, 2, "lightgray", "Unassigned Barcodes", {}),
            (assigned, 5, "blue", "Assigned Barcodes", {}),
            (
                overlapping,
                50,
                "red",
                "Overlapping Barcodes",
                {"edgecolors": "black", "linewidth": 0.5},
            ),
        ]:
            if group.empty:
                continue
            ax.scatter(group.geometry.x, group.geometry.y, s=size, color=color, **extra)
            bin_handles.append(
                Line2D(
                    [], [], linestyle="", marker="o", markersize=size**0.5, color=color, label=label
                )
            )
        if bin_handles:
            if legends:
                ax.add_artist(legends[0])  # keep the category legend
            ax.legend(handles=bin_handles, loc="lower left", bbox_to_anchor=(1.02, 0))

    if bbox is not None:  # polygons crossing the edge would otherwise stick out of the image
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
    _finish_axes(ax, title, grid, show_axes, y_direction)
    if view is not None:
        view.finish_axes(ax, grid, show_axes)
    _save_or_show(fig, output_name, subdir, dpi=300, close=True)


def _label(category):
    """Legend text of a category (NaN-safe)."""
    return "NA" if pd.isna(category) else str(category)


# ----------------------------------------------------------------------
# Genes
# ----------------------------------------------------------------------


NORM_MODES = ("none", "zscore", "percentile")
_LABEL_BOX = dict(facecolor="white", alpha=0.7, edgecolor="none", boxstyle="round,pad=0.2")


def plot_gene_overlay(
    gdf,
    img,
    adata,
    gene,
    *,
    second_gene=None,
    title=None,
    bbox=None,
    output_name=None,
    subdir=GENE_OVERLAYS_SUBDIR,
    figsize=(25, 20),
    layer=None,
    log1p=True,
    norm_mode="none",
    percentile_range=(1, 99),
    vmin=None,
    vmax=None,
    second_vmin=None,
    second_vmax=None,
    cluster_key=None,
    cluster_filter=None,
    cluster_palette=None,
    draw_cluster_borders=True,
    border_thickness=1.0,
    inner_border=True,
    inner_border_offset=0.3,
    add_gene_label=True,
    gene_label_inset=(0.02, 0.98),
    gene_label_kwargs=None,
    id_col="id",
    obs_id_col="id",
    cmap=None,
    double_colors=DOUBLE_STAIN_COLORS,
    alpha=0.7,
    background_alpha=0.5,
    grid=False,
    show_axes=False,
    y_direction="down",
    rotation=0,
    rotation_fit="bbox",
    rotation_pad=0,
    show_cluster_legend=True,
):
    """Colour the polygons by the expression of a gene (or two genes) over the tissue image.

    Arguments after ``gene`` must be given by name.

    Parameters
    ----------
    gdf
        GeoDataFrame of polygons with an ``id_col`` column.
    img
        Tissue image: path to the TIFF/JPEG file, or an array. Only the shown region is read.
    adata
        AnnData with one row per polygon (e.g. from :func:`aggregate_counts_by_polygon`),
        polygon names in ``.obs[obs_id_col]``. Bin-level data (several rows per polygon) is
        refused: aggregate it first.
    gene
        Gene to show (in ``adata.var_names``): black (none) to green (highest) by default.
    second_gene
        Optional second gene for **double staining**: ``gene`` in green, ``second_gene`` in
        red (``double_colors``), added together, so cells expressing both appear yellow. Each
        gene is scaled on its own (``vmin``/``vmax`` and ``second_vmin``/``second_vmax``).
        A small colour key replaces the colour bar. Not with ``norm_mode="zscore"``.
    title
        Plot title; default: the gene name(s). The cluster filter, if any, is added.
    bbox
        (xmin, ymin, xmax, ymax) region to show; None for the whole image. Polygons crossing
        its edge are cut off there.
    output_name
        File name to save to (in ``subdir``), at 300 dpi; the figure is then closed. None
        shows the plot.
    subdir
        Folder to save in, inside the project directory (see :func:`set_project_dir`);
        created if missing. Default ``"Gene overlays"``.
    figsize
        Figure size in inches.
    layer
        Take the expression from ``adata.layers[layer]`` instead of ``.X``.
    log1p
        Show log(1 + expression) (default True). Set False if the data is already
        log-transformed (e.g. after ``scanpy.pp.log1p``), or it is transformed twice.
    norm_mode
        ``"none"`` (default): the values as they are; ``"zscore"``: standardised over all
        cells; ``"percentile"``: rescaled so ``percentile_range`` (of all cells) maps to 0..1.
    percentile_range
        Low and high percentile for ``norm_mode="percentile"``.
    vmin, vmax
        Colour range of ``gene``. Default: 0 to the highest value among the cells drawn (in
        the bbox and cluster filter); symmetric around 0 for z-scores. Give both to fix it
        (e.g. the same range in every region, as :func:`plot_gene_overlays_for_list` does);
        one alone is ignored, with a warning.
    second_vmin, second_vmax
        The same for ``second_gene``.
    cluster_key
        ``.obs`` column with clusters: used for cluster outlines, the legend and
        ``cluster_filter``.
    cluster_filter
        Draw only these clusters (a name or a list). All cells still count for the
        normalisation.
    cluster_palette
        {cluster: colour} for the outlines. Default: scanpy's colours for ``cluster_key``
        (``adata.uns[f"{cluster_key}_colors"]``) if present, otherwise the package palette
        over all clusters, so a cluster has the same colour in every image.
    draw_cluster_borders, border_thickness, inner_border, inner_border_offset
        Cluster outlines: whether to draw them, their width, and drawing them slightly
        inside each polygon (by ``inner_border_offset`` pixels) so neighbours' outlines
        do not overlap.
    add_gene_label, gene_label_inset, gene_label_kwargs
        Gene name in the corner (position in axes fractions; text options).
    id_col, obs_id_col
        Polygon name columns in ``gdf`` and ``adata.obs``.
    cmap
        Colormap for one gene; default :data:`BLACK_GREEN` (black to #00ff00).
    double_colors
        The two colours for double staining (default green, red).
    alpha, background_alpha
        Opacity of the polygon fill and of the tissue image.
    grid, show_axes
        Grid lines; axis ticks, labels and frame (both off by default: a clean figure).
    y_direction
        ``"down"`` (default): y grows downwards, as in ImageJ, image viewers and the widgets,
        so the image looks as in the file. ``"up"``: y grows upwards (the image appears upside
        down). Only the axis is flipped:
        image, polygons and points keep their coordinates and stay aligned.
    rotation
        Turn the view by this many degrees, counter-clockwise on screen (eg ``-90``: a quarter
        turn clockwise); 0 (default) does not turn it. See ``rotation_fit`` for the region
        shown. The image is turned exactly for multiples of 90 degrees and resampled (bicubic)
        otherwise. Ticks then give original-image coordinates; at other angles grid lines and
        ticks are shown only together (each tick: the original x, y where its grid line meets
        the axis), so if only one of ``grid`` and ``show_axes`` is on, both are switched off.
    rotation_fit
        Region shown when rotated: ``"bbox"`` (default) the whole bbox (the whole image if
        ``bbox`` is None), turned, in an upright frame around it, so at other angles than
        multiples of 90 degrees the corners show tissue beyond the bbox; ``"cells"``: an upright
        frame around the polygons that touch the bbox, turned, plus ``rotation_pad``.
    rotation_pad
        Margin in pixels around the polygons with ``rotation_fit="cells"`` (default 0).
    show_cluster_legend
        Legend of the clusters drawn (with ``cluster_key`` and outlines).

    Returns
    -------
    (fig, ax)
    """
    require_geodataframe(gdf)
    genes = [gene] if second_gene is None else [gene, second_gene]
    for low, high, names in ((vmin, vmax, "vmin, vmax"), (second_vmin, second_vmax,
                             "second_vmin, second_vmax")):  # fmt: skip
        if (low is None) != (high is None):
            warnings.warn(
                f"plot_gene_overlay: only one of {names} was given; both are needed to fix "
                "the colour range, so it is ignored (the range is 0 to the highest value "
                "among the cells drawn).",
                stacklevel=2,
            )
    if norm_mode not in NORM_MODES:
        raise ValueError(f"norm_mode must be one of {NORM_MODES}, not {norm_mode!r}")
    if second_gene is not None and norm_mode == "zscore":
        raise ValueError(
            "Double staining needs non-negative values: use norm_mode 'none' or 'percentile'."
        )
    if adata.obs[obs_id_col].astype(str).duplicated().any():
        raise ValueError(
            f"adata has several rows per '{obs_id_col}' (bin-level data?). Sum the bins per "
            "polygon first: cells = aggregate_counts_by_polygon(bins)."
        )
    cmap = BLACK_GREEN if cmap is None else cmap
    view, img, gdf, bbox, grid, show_axes = _start_rotation(
        "plot_gene_overlay",
        img,
        gdf,
        bbox,
        rotation,
        rotation_fit,
        rotation_pad,
        y_direction,
        grid,
        show_axes,
    )

    # --- expression of all cells, then merged onto the polygons
    obs_df = pd.DataFrame({obs_id_col: adata.obs[obs_id_col].astype(str).to_numpy()})
    for k, g in enumerate(genes):
        obs_df[f"expr{k}"] = _gene_expression(adata, g, layer, log1p, norm_mode, percentile_range)
    if cluster_key is not None:
        obs_df[cluster_key] = adata.obs[cluster_key].astype(str).to_numpy()
    # Polygons and cells are matched on the id. Polygon columns are also copied to
    # adata.obs (assign_bins_to_polygons / aggregate_counts_by_polygon), so eg the cluster
    # key can be in both tables; pandas would then rename both copies "<column>_x" /
    # "<column>_y". Take every value from adata and drop gdf's copy of those columns.
    polygons = gdf.drop(columns=[c for c in obs_df.columns if c != id_col], errors="ignore")
    merged = polygons.assign(**{id_col: polygons[id_col].astype(str)}).merge(
        obs_df, left_on=id_col, right_on=obs_id_col, how="left"
    )

    plot_gdf = _filter_to_bbox(merged, bbox)
    clusters_shown = _cluster_list(cluster_filter)
    if clusters_shown is not None and cluster_key is not None:
        plot_gdf = plot_gdf[plot_gdf[cluster_key].isin(clusters_shown)]

    # --- colour ranges from the cells drawn, unless given
    ranges = [
        _color_range(plot_gdf["expr0"].to_numpy(), vmin, vmax, norm_mode),
    ]
    if second_gene is not None:
        ranges.append(
            _color_range(plot_gdf["expr1"].to_numpy(), second_vmin, second_vmax, norm_mode)
        )

    fig, ax = plt.subplots(figsize=figsize)
    _show_image(ax, img, bbox, background_alpha)

    drawn = plot_gdf.dropna(subset=[f"expr{k}" for k in range(len(genes))])
    if not drawn.empty:
        if second_gene is None:
            norm = plt.Normalize(*ranges[0])
            drawn.plot(column="expr0", cmap=cmap, norm=norm, ax=ax, alpha=alpha, edgecolor="none")
        else:
            fill = _blend([drawn[f"expr{k}"].to_numpy() for k in range(2)], ranges, double_colors)
            drawn.plot(color=list(fill), ax=ax, alpha=alpha, edgecolor="none")

    # --- cluster outlines and legend
    palette = None
    if cluster_key is not None and draw_cluster_borders and not drawn.empty:
        palette = _cluster_palette(adata, cluster_key, cluster_palette)
        for cl, color in palette.items():
            sub = drawn[drawn[cluster_key] == cl]
            if sub.empty:
                continue
            if inner_border and inner_border_offset:
                try:
                    inner = sub.geometry.buffer(-inner_border_offset)
                    sub = sub.set_geometry(inner)[~inner.is_empty & inner.is_valid]
                except GEOSException:
                    pass
            sub.boundary.plot(ax=ax, linewidth=border_thickness, color=color)
        if show_cluster_legend:
            present = sorted(drawn[cluster_key].dropna().unique(), key=str)
            handles = [
                Patch(facecolor=palette[c], edgecolor="black", label=str(c))
                for c in present
                if c in palette
            ]
            if handles:
                ax.legend(handles=handles, title=cluster_key, loc="upper right", fontsize=10)

    # --- colour bar (one gene) or colour key (two genes)
    if second_gene is None:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(*ranges[0]))
        sm.set_array([])
        fig.colorbar(sm, ax=ax).set_label(_value_label(gene, log1p, norm_mode), fontsize=14)
    else:
        _double_stain_key(ax, genes, ranges, double_colors, log1p, norm_mode)

    # --- title and labels
    cluster_text = (
        f"{cluster_key}, Clust. {','.join(clusters_shown)}"
        if clusters_shown is not None and cluster_key is not None
        else None
    )
    gene_text = " + ".join(genes)
    if title is None:
        title = gene_text
    if cluster_text is not None:
        title = f"{title} — {cluster_text}"
    if bbox is not None:  # polygons crossing the edge would otherwise stick out of the image
        ax.set_xlim(bbox[0], bbox[2])
        ax.set_ylim(bbox[1], bbox[3])
    _finish_axes(ax, title, grid, show_axes, y_direction)
    if view is not None:
        view.finish_axes(ax, grid, show_axes)
    ax.title.set_fontsize(18)

    if add_gene_label:
        kwargs = dict(fontsize=12, bbox=_LABEL_BOX, ha="left", va="top")
        kwargs.update(gene_label_kwargs or {})
        if second_gene is None:
            ax.text(*gene_label_inset, gene, transform=ax.transAxes, **kwargs)
        else:
            label = ax.text(*gene_label_inset, f"{gene} (green)", transform=ax.transAxes, **kwargs)
            fig.canvas.draw()  # place the second line right under the first
            box = label.get_window_extent().transformed(ax.transAxes.inverted())
            ax.text(
                gene_label_inset[0],
                box.y0 - 0.005,
                f"{second_gene} (red)",
                transform=ax.transAxes,
                **kwargs,
            )
    if cluster_text is not None:
        ax.text(
            0.98,
            0.01,
            cluster_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=10,
            bbox=_LABEL_BOX,
        )

    _save_or_show(fig, output_name, subdir, dpi=300, close=True)
    return fig, ax


def plot_gene_overlays_for_list(
    gdf,
    img,
    adata,
    genes,
    bboxes,
    *,
    subdir: PathLike = GENE_OVERLAYS_SUBDIR,
    prefix="gene_overlay",
    global_scaling=True,
    custom_gene_norm=None,
    layer=None,
    log1p=True,
    norm_mode="none",
    percentile_range=(1, 99),
    **overlay_options,
):
    """Save one gene overlay per gene (or gene pair) and region.

    Parameters
    ----------
    gdf, img, adata
        As in :func:`plot_gene_overlay`.
    genes
        Genes to show. An entry can be a gene name, or a pair ``(gene, second_gene)`` for a
        double-stained image (first green, second red), e.g.
        ``["GeneA", "GeneB", ("GeneA", "GeneB")]``.
    bboxes
        Regions: ``[(region_name, (xmin, ymin, xmax, ymax)), ...]`` (e.g. from
        ``draw_bboxes(..., mode="multiple")``).
    subdir
        Folder for the images, inside the project directory (created if needed). Default
        ``"Gene overlays"``.
    prefix
        Start of the file names: ``<prefix>_<region>_<gene>_<clusters>.jpg``, with
        ``<gene>`` as ``GeneA+GeneB`` for pairs and ``<clusters>`` as ``Clust_all`` or e.g.
        ``Clust_2-3`` (with ``cluster_filter``).
    global_scaling
        True (default): each gene gets the same colour range in every region (0 to its
        highest value over all cells), so images are comparable. False: each image is
        scaled to the cells it shows. Not used with ``norm_mode="zscore"``.
    custom_gene_norm
        ``{gene: (vmin, vmax)}``: fixed ranges for some genes, overriding the above.
    layer, log1p, norm_mode, percentile_range
        As in :func:`plot_gene_overlay`.
    **overlay_options
        Any other option of :func:`plot_gene_overlay` (e.g. ``cluster_key``,
        ``cluster_filter``, ``cluster_palette``, ``border_thickness``, ``cmap``,
        ``figsize``, ``y_direction``).

    Returns
    -------
    list of pathlib.Path
        The saved images, in order (e.g. for :func:`build_gene_grid`).
    """
    require_geodataframe(gdf)
    entries = [(g,) if isinstance(g, str) else tuple(g) for g in genes]
    missing = sorted({g for entry in entries for g in entry if g not in adata.var_names})
    if missing:
        warnings.warn(f"{len(missing)} gene(s) not found, skipping: {missing}", stacklevel=2)
    entries = [e for e in entries if not any(g in missing for g in e)]

    ranges = {}
    for gene in {g for entry in entries for g in entry}:
        if custom_gene_norm is not None and gene in custom_gene_norm:
            ranges[gene] = tuple(custom_gene_norm[gene])
        elif global_scaling and norm_mode != "zscore":
            x = _gene_expression(adata, gene, layer, log1p, norm_mode, percentile_range)
            ranges[gene] = _color_range(x, None, None, norm_mode)
        else:
            ranges[gene] = (None, None)

    clusters = _cluster_list(overlay_options.get("cluster_filter"))
    cluster_slug = "Clust_all" if clusters is None else "Clust_" + "-".join(clusters)

    saved = []
    for entry in entries:
        gene_slug = "+".join(entry)
        for region_name, bbox in bboxes:
            region_slug = str(region_name).replace(" ", "_")
            file_name = f"{prefix}_{region_slug}_{gene_slug}_{cluster_slug}.jpg"
            second = entry[1] if len(entry) > 1 else None
            plot_gene_overlay(
                gdf,
                img,
                adata,
                entry[0],
                second_gene=second,
                title=f"{region_name} — {' + '.join(entry)}",
                bbox=bbox,
                output_name=file_name,
                subdir=subdir,
                layer=layer,
                log1p=log1p,
                norm_mode=norm_mode,
                percentile_range=percentile_range,
                vmin=ranges[entry[0]][0],
                vmax=ranges[entry[0]][1],
                second_vmin=ranges[second][0] if second else None,
                second_vmax=ranges[second][1] if second else None,
                **overlay_options,
            )
            saved.append(project_path(subdir, file_name))
    logger.info("Saved %d gene overlay(s) to %s", len(saved), project_path(subdir))
    return saved


def build_gene_grid(
    image_paths,
    *,
    output_name=None,
    subdir=GENE_OVERLAYS_SUBDIR,
    ncols=None,
    titles=None,
    panel_width=4.0,
    dpi=300,
):
    """Arrange saved images (e.g. gene overlays) into one grid figure.

    Images are placed row by row. Each is shrunk while reading to the size it has in the
    grid (``panel_width`` inches at ``dpi``), so even many full-resolution overlays need
    little memory. Panels take the images' aspect ratio (that of the first image).

    Parameters
    ----------
    image_paths
        Image files, in display order, e.g. the paths returned by
        :func:`plot_gene_overlays_for_list`. Those are ordered gene by gene (all regions of
        the first gene, then the next gene), so ``ncols=len(regions)`` gives one row per gene
        and one column per region. Relative paths are taken inside the project directory.
    output_name
        File name to save to (in ``subdir``), at ``dpi``; the figure is then closed. None
        shows it.
    subdir
        Folder to save in, inside the project directory (created if missing). Default
        ``"Gene overlays"``.
    ncols
        Number of columns; default: 4 (or fewer, if there are fewer images).
    titles
        None (default): no titles (saved overlays carry their own); ``"filename"``: each
        file name without extension; or a list with one title per image.
    panel_width
        Width of each panel in inches.
    dpi
        Resolution of the saved grid, also used to size the images when reading them.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from PIL import Image

    paths = [project_path(p) for p in image_paths]
    if not paths:
        raise ValueError("image_paths is empty: nothing to arrange.")
    if titles == "filename":
        titles = [p.stem for p in paths]
    elif titles is not None and len(titles) != len(paths):
        raise ValueError(f"{len(titles)} titles for {len(paths)} images: give one per image.")
    ncols = min(4, len(paths)) if ncols is None else ncols
    nrows = int(np.ceil(len(paths) / ncols))

    max_px = int(panel_width * dpi)  # longest side needed per panel
    images = []
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None  # overlays are large
    try:
        for path in paths:
            with Image.open(path) as im:
                im.thumbnail((max_px, max_px))
                images.append(np.asarray(im.convert("RGB")))
    finally:
        Image.MAX_IMAGE_PIXELS = limit

    aspect = images[0].shape[0] / images[0].shape[1]  # height / width
    title_space = 0.3 if titles is not None else 0.0
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(panel_width * ncols, (panel_width * aspect + title_space) * nrows),
        squeeze=False,
    )
    axes = axes.reshape(-1)
    for k, ax in enumerate(axes):
        ax.axis("off")
        if k < len(images):
            ax.imshow(images[k])
            if titles is not None:
                ax.set_title(str(titles[k]), fontsize=10)
    fig.tight_layout()

    if output_name is not None:
        _save_or_show(fig, output_name, subdir, dpi=dpi, close=True)
    return fig


# ----------------------------------------------------------------------
# Genes: helpers
# ----------------------------------------------------------------------


def _gene_expression(
    adata, gene, layer=None, log1p=True, norm_mode="none", percentile_range=(1, 99)
):
    """Expression of ``gene`` for every row of ``adata``, transformed as for the overlays."""
    if gene not in adata.var_names:
        raise ValueError(f"Gene '{gene}' not found in adata.var_names")
    column = adata[:, gene]
    x = column.layers[layer] if layer is not None else column.X
    x = x.toarray().ravel() if issparse(x) else np.asarray(x).ravel()
    x = x.astype(float)
    if log1p:
        x = np.log1p(x)
    if norm_mode == "zscore":
        sd = np.nanstd(x) or 1e-9
        x = (x - np.nanmean(x)) / sd
    elif norm_mode == "percentile":
        low, high = np.nanpercentile(x, percentile_range)
        if high == low:
            high = low + 1e-9
        x = np.clip((x - low) / (high - low), 0, 1)
    return x


def _color_range(values, vmin, vmax, norm_mode):
    """(vmin, vmax) for the colours: given ones, else 0..max (symmetric for z-scores)."""
    if vmin is not None and vmax is not None:
        return float(vmin), float(vmax)
    values = values[~np.isnan(values)] if len(values) else values
    if len(values) == 0:
        return 0.0, 1.0
    if norm_mode == "zscore":
        m = max(abs(np.min(values)), abs(np.max(values))) or 1e-9
        return -m, m
    low, high = 0.0, float(np.max(values))
    return low, high if high > low else low + 1e-9


def _blend(values, ranges, colors):
    """Additive RGB colours for two genes: value scaled to 0..1 times each gene's colour."""
    rgb = np.zeros((len(values[0]), 3))
    for v, (lo, hi), color in zip(values, ranges, colors, strict=True):
        t = np.clip((v - lo) / ((hi - lo) or 1e-9), 0, 1)
        rgb += t[:, None] * np.array(to_rgb(color))
    return np.clip(rgb, 0, 1)


def _double_stain_key(ax, genes, ranges, colors, log1p, norm_mode):
    """Small 2-D colour key right of the plot: first gene left→right, second bottom→top."""
    n = 64
    t = np.linspace(0, 1, n)
    first, second = np.meshgrid(t, t)
    key = np.clip(
        first[..., None] * np.array(to_rgb(colors[0]))
        + second[..., None] * np.array(to_rgb(colors[1])),
        0,
        1,
    )
    inset = ax.inset_axes([1.03, 0.0, 0.18, 0.18])
    inset.imshow(key, origin="lower", extent=(*ranges[0], *ranges[1]), aspect="auto")
    inset.set_xlabel(_value_label(genes[0], log1p, norm_mode), fontsize=10, color="green")
    inset.set_ylabel(_value_label(genes[1], log1p, norm_mode), fontsize=10, color="red")
    inset.tick_params(labelsize=8)
    inset.set_title("both: yellow", fontsize=9)


def _value_label(gene, log1p, norm_mode):
    if log1p and norm_mode == "none":
        return f"{gene} (log1p)"
    if log1p:
        return f"{gene} (log1p + {norm_mode})"
    return gene if norm_mode == "none" else f"{gene} ({norm_mode})"


def _cluster_list(cluster_filter):
    if cluster_filter is None:
        return None
    if isinstance(cluster_filter, (str, int)):
        return [str(cluster_filter)]
    return [str(c) for c in cluster_filter]


def _cluster_palette(adata, cluster_key, cluster_palette):
    """{cluster (str): colour}: given, scanpy's stored colours, or the package palette."""
    if cluster_palette is not None:
        return {str(k): v for k, v in cluster_palette.items()}
    values = adata.obs[cluster_key]
    categories = [str(c) for c in values.astype("category").cat.categories]
    stored = adata.uns.get(f"{cluster_key}_colors")
    if stored is not None and len(stored) >= len(categories):
        return dict(zip(categories, stored, strict=False))
    return dict(zip(categories, _category_colors(len(categories)), strict=True))
