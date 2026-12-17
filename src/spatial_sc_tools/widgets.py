"""Interactive notebook tools (require ``%matplotlib widget``).

* :func:`launch_image_slicer` — cut a huge slide image into crops that ImageJ can handle,
  recording each crop's position in a JSON manifest.
* :func:`draw_bboxes` — draw one or several bounding boxes (e.g. regions to plot).
* :func:`edit_polygons` — inspect and fix polygons on the tissue image.
* :func:`choose_channels` — channels, colours and contrast of a multi-channel image, with a
  preview; saves an 8-bit RGB composite.

Each is finished with its closing button, which closes it, frees its memory and switches
plots back to inline mode.
"""

from __future__ import annotations

import html
import logging
import math
import os
import textwrap
import time
import warnings

import ipywidgets as widgets
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import shapely
from IPython.display import display
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.widgets import RectangleSelector
from PIL import Image
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.validation import explain_validity

from ._utils import PathLike, is_path, list_files
from .config import CROPS_SUBDIR, POLYGONS_SUBDIR, ROIS_SUBDIR, project_path
from .crops import (
    CROP_FORMATS,
    DEFAULT_INTENSITY_PERCENTILES,
    INTENSITY_SCALINGS,
    _check_percentiles,
    _edges_by_subdiv,
    _image_range,
    _make_bboxes,
    _parent_record,
    _parent_warning,
    _save_crops,
    find_crop_offset,
)
from .geometries import _points_in_areas, _polygon_patch, _polygon_path, _voronoi_in_area
from .images import (
    COMPOSITE_COLORS,
    IMAGE_SUFFIXES,
    _channel_image,
    _channels_last,
    _check_y_direction,
    _clip_limits,
    _composite_block,
    _composite_rgb,
    _crop_image,
    _display_ready,
    _format_limit,
    _is_channels_first,
    _orient_y,
    _tiff_axes,
    make_composite_image,
    open_image,
    read_thumbnail,
)

logger = logging.getLogger(__name__)


# Colours of the messages of every widget, by kind: red errors (nothing was done, eg
# "Draw a box first"), amber warnings (done, but check: eg an offset from a file name), blue
# notes about the image or the display (eg a crop loaded instead of an original, y upwards),
# plain text for results and instructions (saved, exported, the current box, how to draw).
MESSAGE_COLORS = {"error": "#c0392b", "warning": "#b9770e", "note": "#1f5fa8", "plain": None}
_MESSAGE_ICONS = {"error": "&#10007; ", "warning": "&#9888; ", "note": "", "plain": ""}

# Message boxes: lines single-spaced (an ipywidgets HTML widget otherwise gives every line the
# height of a widget row, 28 px); a gap only where the kind (colour) changes.
_MESSAGE_LINE_HEIGHT = 1.35
_MESSAGE_GAP = "0.5em"


def _message_html(text, kind="plain"):
    """``text`` (HTML, already escaped) as a message of ``kind``: coloured, with its icon. An
    inline span, for use inside a line; message boxes are filled with :func:`_messages_html`."""
    colour, icon = MESSAGE_COLORS[kind], _MESSAGE_ICONS[kind]
    if colour is None:
        return f"{icon}{text}"
    return f"<span style='color:{colour}'>{icon}{text}</span>"


def _messages_html(lines):
    """The content of a message box: ``lines`` of (text (HTML, already escaped), kind).
    Consecutive lines of one kind form a single-spaced block; blocks of different kinds are
    set apart by a small gap."""
    blocks = []
    for text, kind in lines:
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(text)
        else:
            blocks.append((kind, [text]))
    out = []
    for i, (kind, texts) in enumerate(blocks):
        gap = f"margin-top:{_MESSAGE_GAP};" if i else ""
        body = "<br>".join(_message_html(t, kind) for t in texts)
        out.append(f"<div style='line-height:{_MESSAGE_LINE_HEIGHT};{gap}'>{body}</div>")
    return "".join(out)


# ----------------------------------------------------------------------
# Finishing a widget
# ----------------------------------------------------------------------


def _finish_widget(ui, fig, summary_html: str, switch_to_inline: bool = True) -> None:
    """End an interactive widget: show ``summary_html`` in its place and free its memory.

    The figure is closed (removed from pyplot's registry) and the widgets are closed. With
    ``switch_to_inline``, plots go back to inline mode (``%matplotlib inline``), unless other
    interactive figures are still open: switching closes all figures.
    """
    import ipywidgets as widgets

    canvas = fig.canvas
    plt.close(fig)
    old = list(ui.children)
    note = _back_to_inline() if switch_to_inline else ""
    ui.children = (
        widgets.HTML(f"<div style='line-height:{_MESSAGE_LINE_HEIGHT}'>{summary_html}{note}</div>"),
    )
    for widget in [canvas, *old]:
        if isinstance(widget, widgets.Widget):
            _close_widget_tree(widget)


def _close_widget_tree(widget) -> None:
    for child in getattr(widget, "children", ()):
        _close_widget_tree(child)
    try:
        widget.close()
    except Exception:  # already closed, or not a real widget off-screen
        pass


def _require_widget_backend(function_name):
    """Raise a clear error unless plots are in widget mode (``%matplotlib widget``). Called
    by the widgets after their arguments and inputs are checked, just before their figure is
    made, so that a wrong input gives its own error also in inline mode."""
    backend = matplotlib.get_backend().lower()
    if "ipympl" not in backend and "widget" not in backend:
        raise RuntimeError(
            f"{function_name} needs the interactive backend. "
            "Run `%matplotlib widget` in the notebook first."
        )


def _back_to_inline() -> str:
    """Switch matplotlib back to inline plots if it is in widget mode and safe; a note."""
    import matplotlib

    backend = matplotlib.get_backend().lower()
    if "ipympl" not in backend and "widget" not in backend:
        return ""
    if plt.get_fignums():
        return (
            "<br><i>Other interactive figures are still open, so plots stay in widget mode: "
            "run <code>%matplotlib inline</code> when you are done with them.</i>"
        )
    try:
        from IPython import get_ipython
    except ImportError:
        return ""
    shell = get_ipython()
    if shell is None:
        return ""
    shell.run_line_magic("matplotlib", "inline")
    return "<br><i>Plots are inline again.</i>"


# ----------------------------------------------------------------------
# Image slicer (launch_image_slicer)
# ----------------------------------------------------------------------


def _make_thumbnail(image: np.ndarray, target_width: int = 1000) -> np.ndarray:
    """Resize a (small) image to ``target_width`` and make it RGB, for display. An image that
    is not 8-bit is stretched as in every display (:func:`_display_ready`)."""
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.round(_display_ready(image) * 255).astype(np.uint8)
    h, w = image.shape[:2]
    if w <= target_width:
        thumb = image
    else:
        th = int(round(h * target_width / float(w)))
        pil_img = Image.fromarray(image if image.ndim == 3 else image.squeeze())
        thumb = np.array(pil_img.resize((target_width, th), resample=Image.BILINEAR))
    if thumb.ndim == 2:
        thumb = np.stack([thumb] * 3, axis=-1)
    return thumb


# Slice mode defaults (launch_image_slicer's max_grid_drawn): the grid is drawn only up to this
# many parts on each side (more lines would hide the image and take long to draw); larger
# grids are counted, and saved all the same.
MAX_GRID_DRAWN = 100
# Slice mode default (confirm_crops_above): a grid of more crops than this is saved only after a
# second click.
CONFIRM_CROPS_ABOVE = 200


def _size_range(edges):
    """The sizes between consecutive ``edges``: "500", or "666-667" when they differ."""
    sizes = np.diff(edges)
    lo, hi = int(sizes.min()), int(sizes.max())
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


def _parent_text(parent):
    """What the slicer says about an image that is a crop (see crops._parent_record): a list
    of lines."""
    x, y = parent["crop_x"], parent["crop_y"]
    if parent.get("offset_from") == "file name":
        return [
            "A cropped image has been loaded instead of an original. All coordinates and "
            "offsets will be output relative to its original image, not the crop itself.",
            "Original image: not known (the crop is in no crop manifest).",
            f"This crop sits at ({x}, {y}) in relation to it, according to its file name: check "
            "that the name is right.",
        ]
    return [
        "A cropped image has been loaded instead of an original. All coordinates and offsets "
        "will be output relative to its original image, not the crop itself.",
        f"Original image: {parent['file_origin']}",
        f"This crop sits at ({x}, {y}) in relation to it.",
    ]


# Shown when the slicer displays the image with y upwards
_Y_UP_NOTE = (
    "y_direction up is for display only: Crops are always saved keeping the exact tissue area, "
    "but as they are in the image file (y_direction down), regardless of the display options."
)


# Crops of an image that is not 8-bit, scaled "local" (each to its own range).
_LOCAL_SCALING_NOTE = (
    "Local intensity scaling: each crop is converted to 8-bit with its own intensity range, so "
    "its brightness and contrast may not match the image seen here, nor other crops."
)


# Boxes drawn in the slicer ("Define box") and draw_bboxes: a margin around the image (of its
# longer side, on each side) where a drag can end and still count, and a minimum side length
# (pixels of the image shown), applied when the mouse button is released.
BOX_MARGIN = 0.03
# Zoom in / Zoom out toolbar buttons (draw_bboxes, the editor): factor per click.
ZOOM_STEP = 2.0
MIN_BOX_PX = 100
_BOX_MARGIN_COLOR = "#e6e6e6"  # light grey


def _check_number(name, value, *, above=None, at_least=None):
    """A clear error unless ``value`` is a number > ``above`` (or >= ``at_least``)."""
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if ok and above is not None:
        ok = value > above
    if ok and at_least is not None:
        ok = value >= at_least
    if not ok:
        limit = f"> {above}" if above is not None else f">= {at_least}"
        raise ValueError(f"{name} must be a number {limit}, not {value!r}")


def _check_zoom_step(zoom_step):
    if not (isinstance(zoom_step, (int, float, np.integer, np.floating)) and zoom_step > 1):
        raise ValueError(
            f"zoom_step must be a number > 1 (eg 2: twice as close), not {zoom_step!r}"
        )


def _check_min_box(min_box_px):
    if not (isinstance(min_box_px, (int, np.integer)) and min_box_px >= 1):
        raise ValueError(f"min_box_px must be a whole number of pixels >= 1, not {min_box_px!r}")


def _too_small(width, height, min_box_px):
    return width < min_box_px or height < min_box_px


def _too_small_message(name, width, height, min_box_px):
    return (
        f"The image is too small for boxes: {name} is {width} x {height} px, and a box is at "
        f"least {min_box_px} px on each side (min_box_px)."
    )


def _extend_from(anchor, direction, size, min_px):
    """A span of ``min_px`` from ``anchor`` in ``direction`` (+1/-1), inside 0..size (moved the
    other way where the image ends)."""
    if direction > 0:
        lo = anchor
        hi = lo + min_px
        if hi > size:
            hi, lo = size, size - min_px
    else:
        hi = anchor
        lo = hi - min_px
        if lo < 0:
            lo, hi = 0.0, float(min_px)
    return float(lo), float(hi)


def _fit_box_axis(new_lo, new_hi, prev, start, end, size, min_px):
    """One axis (x or y) of a box when the mouse button is released: inside 0..size, at least
    ``min_px`` long.

    ``new_lo``, ``new_hi``: the box as drawn (may reach into the margin); ``prev``: the box
    before (None for a new box); ``start``, ``end``: where the drag started and ended (None
    if not known). A new box too short: from where the drag started (cut to the image: a
    drag started in the margin starts at the image border) in the direction dragged. A box
    resized: the edge not moved stays, the moved edge at least ``min_px`` from it. A box moved
    whole: kept inside the image."""

    def inside(v):
        return min(max(float(v), 0.0), float(size))

    if prev is not None:
        p_lo, p_hi = prev
        if new_lo == p_lo and new_hi == p_hi:  # this axis untouched
            return inside(new_lo), inside(new_hi)
        if new_lo != p_lo and new_hi != p_hi and np.isclose(new_hi - new_lo, p_hi - p_lo):
            span = min(new_hi - new_lo, size)  # moved whole: kept inside, same size
            lo = min(max(new_lo, 0.0), size - span)
            return float(lo), float(lo + span)
        if new_lo == p_lo or new_hi == p_hi:  # one edge moved
            fixed, moved = (p_lo, new_hi) if new_lo == p_lo else (p_hi, new_lo)
            fixed, moved = inside(fixed), inside(moved)
            if abs(moved - fixed) >= min_px:
                return min(fixed, moved), max(fixed, moved)
            direction = (
                1 if moved > fixed else -1 if moved < fixed else (1 if new_lo == p_lo else -1)
            )
            return _extend_from(fixed, direction, size, min_px)
    # a new box
    start = new_lo if start is None else start
    end = new_hi if end is None else end
    lo, hi = sorted((inside(start), inside(end)))
    if hi - lo >= min_px:
        return lo, hi
    return _extend_from(inside(start), 1 if end >= start else -1, size, min_px)


# Colours offered for the slicer's box and grid preview.
SLICER_BOX_COLORS = ["black", "white", "red", "yellow", "cyan", "magenta", "lime", "blue"]

# Height of the slicer's status box (about 8 lines; longer messages scroll inside it).
_SLICER_STATUS_HEIGHT = "160px"


class _ImageSlicer:
    def __init__(
        self,
        input_file_path,
        thumb_target_width=1000,
        default_grid=4,
        crop_format="tiff",
        jpeg_quality=95,
        switch_to_inline=True,
        crops_subdir=CROPS_SUBDIR,
        y_direction="down",
        box_color="black",
        intensity_scaling="global",
        intensity_percentiles=DEFAULT_INTENSITY_PERCENTILES,
        min_box_px=MIN_BOX_PX,
        max_grid_drawn=MAX_GRID_DRAWN,
        confirm_crops_above=CONFIRM_CROPS_ABOVE,
        box_margin=BOX_MARGIN,
    ):
        _check_y_direction(y_direction)
        _check_min_box(min_box_px)
        if not (isinstance(max_grid_drawn, (int, np.integer)) and max_grid_drawn >= 1):
            raise ValueError(f"max_grid_drawn must be a whole number >= 1, not {max_grid_drawn!r}")
        if confirm_crops_above is not None and not (
            isinstance(confirm_crops_above, (int, np.integer)) and confirm_crops_above >= 1
        ):
            raise ValueError(
                "confirm_crops_above must be a whole number >= 1 or None, not "
                f"{confirm_crops_above!r}"
            )
        self.max_grid_drawn = int(max_grid_drawn)
        _check_number("box_margin", box_margin, at_least=0)
        self.box_margin = float(box_margin)
        self.confirm_crops_above = confirm_crops_above
        self.min_box_px = int(min_box_px)
        self._box_prev = None  # the box after the last release, in image pixels
        if intensity_scaling not in INTENSITY_SCALINGS:
            raise ValueError(
                f"intensity_scaling must be one of {INTENSITY_SCALINGS}, not {intensity_scaling!r}"
            )
        _check_percentiles(intensity_percentiles)
        self.intensity_scaling = intensity_scaling
        self._local_scaling = False  # set once the image is open: local and not 8-bit
        self.intensity_percentiles = (
            None if intensity_percentiles is None else tuple(intensity_percentiles)
        )
        self._global_range = None  # the whole image's range: read on the first save
        self.y_direction = y_direction
        self.initial_box_color = box_color
        self.switch_to_inline = switch_to_inline
        self.crops_subdir = crops_subdir
        if crop_format not in CROP_FORMATS:
            raise ValueError(f"crop_format must be one of {CROP_FORMATS}, not {crop_format!r}")
        self.input_file_path = project_path(input_file_path)
        self.default_grid = default_grid
        self.initial_format = crop_format
        self.jpeg_quality = jpeg_quality
        # Opened lazily: pixels are read from disk only for the thumbnail and each crop.
        self.img = open_image(self.input_file_path)
        if _is_channels_first(self.img.shape):
            raise NotImplementedError(
                f"Image has shape {self.img.shape} (channels first); the slicer currently "
                "expects (height, width) or (height, width, channels)."
            )
        self.height, self.width = self.img.shape[:2]
        self._local_scaling = intensity_scaling == "local" and np.dtype(self.img.dtype) != np.uint8
        if _too_small(self.width, self.height, self.min_box_px):
            raise ValueError(
                _too_small_message(self.input_file_path.name, self.width, self.height,
                                   self.min_box_px)
            )  # fmt: skip
        logger.info("Opened: %s", self.input_file_path)
        logger.info("Image shape: %s, dtype: %s", self.img.shape, self.img.dtype)
        # The file as recorded in the crop manifest? (warns if it seems altered)
        find_crop_offset(self.input_file_path, crops_subdir)
        # A crop (or composite) of an original: its crops get positions in the original
        # (looked for in crops_subdir, then in the image's own folder; else the offset in its
        # name: warned about when crops are saved)
        self.parent = _parent_record(
            self.input_file_path.name, crops_subdir, self.input_file_path.parent
        )
        if self.parent is not None:
            logger.info("%s", " ".join(_parent_text(self.parent)))
        # crops and manifests in two folders, or an offset from the name only: said at once
        # (amber, with the notes) rather than only when saving
        self._parent_warning = (
            None
            if self.parent is None
            else _parent_warning(self.input_file_path.name, self.parent, crops_subdir)
        )
        self._session_warnings = []  # every other warning of a save this session, once

        # Read a preview large enough that its width is at least thumb_target_width.
        long_side = int(np.ceil(thumb_target_width * max(self.height, self.width) / self.width))
        preview, _, _ = read_thumbnail(self.input_file_path, max_px=long_side)
        self.thumb = _make_thumbnail(preview, thumb_target_width)
        self.thumb_H, self.thumb_W = self.thumb.shape[:2]

        self.grid_lines = []
        self.rect_selector = None
        self.saved_paths = []  # every crop saved since the cropper opened (each file once)
        self._confirmed_grid = None  # the large grid a first save click asked about

        self._build_ui()
        self._wire_events()
        self._initial_preview()

    def _build_ui(self):
        # The canvas is embedded in the widget below; without ioff, ipympl would also show
        # it on its own after the cell finishes, below the controls and the status box.
        # A margin around the preview (box_margin of its longer side), where a drag can end
        # and still count; the preview is placed exactly (its edges are the image's edges).
        self._margin_t = self.box_margin * max(self.thumb_W, self.thumb_H)
        m = self._margin_t
        with plt.ioff():
            self.fig, self.ax = plt.subplots(
                figsize=((self.thumb_W + 2 * m) / 100, (self.thumb_H + 2 * m) / 100), dpi=100
            )
        # The figure has the shape of the preview and its margin, so the image fills it
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.fig.patch.set_facecolor(_BOX_MARGIN_COLOR)
        self.ax.imshow(self.thumb, extent=(0, self.thumb_W, self.thumb_H, 0))
        self.ax.set_xlim(-m, self.thumb_W + m)
        self.ax.set_ylim(self.thumb_H + m, -m)
        _orient_y(self.ax, self.y_direction)
        self.ax.set_axis_off()
        try:
            self.ax.set_navigate(False)
        except Exception:
            pass
        try:
            self.fig.canvas.toolbar_visible = False
            self.fig.canvas.header_visible = False
            self.fig.canvas.footer_visible = False
            self.fig.canvas.resizable = False
        except Exception:
            pass

        self.mode = widgets.ToggleButtons(
            options=["Define box", "Slice"], value="Define box", description="Mode:"
        )
        self.slice_choice = widgets.RadioButtons(
            options=["Define subdivisions", "Define slice size"],
            value="Define subdivisions",
            description="Slice by:",
        )
        self.nx_widget = widgets.BoundedIntText(
            value=self.default_grid,
            min=1,
            max=10000,
            step=1,
            description="X parts:",
            continuous_update=True,  # the grid follows each keystroke
        )
        self.ny_widget = widgets.BoundedIntText(
            value=self.default_grid,
            min=1,
            max=10000,
            step=1,
            description="Y parts:",
            continuous_update=True,  # the grid follows each keystroke
        )

        quarter_w = max(1, int(round(self.width / 4)))
        quarter_h = max(1, int(round(self.height / 4)))
        self.tilew_widget = widgets.BoundedIntText(
            value=quarter_w,
            min=1,
            max=10_000_000,
            step=1,
            description="Tile W:",
            continuous_update=True,
        )
        self.tileh_widget = widgets.BoundedIntText(
            value=quarter_h,
            min=1,
            max=10_000_000,
            step=1,
            description="Tile H:",
            continuous_update=True,
        )

        self.format = widgets.ToggleButtons(
            options=[("Save TIFF crops (lossless)", "tiff"), ("Save JPEG crops (small)", "jpeg")],
            value=self.initial_format,
            description="Format:",
            style={"button_width": "190px"},
            tooltips=[
                "Lossless LZW TIFF, opens directly in ImageJ (larger files)",
                "Plain .jpg file, opens directly in ImageJ (about 10x smaller, slightly lossy)",
            ],
        )
        self.save_btn = widgets.Button(description="Save crops", button_style="success")
        self.finish_btn = widgets.Button(
            description="Save & finish",
            button_style="success",
            icon="check",
            tooltip="Save the crops, then close the cropper and free its memory",
        )
        self.close_btn = widgets.Button(
            description="Close without cropping",
            icon="times",
            layout=widgets.Layout(width="190px"),
            tooltip="Close the cropper without saving (crops saved earlier with 'Save crops' "
            "stay), free its memory and switch plots back to inline",
        )
        colors = SLICER_BOX_COLORS + (
            [self.initial_box_color] if self.initial_box_color not in SLICER_BOX_COLORS else []
        )
        self.box_color = widgets.Dropdown(
            options=colors,
            value=self.initial_box_color,
            description="Box colour:",
            layout=widgets.Layout(width="200px"),
        )
        # Fixed height: new messages scroll inside the box instead of resizing the widget.
        # Messages, coloured by kind (_message_html); longer ones scroll inside the box
        self.status = widgets.HTML(
            layout=widgets.Layout(
                border="1px solid #ddd", height=_SLICER_STATUS_HEIGHT, overflow="auto"
            )
        )
        self._status_lines = []

        self.subdiv_box = widgets.HBox([self.nx_widget, self.ny_widget])
        self.tilesize_box = widgets.HBox([self.tilew_widget, self.tileh_widget])
        self.inputs_box = widgets.VBox([self.slice_choice, self.subdiv_box])

        # Controls above the image, messages below it. The slice inputs are only shown in
        # "Slice" mode (so the image moves down a little when switching to it).
        self.ui = widgets.VBox(
            [
                widgets.HBox([self.mode, self.box_color]),
                self.inputs_box,
                self.format,
                widgets.HBox([self.save_btn, self.finish_btn, self.close_btn]),
                # Off-screen (e.g. in tests) the canvas is not a widget: a placeholder instead.
                self.fig.canvas
                if isinstance(self.fig.canvas, widgets.DOMWidget)
                else widgets.Output(),
                self.status,
            ]
        )
        display(self.ui)

    def _clear_grid(self):
        for ln in self.grid_lines:
            try:
                ln.remove()
            except Exception:
                pass
        self.grid_lines = []
        self.fig.canvas.draw_idle()

    def _draw_grid(self, xs, ys):
        """Draw the grid with column edges ``xs`` and row edges ``ys`` (image pixels): one
        line per edge, in the box colour."""
        self._clear_grid()
        sx, sy = self.thumb_W / self.width, self.thumb_H / self.height
        segments = [[(x * sx, 0), (x * sx, self.thumb_H)] for x in xs]
        segments += [[(0, y * sy), (self.thumb_W, y * sy)] for y in ys]
        lines = LineCollection(segments, colors=self.box_color.value, gid="grid")
        self.ax.add_collection(lines)
        self.grid_lines = [lines]
        self.fig.canvas.draw_idle()

    def _destroy_selector(self):
        if self.rect_selector is not None:
            try:
                self.rect_selector.set_active(False)
            except Exception:
                pass
            try:
                self.rect_selector.set_visible(False)
            except Exception:
                pass
            try:
                self.rect_selector.disconnect_events()
            except Exception:
                pass
            for attr in ("_selection_artist", "_selection_box", "_shape_artist"):
                try:
                    artist = getattr(self.rect_selector, attr, None)
                    if artist is not None:
                        artist.remove()
                except Exception:
                    pass
            for attr in ("_handles", "_handle_artists"):
                try:
                    handles = getattr(self.rect_selector, attr, None)
                    if handles is not None:
                        for h in handles if isinstance(handles, (list, tuple)) else [handles]:
                            try:
                                h.remove()
                            except Exception:
                                pass
                except Exception:
                    pass
            self.rect_selector = None

        for art in list(self.ax.get_children()):
            gid = getattr(art, "get_gid", lambda: None)()
            if gid in {"box_selection", "box_handle"}:
                try:
                    art.remove()
                except Exception:
                    pass
        self.fig.canvas.draw_idle()

    def _enable_box_draw(self):
        if self.rect_selector is not None:
            try:
                self.rect_selector.set_visible(True)
                self.rect_selector.set_active(True)
                return
            except Exception:
                pass
        self.rect_selector = RectangleSelector(
            self.ax,
            self._on_box_select,
            useblit=False,
            interactive=True,
            button=[1],
            minspanx=1,
            minspany=1,
            spancoords="pixels",
            drag_from_anywhere=False,  # drag inside the box: a new box; to move it: centre
            props=dict(
                facecolor="none",
                edgecolor=self.box_color.value,
                linewidth=2,
                alpha=1.0,
                gid="box_selection",
            ),
            handle_props=dict(
                alpha=1.0,
                gid="box_handle",
                markeredgecolor=self.box_color.value,
                markerfacecolor="white",
            ),
        )

    def _on_box_color(self, change):
        """New colour for the box drawn and the grid preview."""
        colour = change["new"]
        if self.rect_selector is not None:
            self.rect_selector.set_props(edgecolor=colour)
            self.rect_selector.set_handle_props(markeredgecolor=colour)
        for line in self.grid_lines:
            line.set_color(colour)
        self.fig.canvas.draw_idle()

    def _on_mode_change(self, change):
        self._show_mode(change["new"])

    def _show_mode(self, mode):
        """Set up the controls and the image for "Define box" or "Slice"."""
        self._clear_grid()
        self._destroy_selector()
        slicing = mode == "Slice"
        hidden = None if slicing else "none"
        self.inputs_box.layout.display = hidden
        if slicing:
            self._update_grid()  # the grid of the current settings (with the notes)
        else:
            self._enable_box_draw()
            self._clear_status()
            self._print("Define box: drag on the image to draw the box, then 'Save crop'.")
            self._print_notes()
        # one box in "Define box", a grid of them in "Slice"
        self.save_btn.description = "Save crops" if slicing else "Save crop"

    def _clear_status(self):
        self._status_lines = []
        self.status.value = ""

    def _print(self, text, kind="plain"):
        """Add a line to the status box, coloured by ``kind`` (error, warning, note, plain)."""
        self._status_lines.append((html.escape(str(text)), kind))
        self.status.value = _messages_html(self._status_lines)

    def _unprint(self, text):
        """Remove a line printed with :meth:`_print` (eg a progress message once done)."""
        self._status_lines = [
            line for line in self._status_lines if line[0] != html.escape(str(text))
        ]
        self.status.value = _messages_html(self._status_lines)

    def _print_notes(self):
        """Notes that stay true for the whole session, shown under each mode's message: a crop
        loaded instead of an original, the display with y upwards, and local intensity
        scaling (crops that may not look like the preview)."""
        for text, kind in self._notes():
            self._print(text, kind)

    def _notes(self):
        """The notes of :meth:`_print_notes`, as (text, kind) lines (text not escaped)."""
        lines = []
        if self.parent is not None:
            lines += [(line, "note") for line in _parent_text(self.parent)]
        if self._parent_warning:
            lines.append((self._parent_warning, "warning"))
        if self.y_direction == "up":
            lines.append((_Y_UP_NOTE, "note"))
        if self._local_scaling:
            lines.append((_LOCAL_SCALING_NOTE, "warning"))
        return lines

    def _session_messages_html(self):
        """The notes and the warnings of this session's saves, for the closing summary."""
        lines = self._notes() + [(w, "warning") for w in self._session_warnings]
        if not lines:
            return ""
        block = _messages_html([(html.escape(t), k) for t, k in lines])
        return f"<div style='margin-top:{_MESSAGE_GAP}'>{block}</div>"

    def _on_slice_choice(self, change):
        self.inputs_box.children = [
            self.slice_choice,
            self.subdiv_box if change["new"] == "Define subdivisions" else self.tilesize_box,
        ]
        self._update_grid()

    def _grid_edges(self):
        """Column and row edges (image pixels) of the grid the Slice inputs define. With y
        upwards the rows start at the image's last row, the top of the view (see
        :meth:`_grid_boxes`)."""
        if self.slice_choice.value == "Define subdivisions":
            xs = _edges_by_subdiv(self.width, max(1, int(self.nx_widget.value)))
            ys = _edges_by_subdiv(self.height, max(1, int(self.ny_widget.value)))
        else:
            tile_w = max(1, int(self.tilew_widget.value))
            tile_h = max(1, int(self.tileh_widget.value))
            xs = [*range(0, self.width, tile_w), self.width]
            ys = [*range(0, self.height, tile_h), self.height]
        if self.y_direction == "up":
            ys = sorted(self.height - y for y in ys)
        return xs, ys

    def _grid_boxes(self):
        """The (top, bottom, left, right) boxes of the grid the Slice inputs define, row by
        row from the top left of the view. The grid starts there, so smaller remainder tiles
        are at the bottom and right of the view: with y upwards (the image's first row at the
        bottom of the view) the rows are mirrored, starting at the image's last row."""
        if self.slice_choice.value == "Define subdivisions":
            boxes = _make_bboxes(
                self.width, self.height,
                nx=max(1, int(self.nx_widget.value)), ny=max(1, int(self.ny_widget.value)),
            )  # fmt: skip
        else:
            boxes = _make_bboxes(
                self.width, self.height,
                tile_w=max(1, int(self.tilew_widget.value)),
                tile_h=max(1, int(self.tileh_widget.value)),
            )  # fmt: skip
        if self.y_direction == "up":  # first row of the list: the top of the view
            boxes = [(self.height - b, self.height - t, x0, x1) for t, b, x0, x1 in boxes]
        return boxes

    def _update_grid(self, _=None):
        """Slice mode: show the grid of the current inputs (called on every change of them,
        and before saving), with its size in the status box. Drawn up to max_grid_drawn parts
        on each side."""
        if self.mode.value != "Slice":
            return
        xs, ys = self._grid_edges()
        nx, ny = len(xs) - 1, len(ys) - 1
        self._clear_status()
        self._print(
            f"Grid: {nx} x {ny} = {nx * ny} crop(s) of {_size_range(xs)} x {_size_range(ys)} "
            "px. 'Save crops' saves them all."
        )
        if nx > self.max_grid_drawn or ny > self.max_grid_drawn:
            self._clear_grid()
            self._print(
                f"The grid is not drawn: more than {self.max_grid_drawn} parts on a side.", "note"
            )
        else:
            self._draw_grid(xs, ys)
        self._print_notes()

    def _on_box_select(self, eclick, erelease):
        """On release: the box cut to the image and at least ``min_box_px`` on each side
        (see _fit_box_axis), shown as it will be saved."""
        sx, sy = self.width / self.thumb_W, self.height / self.thumb_H  # image px per preview px
        xmin, xmax, ymin, ymax = self.rect_selector.extents
        prev = self._box_prev
        x_lo, x_hi = _fit_box_axis(
            xmin * sx, xmax * sx, None if prev is None else prev[0:2],
            None if eclick.xdata is None else eclick.xdata * sx,
            None if erelease.xdata is None else erelease.xdata * sx, self.width, self.min_box_px,
        )  # fmt: skip
        y_lo, y_hi = _fit_box_axis(
            ymin * sy, ymax * sy, None if prev is None else prev[2:4],
            None if eclick.ydata is None else eclick.ydata * sy,
            None if erelease.ydata is None else erelease.ydata * sy, self.height,
            self.min_box_px,
        )  # fmt: skip
        self._box_prev = (x_lo, x_hi, y_lo, y_hi)
        self.rect_selector.extents = (x_lo / sx, x_hi / sx, y_lo / sy, y_hi / sy)
        self.fig.canvas.draw_idle()
        top, bottom, left, right = self._selected_box()
        self._clear_status()
        self._print(
            f"Selected box (original px): top={top}, bottom={bottom}, left={left}, right={right}"
        )
        self._print_notes()

    def _selected_box(self):
        """The box drawn, as (top, bottom, left, right) in whole image pixels (rounded; the
        box was fitted on release, so its sides are at least ``min_box_px``)."""
        sx, sy = self.width / self.thumb_W, self.height / self.thumb_H
        xmin, xmax, ymin, ymax = self.rect_selector.extents
        left, right = (min(max(round(v * sx), 0), self.width) for v in (xmin, xmax))
        top, bottom = (min(max(round(v * sy), 0), self.height) for v in (ymin, ymax))
        return top, bottom, left, right

    def _crop_value_range(self):
        """The whole image's intensity range, for "global" scaling of images that are not
        8-bit: read once (on the first save) and reused. None otherwise."""
        if self.intensity_scaling != "global" or np.dtype(self.img.dtype) == np.uint8:
            return None
        if self._global_range is None:
            self._print(
                "Reading the whole image once for its intensity range (one scaling for all "
                "crops)...", "note",
            )  # fmt: skip
            self._global_range = _image_range(self.img, self.intensity_percentiles)
        return self._global_range

    def _on_save_clicked(self, _):
        self._clear_status()
        boxes = []
        crop_mode = "manual_box"

        if self.mode.value == "Slice":
            # the grid as the inputs say now (also a value typed just before the click)
            self._update_grid()
            self._clear_status()
            xs, ys = self._grid_edges()
            n_crops = (len(xs) - 1) * (len(ys) - 1)
            grid = (self.slice_choice.value, xs[1], ys[1], n_crops)
            limit = self.confirm_crops_above
            if limit is not None and n_crops > limit and self._confirmed_grid != grid:
                self._confirmed_grid = grid  # a second click with the same numbers saves
                self._print(
                    f"This grid gives {n_crops} crops (more than {limit}). Click "
                    "'Save crops' or 'Save & finish' again to save them all, or change the "
                    "numbers.",
                    "warning",
                )
                return False
            self._confirmed_grid = None
            boxes = self._grid_boxes()
            crop_mode = (
                "grid_subdivision"
                if self.slice_choice.value == "Define subdivisions"
                else "tile_size"
            )
        elif self.mode.value == "Define box":
            if self.rect_selector is None:
                self._print("No box drawn yet: drag on the image first.", "error")
                return False
            try:
                xmin, xmax, ymin, ymax = self.rect_selector.extents
            except Exception:
                xmin = xmax = ymin = ymax = None
            if None in (xmin, xmax, ymin, ymax) or abs(xmax - xmin) == 0 or abs(ymax - ymin) == 0:
                self._print("No valid box drawn yet: drag on the image first.", "error")
                return False
            boxes = [self._selected_box()]

        if not boxes:
            self._print(
                "Nothing to save yet. Drag a box, then click 'Save crop'.",
                "error",
            )
            return False

        saving = f"Saving {len(boxes)} crop(s)... large crops can take a while."
        self._print(saving)  # removed again when done, whatever the outcome

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out_paths, manifest_path = _save_crops(
                    self.img,
                    boxes,
                    self.crops_subdir,
                    self.input_file_path.name,
                    crop_mode=crop_mode,
                    file_format=self.format.value,
                    jpeg_quality=self.jpeg_quality,
                    intensity_scaling=self.intensity_scaling,
                    intensity_percentiles=self.intensity_percentiles,
                    value_range=self._crop_value_range(),
                    image_folder=self.input_file_path.parent,
                )
        except Exception as e:
            self._unprint(saving)
            self._print(f"Save failed: {type(e).__name__}: {e}", "error")
            return False
        self._unprint(saving)

        total_px = sum((b[1] - b[0]) * (b[3] - b[2]) for b in boxes)
        coverage = 100.0 * total_px / float(self.width * self.height)

        kind = "lossless TIFF" if self.format.value == "tiff" else "JPEG"
        self._print(f"Saved {len(out_paths)} crop(s) as {kind} (opens directly in ImageJ).")
        for w in caught:  # e.g. an earlier crop of another size overwritten
            message = str(w.message)
            if message == self._parent_warning:
                continue  # shown with the notes already
            self._print(message, "warning")
            if message not in self._session_warnings:
                self._session_warnings.append(message)
        self._print(f"Coverage of the image cropped: {coverage:.2f}%")
        self._print_notes()
        self._print(f"Metadata written to: {manifest_path}")
        self._print("Examples:")
        for p in out_paths[:5]:
            self._print(f" • {p}")
        if len(out_paths) > 5:
            self._print(f" ... and {len(out_paths) - 5} more.")
        self.last_saved = (out_paths, manifest_path, [str(w.message) for w in caught])
        self.saved_paths += [p for p in out_paths if p not in self.saved_paths]
        # something is saved now: closing no longer means "without cropping"
        self.close_btn.description = "Close"
        self.close_btn.tooltip = (
            f"Close the cropper (the {len(self.saved_paths)} crop(s) saved stay), free its "
            "memory and switch plots back to inline"
        )
        return True

    def _on_finish_clicked(self, _):
        """Save, then close the cropper and free its memory (image, preview, figure)."""
        if not self._on_save_clicked(None):
            return
        out_paths, manifest_path, _ = self.last_saved
        session = self.saved_paths
        items = "".join(f"<li>{html.escape(p.name)}</li>" for p in session[:10])
        more = f"<li>... and {len(session) - 10} more</li>" if len(session) > 10 else ""
        summary = (
            f"<b>&#10003; Cropper finished</b>: {len(out_paths)} crop(s) "
            f"saved now, {len(session)} in this session, in "
            f"{html.escape(str(manifest_path.parent))}<ul>{items}{more}</ul>"
            f"Manifest: {html.escape(manifest_path.name)}{self._session_messages_html()}"
        )
        _finish_widget(self.ui, self.fig, summary, self.switch_to_inline)
        self.img = self.thumb = self.fig = self.ax = None  # free the image and preview

    def _on_close_clicked(self, _):
        """Close the cropper (without saving the box drawn); free its memory; back to inline."""
        if self.saved_paths:
            summary = (
                f"<b>Cropper closed.</b> The {len(self.saved_paths)} crop(s) saved in this "
                f"session stay in {html.escape(str(self.saved_paths[0].parent))}."
                f"{self._session_messages_html()}"
            )
        else:
            summary = "<b>Cropper closed without cropping.</b>"
        if self.rect_selector is not None:
            self.rect_selector.disconnect_events()
            self.rect_selector = None
        _finish_widget(self.ui, self.fig, summary, self.switch_to_inline)
        self.img = self.thumb = self.fig = self.ax = None  # free the image and preview

    def _wire_events(self):
        self.mode.observe(self._on_mode_change, names="value")
        self.box_color.observe(self._on_box_color, names="value")
        self.close_btn.on_click(self._on_close_clicked)
        self.slice_choice.observe(self._on_slice_choice, names="value")
        for box in (self.nx_widget, self.ny_widget, self.tilew_widget, self.tileh_widget):
            box.observe(self._update_grid, names="value")
        self.save_btn.on_click(self._on_save_clicked)
        self.finish_btn.on_click(self._on_finish_clicked)

    def _initial_preview(self):
        # Opens in "Define box" mode; "Slice" starts with a default_grid x default_grid grid.
        self._show_mode(self.mode.value)


def launch_image_slicer(
    input_file_path: PathLike,
    thumb_target_width: int = 1000,
    default_grid: int = 4,
    crop_format: str = "tiff",
    jpeg_quality: int = 95,
    switch_to_inline: bool = True,
    *,
    crops_subdir: PathLike = CROPS_SUBDIR,
    y_direction: str = "down",
    box_color: str = "black",
    intensity_scaling: str = "global",
    intensity_percentiles=DEFAULT_INTENSITY_PERCENTILES,
    min_box_px: int = MIN_BOX_PX,
    max_grid_drawn: int = MAX_GRID_DRAWN,
    confirm_crops_above: int | None = CONFIRM_CROPS_ABOVE,
    box_margin: float = BOX_MARGIN,
):
    """Open an interactive widget to cut a large image into crops.

    Two modes: "Define box" (selected when the widget opens) saves a single rectangle drawn
    on the preview; "Slice" cuts the whole image into a grid, by number of parts
    (``default_grid`` x ``default_grid`` to start with) or by tile size. The grid is drawn
    as the numbers are typed, with its size in the status box ("Grid: 4 x 2 = 8 crop(s) of
    500 x 750 px"), up to ``max_grid_drawn`` (100) parts on a side (a larger grid is
    counted, not drawn); the save buttons use the numbers as they are when clicked. The
    grid starts at the top left of the view, so smaller remainder tiles are at its bottom
    and right (with ``y_direction="up"``: rows from the image's last row). A grid
    of more than ``confirm_crops_above`` (200) crops is saved only after a second click,
    the first one asks. The controls are above the preview, the messages in a box of fixed
    height below it. Crops are written to ``crops_subdir`` of the project directory
    (default "processed microscopy images"), and their positions are recorded in
    ``<image>_crops_metadata.json`` in the same folder. A toggle chooses the file format:
    TIFF (lossless LZW) or JPEG (a plain .jpg file, about 10x smaller, slightly lossy).
    Both open directly in ImageJ, as one colour image.

    Parameters
    ----------
    input_file_path
        Path to the full-resolution TIFF (relative paths: inside the project directory, see
        :func:`set_project_dir`). It is opened lazily, so its size is not limited by the
        available memory.
    thumb_target_width
        Width of the preview in screen pixels.
    default_grid
        Number of parts in x and y of the grid shown when "Slice" is chosen.
    crop_format
        Format selected when the widget opens: ``"tiff"`` (default) or ``"jpeg"``.
    jpeg_quality
        JPEG quality, 1-100 (default 95). Colour is stored at full resolution (no chroma
        subsampling), so edges stay sharp for tracing.
    switch_to_inline
        After "Save & finish", which closes the cropper and frees its memory, switch plots
        back to inline mode (unless other interactive figures are open). Default True.
    crops_subdir
        Folder for the crops and their manifest, inside the project directory (created if
        missing). Default ``"processed microscopy images"``. Functions that look up crop offsets
        (:func:`to_original_coordinates`, :func:`draw_bboxes`, ...) take the same argument
        with the same default: pass the same value to all of them.
    y_direction
        ``"down"`` (default): y grows downwards, as in ImageJ and image viewers (the image
        looks as in the file). ``"up"``: y grows upwards (the image upside down). Only the
        display changes: coordinates are the same either way, and crops are saved as they are
        in the image file (y down); the status box says so.

    box_color
        Colour of the box drawn and of the grid preview at the start (any matplotlib
        colour); it can be changed in the cropper ("Box colour"). Default ``"black"``.
    intensity_scaling, intensity_percentiles
        Only for images that are not 8-bit (eg 16-bit fluorescence; 8-bit images such as
        H&E are saved as they are): crops are saved as 8-bit, a low and a high value becoming
        0 and 255 (values outside clipped). ``intensity_percentiles=None`` (default): the clip
        rule, 0.05 % of the pixels at each end, at most 100, so a few very bright or dark
        pixels do not squeeze the contrast while a sparse signal (eg a few nuclei) stays in
        range; ``(low, high)``: two percentiles instead (``(0, 100)``: the plain min..max).
        ``intensity_scaling="global"`` (default): over the whole image, so all crops share one
        contrast (read once, on the first save, strip by strip: little memory, one pass over
        the file); ``"local"``: over each crop, so a crop may look brighter or darker than
        the preview (an amber note in the status box says so). The range used is recorded
        per crop in the crop manifest (``intensity_range``).
    min_box_px
        Smallest side of a box drawn in "Define box" mode, in pixels of the image (default
        100). When the mouse button is released, the box is cut to the image (a drag can end
        in the light grey margin around it, 3 % of its longer side) and made at least this
        long on each side: a new box from where the drag started (at the image border if it
        started in the margin) in the direction dragged; a box resized keeps the edge not
        moved. A plain click draws no box. An image with a side shorter than this is refused.
    max_grid_drawn
        Slice mode: the grid is drawn up to this many parts on each side (default 100); a
        larger grid is counted in the status box, not drawn (the lines would hide the image
        and take long to draw), and saved all the same.
    confirm_crops_above
        Slice mode: a grid of more crops than this (default 200) is saved only after a second
        click on a save button with the same numbers; the first click says how many crops it
        would give. None: never asked.
    box_margin
        Width of the light grey margin around the image, where a drag can end and still
        count, as a fraction of the image's longer side (default 0.03: 3 %).

    The image can itself be a crop (or a composite) listed in a crop manifest (the status box
    then says that a cropped image has been loaded instead of an original): its crops are
    then crops of the original image, with their positions (and the ``(<x> x <y>)`` in their
    names) in the original, named like the original's own crops and recorded with them (and
    the crop they were cut from, ``parent``), so :func:`to_original_coordinates` and
    :func:`draw_bboxes` place them correctly and :func:`plot_crop_locations` shows them on the
    original.

    "Save crop" ("Save crops" in Slice mode) keeps the cropper open for more crops; "Save &
    finish" saves and closes it; "Close without cropping" closes it without saving; after a
    first save it reads "Close" (the crops saved stay; the closing note counts all crops
    saved since the cropper opened). While a save runs the status box says "Saving ...";
    the line goes when it is done. Closing frees the cropper's memory and switches plots
    back to inline.
    Longer messages scroll inside the status box, so nothing moves.
    """
    return _ImageSlicer(
        input_file_path,
        thumb_target_width=thumb_target_width,
        default_grid=default_grid,
        crop_format=crop_format,
        jpeg_quality=jpeg_quality,
        switch_to_inline=switch_to_inline,
        crops_subdir=crops_subdir,
        y_direction=y_direction,
        box_color=box_color,
        intensity_scaling=intensity_scaling,
        intensity_percentiles=intensity_percentiles,
        min_box_px=min_box_px,
        max_grid_drawn=max_grid_drawn,
        confirm_crops_above=confirm_crops_above,
        box_margin=box_margin,
    )


# ----------------------------------------------------------------------
# Region selection (draw_bboxes)
# ----------------------------------------------------------------------


class BBoxResult:
    """The result of :func:`draw_bboxes`, filled in when the widget is closed with its button.

    single mode   -> .value is (xmin, ymin, xmax, ymax)
    multiple mode -> .value is [("region_name", (xmin, ymin, xmax, ymax)), ...]
    .source is the path of the image the boxes were drawn on.
    """

    def __init__(self, mode):
        self.mode = mode
        self.value = None
        self.source = None
        self.saved = False
        self.closed_without_selection = False

    def get(self):
        if self.closed_without_selection:
            raise RuntimeError("The widget was closed without a selection: nothing saved.")
        if not self.saved:
            raise RuntimeError("No bbox saved yet: draw in the widget and click 'Save' first.")
        return self.value

    def __repr__(self):
        status = (
            "closed without a selection"
            if self.closed_without_selection
            else "saved"
            if self.saved
            else "not saved yet"
        )
        return f"BBoxResult(mode={self.mode!r}, {status}, value={self.value!r})"


def _bbox_collect_tifs(image_subdir, image_name):
    """Resolve the folder + file name(s) into a list of tif paths."""
    folder = project_path(image_subdir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder.resolve()}")

    if image_name is None:  # no name -> every tif in the folder
        paths = list_files(folder, IMAGE_SUFFIXES)
        if not paths:
            raise FileNotFoundError(f"No image files (.tif, .jpg, ...) found in {folder.resolve()}")
        return paths

    names = [image_name] if isinstance(image_name, (str, os.PathLike)) else list(image_name)
    if not names:
        raise ValueError("`image_name` is an empty list.")
    paths = [folder / n for n in names]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Tif not found: {p.resolve()}")
    return paths


def _bbox_load_display(path, max_display_px):
    """Read a downsampled copy of a tif for display, without loading the full image.

    Returns (display_image, full_height, full_width). Bbox coordinates are always
    reported in full-resolution pixels.
    """
    disp, H, W = read_thumbnail(path, max_px=max_display_px)
    return _display_ready(disp), H, W  # as every display: multichannel first channel, stretch


# Room around the image in the bbox widget, in inches: tick labels (left, bottom, and half
# of the last x label on the right), title (top).
_BBOX_MARGINS = {"left": 0.75, "right": 0.3, "bottom": 0.4, "top": 0.35}


def _fit_figure_to_image(fig, width, height, max_size):
    """Give ``fig`` the shape of a ``width`` x ``height`` image, within ``max_size`` inches.

    The image box is as large as fits in ``max_size`` (minus the margins); the figure is that
    box plus the margins, so the image, shown with equal aspect, fills its axes exactly.
    """
    m = _BBOX_MARGINS
    room_w = max(max_size[0] - m["left"] - m["right"], 1.0)
    room_h = max(max_size[1] - m["bottom"] - m["top"], 1.0)
    scale = min(room_w / width, room_h / height)
    img_w, img_h = width * scale, height * scale
    fig_w, fig_h = img_w + m["left"] + m["right"], img_h + m["bottom"] + m["top"]
    fig.set_size_inches(fig_w, fig_h, forward=True)
    fig.subplots_adjust(
        left=m["left"] / fig_w,
        right=1 - m["right"] / fig_w,
        bottom=m["bottom"] / fig_h,
        top=1 - m["top"] / fig_h,
    )


def _bbox_saved_summary(result):
    """HTML confirming what was saved (shown in place of the widget when it closes)."""
    src = html.escape(result.source.name)
    head = (
        f"<b>&#10003; Saved</b> &nbsp;|&nbsp; image: {src}"
        "<br>Coordinates (xmin, ymin, xmax, ymax) are stored in the returned "
        "object; read them with <code>.get()</code>."
    )
    if result.mode == "single":
        return f"{head}<br><b>bbox:</b> <code>{result.value}</code>"
    if not result.value:
        return f"{head}<br><i>No regions were added.</i>"
    rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td><code>{b}</code></td></tr>" for n, b in result.value
    )
    return (
        f"{head}<table style='margin-top:4px'>"
        "<tr><th align='left'>region</th><th align='left'>bbox</th></tr>"
        f"{rows}</table>"
    )


def draw_bboxes(
    image_subdir=None,
    image_name=None,
    mode="single",
    max_display_px=2000,
    figsize=(8, 8),
    switch_to_inline=True,
    *,
    crops_subdir=CROPS_SUBDIR,
    y_direction="down",
    box_color="red",
    min_box_px=MIN_BOX_PX,
    box_margin=BOX_MARGIN,
    zoom_step=ZOOM_STEP,
):
    """Draw one or several bounding boxes on a cropped tif in an interactive widget.

    Parameters
    ----------
    image_subdir : str | Path | None
        Folder of the image(s), inside the project directory (see `set_project_dir`);
        ``""`` is the project directory itself, an absolute path is used as given.
        None (default): `crops_subdir`, where the slicer saves crops.
    image_name : str | list of str | None
        File name of the image inside `image_subdir`; only that file is loaded.
        A list of names shows a dropdown to switch between them.
        None shows a dropdown of every tif in the folder.
    mode : {"single", "multiple"}
        "single"   -> one box, exported as (xmin, ymin, xmax, ymax)
        "multiple" -> named boxes, exported as
                      [("region_name", (xmin, ymin, xmax, ymax)), ...]
    max_display_px : int
        Longest side of the displayed image. Affects display speed only.
    figsize : tuple
        Largest figure size in inches, (width, height). Each image gets a figure of its own
        shape that fits in this size (with room for the axis labels and the title), so
        there is no empty space above, below or beside it.
    switch_to_inline : bool
        After "Save & finish", switch plots back to inline mode (unless other interactive
        figures are open). Default True.
    crops_subdir : str | Path
        Folder of the crop manifest(s), inside the project directory, used to look up each
        image's crop offset. Default ``"processed microscopy images"`` (as in
        `launch_image_slicer`).
    y_direction : {"down", "up"}
        ``"down"`` (default): y grows downwards, as in ImageJ and image viewers (the image
        looks as in the file). ``"up"``: y grows upwards (the image upside down). Only the
        display changes: the boxes are in the same image coordinates either way.
    box_color : str
        Colour of the box being drawn at the start (any matplotlib colour); it can be
        changed in the widget ("Box colour"). Default ``"red"``. Regions already added (in
        "multiple" mode) keep the colour they were drawn with (outline and name), so regions
        can be told apart by colour.
    min_box_px : int
        Smallest side of a box, in pixels of the image shown (default 100). When the mouse
        button is released, the box is cut to the image (a drag can end in the light grey
        margin around it, 3 % of its longer side) and made at least this long on each side: a
        new box from where the drag started (at the image border if it started in the margin)
        in the direction dragged; a box resized keeps the edge not moved. A plain click draws
        no box. Images with a side shorter than this are left out of the list (named in the
        status line); an error if none is left.
    box_margin : float
        Width of the light grey margin around the image, where a drag can end and still
        count, as a fraction of the image's longer side (default 0.03: 3 %).
    zoom_step : float
        Factor of the toolbar's Zoom in / Zoom out buttons (default 2: twice as close or
        as far).

    Returns
    -------
    BBoxResult
        Filled when the widget is closed with its one button, which also frees its memory:
        "Save" in "single" mode (saves the box drawn), "Done & close" in "multiple" mode
        (keeps the regions added with "Add region"; a box drawn and named but not yet
        added is added first; for a box without a name, a first click warns and a second
        closes without it). With nothing drawn (or no region added), the button closes
        the widget without a selection: memory freed, plots back to inline, a warning in its
        place, ``.saved`` False and ``.closed_without_selection`` True. Read it in a later
        cell with `.value` (or `.get()`, which raises if nothing was saved).

    Notes
    -----
    Coordinates are in original-image (full-slide) pixels: each image's crop offset is
    looked up in the crop manifest in `crops_subdir`, then in its file name, else taken as
    (0, 0).

    In "multiple" mode all regions are drawn on one image (the image dropdown is locked
    after the first region): images of different slides do not share coordinates.
    "Remove last" removes the most recently added region.

    Coordinates follow slicing convention: img[ymin:ymax, xmin:xmax]
    (xmax and ymax are exclusive).

    Toolbar (the plot's sidebar): Home, Back/Forward, Pan, Zoom in and Zoom out (2 x around the
    centre of the view, out at most to the whole image). Boxes are drawn with no toolbar button
    pressed; there is no zoom-to-rectangle tool, which would compete with drawing.
    """
    if mode not in ("single", "multiple"):
        raise ValueError("mode must be 'single' or 'multiple'")
    return _bbox_widget(
        image_subdir,
        image_name,
        mode,
        max_display_px,
        figsize,
        switch_to_inline,
        crops_subdir=crops_subdir,
        y_direction=y_direction,
        box_color=box_color,
        min_box_px=min_box_px,
        box_margin=box_margin,
        zoom_step=zoom_step,
        require_backend="draw_bboxes",
    )


def _bbox_widget(
    image_subdir,
    image_name,
    mode,
    max_display_px,
    figsize,
    switch_to_inline=True,
    *,
    crops_subdir=CROPS_SUBDIR,
    y_direction="down",
    box_color="red",
    min_box_px=MIN_BOX_PX,
    box_margin=BOX_MARGIN,
    zoom_step=ZOOM_STEP,
    require_backend=None,
):
    """Build and show the bbox widget (also usable off-screen, e.g. in tests).
    ``require_backend``: the public function's name, to require widget mode once the inputs
    are checked (see :func:`_require_widget_backend`)."""
    _check_y_direction(y_direction)
    _check_min_box(min_box_px)
    _check_number("box_margin", box_margin, at_least=0)
    _check_zoom_step(zoom_step)
    if image_subdir is None:
        image_subdir = crops_subdir
    paths = _bbox_collect_tifs(image_subdir, image_name)
    # Images too small for a box of min_box_px are refused: left out of the list (named in
    # the status line), an error if none is left
    from .spatial_join import _image_size

    sizes = {p: _image_size(p) for p in paths}
    too_small = [p for p in paths if _too_small(*sizes[p], min_box_px)]
    if len(too_small) == len(paths):
        raise ValueError(_too_small_message(too_small[0].name, *sizes[too_small[0]], min_box_px))
    paths = [p for p in paths if p not in too_small]
    result = BBoxResult(mode)

    # The crop offset of the image shown (looked up again whenever another image is chosen).
    state = {
        "drawn": False,
        "H": 0,
        "W": 0,
        "source": None,
        "x0": 0,
        "y0": 0,
        "warned_unadded": False,  # multiple mode: told that an unnamed box is not added
        "box": None,  # the box after the last release (image pixels), for resizing
    }
    regions = []  # multiple mode: [(name, bbox), ...]
    region_artists = []  # multiple mode: (rectangle, label) per region

    # ---------------------------------------------------------------- figure
    if require_backend:
        _require_widget_backend(require_backend)
    with plt.ioff():  # embed the canvas ourselves
        fig, ax = plt.subplots(figsize=figsize)
    if hasattr(fig.canvas, "header_visible"):
        fig.canvas.header_visible = False
    toolbar = getattr(fig.canvas, "toolbar", None)
    if toolbar is not None and hasattr(toolbar, "toolitems"):
        # Zoom in / Zoom out buttons (as in the editor), instead of zooming to a rectangle,
        # which would compete with drawing boxes (drawn with no toolbar button pressed). The
        # browser side sends the method name of a button, which is called on the toolbar.
        toolbar.zoom_in = lambda *_: zoom(1 / zoom_step)
        toolbar.zoom_out = lambda *_: zoom(zoom_step)
        toolbar.toolitems = [
            t for t in toolbar.toolitems if t[0] not in ("Download", "Zoom")
        ] + [
            ("Zoom in", f"Zoom in ({zoom_step:g} x)", "search-plus", "zoom_in"),
            ("Zoom out", f"Zoom out ({zoom_step:g} x, at most the whole image)", "search-minus",
             "zoom_out"),
        ]  # fmt: skip

    # ---------------------------------------------------------------- widgets
    status = widgets.HTML()
    # One button: saves the result, then closes the widget and frees its memory.
    if mode == "single":
        finish_btn = widgets.Button(
            description="Save",
            button_style="success",
            icon="check",
            tooltip="Save the box drawn, then close the widget (without a box: close "
            "without a selection)",
        )
    else:
        finish_btn = widgets.Button(
            description="Done & close",
            button_style="success",
            icon="check",
            tooltip="Keep the regions added (a named box not yet added is added too), "
            "then close the widget (without regions: close without a selection)",
        )
    colour_box = widgets.Dropdown(
        options=SLICER_BOX_COLORS + ([box_color] if box_color not in SLICER_BOX_COLORS else []),
        value=box_color,
        description="Box colour:",
        layout=widgets.Layout(width="200px"),
    )
    dropdown = None
    if len(paths) > 1:
        dropdown = widgets.Dropdown(
            options=[(p.name, i) for i, p in enumerate(paths)],
            value=0,
            description="Image:",
            layout=widgets.Layout(width="70%"),
        )
    # Crop offset: explained in offset_info; entered by hand when it is not known for sure.
    offset_info = widgets.HTML()
    # (the box shown follows each keystroke, not only Enter or leaving the box)
    offset_x = widgets.BoundedIntText(
        value=0, min=0, max=10**7, description="Offset x:", continuous_update=True
    )
    offset_y = widgets.BoundedIntText(
        value=0, min=0, max=10**7, description="Offset y:", continuous_update=True
    )
    offset_boxes = widgets.HBox([offset_x, offset_y])
    if mode == "multiple":
        name_box = widgets.Text(placeholder="e.g. region_1", description="Region:")
        add_btn = widgets.Button(description="Add region", icon="plus")
        remove_btn = widgets.Button(description="Remove last", icon="minus")
        region_list = widgets.HTML("<i>No regions yet.</i>")

    # ---------------------------------------------------------------- helpers
    def say(msg, kind="plain"):
        """A message in the status line (HTML), coloured by kind (_messages_html)."""
        status.value = _messages_html([(msg, kind)])

    def current_bbox():
        """The drawn box in full-slide pixels, clipped to the image; None if it lies
        outside the image."""
        xmin, xmax, ymin, ymax = selector.extents
        W, H = state["W"], state["H"]
        xmin, xmax = (int(np.clip(round(v), 0, W)) for v in (xmin, xmax))
        ymin, ymax = (int(np.clip(round(v), 0, H)) for v in (ymin, ymax))
        if xmax <= xmin or ymax <= ymin:
            return None
        x0, y0 = state["x0"], state["y0"]
        return (xmin + x0, ymin + y0, xmax + x0, ymax + y0)

    def refresh_region_list():
        if not regions:
            region_list.value = "<i>No regions yet.</i>"
            return
        items = "".join(f"<li><b>{html.escape(n)}</b>: {b}</li>" for n, b in regions)
        region_list.value = f"<ol style='margin:0;line-height:{_MESSAGE_LINE_HEIGHT}'>{items}</ol>"

    def load(idx):
        src = paths[idx]
        label = src.name
        say(f"Loading {html.escape(label)} …")
        disp, H, W = _bbox_load_display(src, max_display_px)

        for im in list(ax.images):
            im.remove()
        ax.imshow(disp, cmap="gray", extent=(0, W, H, 0))
        # a margin around the image (box_margin of its longer side), where a drag can end
        m = box_margin * max(W, H)
        ax.set_facecolor(_BOX_MARGIN_COLOR)
        ax.set_xlim(-m, W + m)
        ax.set_ylim((H + m, -m) if y_direction == "down" else (-m, H + m))
        state["home"] = (ax.get_xlim(), ax.get_ylim())  # the whole image: the widest zoom
        ax.set_title(label, fontsize=10)
        _fit_figure_to_image(fig, W + 2 * m, H + 2 * m, figsize)

        selector.clear()
        state["box"] = None
        with warnings.catch_warnings(record=True) as caught:  # eg the image seems altered
            warnings.simplefilter("always")
            offset, source = find_crop_offset(src, crops_subdir)
        offset_info.value = _messages_html(
            [show_offset(src, offset, source)]
            + [(html.escape(str(w.message)), "warning") for w in caught]
        )
        state.update(H=H, W=W, source=src, drawn=False)
        fig.canvas.draw_idle()
        lines = [
            (
                f"{html.escape(label)}: {W} × {H} px. Click-drag to draw a box "
                "(Pan off; zoom with the toolbar's Zoom in / Zoom out).",
                "plain",
            )
        ]
        if too_small:
            names = ", ".join(html.escape(p.name) for p in too_small)
            lines.append((f"Left out, too small for a box of {min_box_px} px: {names}", "warning"))
        status.value = _messages_html(lines)

    def show_offset(src, offset, source):
        """Explain the image's offset, returned as a (text, kind) message line; show the
        offset boxes when it is not known for sure."""
        name = html.escape(src.name)

        def warn(text):
            return text, "warning"

        def note(text):
            return text, "note"

        if source == "original":
            text = note(
                f"{name} is an original image: coordinates are its own pixels (offset 0, 0)."
            )
            editable = False
        elif source == "manifest":
            text = note(
                f"{name} is a crop: its offset {tuple(offset)} (from the crop manifest) is "
                "added, so coordinates are in original-image pixels."
            )
            editable = False
        elif source == "filename":
            text = warn(
                f"{name} is not in a crop manifest. Offset {tuple(offset)} was read from the "
                "file name: check it below and correct it if needed."
            )
            editable = True
        else:
            offset = (0, 0)
            text = warn(
                f"{name} is not in a crop manifest and its offset is unknown. Enter it below "
                "(leave 0, 0 if this is an original image)."
            )
            editable = True
        state["x0"], state["y0"] = int(offset[0]), int(offset[1])
        offset_x.value, offset_y.value = state["x0"], state["y0"]
        offset_boxes.layout.display = None if editable else "none"
        return text

    def on_offset_change(_):
        state["x0"], state["y0"] = offset_x.value, offset_y.value
        if state["drawn"]:
            on_select(None, None)  # show the box in the new coordinates

    def zoom(factor):
        """Zoom around the centre of the view (toolbar Zoom in / Zoom out): ``factor`` < 1 in,
        > 1 out, at most to the whole image with its margin."""
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        (hx0, hx1), (hy0, hy1) = state["home"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half_w = min(abs(x1 - x0) * factor, abs(hx1 - hx0)) / 2
        half_h = min(abs(y1 - y0) * factor, abs(hy1 - hy0)) / 2
        # the centre moved back inside the whole view if zooming out would show beyond it
        cx = min(max(cx, min(hx0, hx1) + half_w), max(hx0, hx1) - half_w)
        cy = min(max(cy, min(hy0, hy1) + half_h), max(hy0, hy1) - half_h)
        ax.set_xlim(cx - half_w, cx + half_w)
        ax.set_ylim(
            (cy + half_h, cy - half_h) if y_direction == "down" else (cy - half_h, cy + half_h)
        )
        fig.canvas.draw_idle()

    # ---------------------------------------------------------------- callbacks
    def on_select(eclick, erelease):
        if eclick is not None:  # a release: the box cut to the image, sides >= min_box_px
            xmin, xmax, ymin, ymax = selector.extents
            prev = state["box"]
            x_lo, x_hi = _fit_box_axis(
                xmin, xmax, None if prev is None else prev[0:2], eclick.xdata, erelease.xdata,
                state["W"], min_box_px,
            )  # fmt: skip
            y_lo, y_hi = _fit_box_axis(
                ymin, ymax, None if prev is None else prev[2:4], eclick.ydata, erelease.ydata,
                state["H"], min_box_px,
            )  # fmt: skip
            state["box"] = (x_lo, x_hi, y_lo, y_hi)
            selector.extents = state["box"]
            fig.canvas.draw_idle()
        bbox = current_bbox()
        state["drawn"] = bbox is not None
        state["warned_unadded"] = False
        if bbox is None:
            say("The box lies outside the image: draw it on the image.", "error")
        else:
            say(f"Current box: {bbox}")

    def on_image_change(change):
        load(change["new"])

    def on_add(_):
        name = name_box.value.strip()
        if not state["drawn"]:
            say("Draw a box first.", "error")
            return
        if not name:
            say("Give the region a name first (it is used in file names).", "error")
            return
        if name in {n for n, _ in regions}:
            say(f"Region '{html.escape(name)}' already exists. Choose another name.", "error")
            return

        bbox = current_bbox()
        regions.append((name, bbox))

        # Keep the added box visible (drawn in the image's own pixel space).
        x0, y0 = state["x0"], state["y0"]
        bx0, by0, bx1, by1 = bbox[0] - x0, bbox[1] - y0, bbox[2] - x0, bbox[3] - y0
        colour = colour_box.value  # each region keeps the colour it was drawn with
        rect = ax.add_patch(
            Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, edgecolor=colour, linewidth=1.5)
        )
        label = ax.text(
            bx0,
            by0,
            name,
            color=colour,
            fontsize=9,
            va="bottom",
            bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"),
        )
        region_artists.append((rect, label))

        selector.clear()
        state["box"] = None
        state["drawn"] = False
        name_box.value = ""
        offset_x.disabled = offset_y.disabled = True  # regions share one image and offset
        if dropdown is not None:
            dropdown.disabled = True  # all regions must share one image
        refresh_region_list()
        fig.canvas.draw_idle()
        say(f"Added '{html.escape(name)}'. Draw the next box, or click Done & close.")

    def on_remove(_):
        if not regions:
            say("No regions to remove.", "error")
            return
        name, _ = regions.pop()
        for artist in region_artists.pop():
            artist.remove()
        if not regions:
            offset_x.disabled = offset_y.disabled = False
            if dropdown is not None:
                dropdown.disabled = False
        refresh_region_list()
        fig.canvas.draw_idle()
        say(f"Removed '{html.escape(name)}'.")

    def save():
        """Store the result; False (with a message) if there is nothing to store yet."""
        if mode == "single":
            if not state["drawn"]:
                return "nothing"  # close without a selection
            result.value = current_bbox()
        else:
            if state["drawn"]:  # a box drawn but not added with "Add region"
                if name_box.value.strip():
                    on_add(None)  # named: add it, as the user evidently meant to
                    if state["drawn"]:  # refused (e.g. a duplicate name): message shown
                        return False
                elif not state["warned_unadded"]:
                    state["warned_unadded"] = True
                    say(
                        "The box drawn last has no name, so it was not added. Name it to "
                        "add it, or click Done & close again to close without it.",
                        "warning",
                    )
                    return False
            if not regions:
                return "nothing"  # close without a selection
            result.value = list(regions)
        result.source = state["source"]
        result.saved = True
        return True

    def on_finish(_):
        saved = save()
        if saved is False:
            return
        if saved == "nothing":
            result.closed_without_selection = True
            what = "no box was drawn" if mode == "single" else "no region was added"
            summary = (
                f"<b>{_message_html('Closed without a selection', 'warning')}</b>: {what}, so "
                "nothing was saved (<code>.saved</code> is False). Run the cell again to "
                "draw."
            )
        else:
            summary = _bbox_saved_summary(result)
        selector.disconnect_events()
        _finish_widget(ui, fig, summary, switch_to_inline)
        result.widget = result._selector = None  # nothing keeps the figure alive

    # ---------------------------------------------------------------- wiring
    selector = RectangleSelector(
        ax,
        on_select,
        useblit=False,
        button=[1],
        minspanx=5,
        minspany=5,
        spancoords="pixels",
        interactive=True,
        props=dict(edgecolor=box_color, facecolor="none", linewidth=1.5),
        handle_props=dict(markeredgecolor=box_color, markerfacecolor="white"),
    )

    def on_box_color(change):
        selector.set_props(edgecolor=change["new"])
        selector.set_handle_props(markeredgecolor=change["new"])
        fig.canvas.draw_idle()

    colour_box.observe(on_box_color, names="value")
    finish_btn.on_click(on_finish)
    offset_x.observe(on_offset_change, names="value")
    offset_y.observe(on_offset_change, names="value")

    rows = []
    if dropdown is not None:
        dropdown.observe(on_image_change, names="value")
        rows.append(dropdown)
    rows += [offset_info, widgets.HBox([offset_boxes, colour_box])]
    if mode == "multiple":
        add_btn.on_click(on_add)
        remove_btn.on_click(on_remove)
        rows.append(widgets.HBox([name_box, add_btn, remove_btn, finish_btn]))
        rows += [status, region_list]
    else:
        rows += [finish_btn, status]
    # Off-screen (e.g. in tests) the canvas is not a widget: a placeholder takes its place.
    rows.append(fig.canvas if isinstance(fig.canvas, widgets.DOMWidget) else widgets.Output())

    ui = widgets.VBox(rows)
    load(0)
    result.widget = ui
    result._selector = selector  # for tests
    result._zoom = zoom
    display(ui)
    return result


# ----------------------------------------------------------------------
# Channels of a multi-channel image (choose_channels)
# ----------------------------------------------------------------------


# Colours offered per channel (any matplotlib colour works in make_composite_image).
CHANNEL_COLOR_OPTIONS = ["blue", "green", "red", "magenta", "cyan", "yellow", "orange", "white"]


class ChannelChoice:
    """Result of :func:`choose_channels`: the channels, colours and limits chosen.

    ``settings`` holds them as keyword arguments of :func:`make_composite_image`, to make
    the same composite again: ``sst.make_composite_image(img, **choice.settings)``.
    ``path`` is the saved composite (None if it was not saved).
    """

    def __init__(self):
        self.channels = None
        self.names = None
        self.colors = None
        self.limits = None
        self.channel_axis = None
        self.path = None
        self.saved = False
        self.closed_without_saving = False
        self.widget = None

    @property
    def settings(self) -> dict:
        if not self.saved:
            reason = (
                "the widget was closed without saving"
                if self.closed_without_saving
                else "finish the widget with 'Done & close'"
            )
            raise RuntimeError(f"Nothing chosen: {reason}.")
        settings = {"channels": self.channels, "colors": self.colors, "limits": self.limits}
        if self.channel_axis is not None:
            settings["channel_axis"] = self.channel_axis
        return settings

    def code(self, img_name: str = "img") -> str:
        """The make_composite_image call that makes the same composite (as text)."""
        args = ", ".join(f"{k}={v!r}" for k, v in self.settings.items())
        if self.path is not None:
            args += f", output_name={self.path.name!r}"
        return f"sst.make_composite_image({img_name}, {args})"

    def __repr__(self):
        if self.closed_without_saving:
            return "ChannelChoice(closed without saving)"
        if not self.saved:
            return "ChannelChoice(not chosen yet)"
        return (
            f"ChannelChoice(channels={self.channels} {self.names}, colors={self.colors}, "
            f"limits={self.limits}, path={self.path})"
        )


def choose_channels(
    img,
    *,
    channels=None,
    colors=None,
    percentiles=None,
    channel_axis: int | None = None,
    channel_names=None,
    output_name: PathLike | None = None,
    crops_subdir: PathLike = CROPS_SUBDIR,
    max_display_px: int = 1500,
    figsize=(8, 8),
    switch_to_inline: bool = True,
    y_direction: str = "down",
):
    """Choose channels, colours and contrast of a multi-channel image, with a live preview.

    The interactive version of :func:`make_composite_image`: one row per channel (on/off,
    colour, intensity limits) and the composite as it will look. The limits are set with a
    range slider spanning the full depth of the data type (eg 0-65535 for 16-bit images, so a
    limit can go past the image's own values, eg to keep its brightest parts from
    saturating) or typed in the two boxes beside it (low, high: exact values, eg for a dim
    channel too narrow to drag on the slider); slider and boxes follow each other. "Done &
    close" keeps the choice (and, if a file name is given, saves the full-resolution
    composite), closes the widget and frees its memory.

    Parameters
    ----------
    img, channel_axis, channel_names, percentiles, crops_subdir
        As in :func:`make_composite_image`; the limits start at the default limits (the
        clip rule: the channel's own range without at most 100 stray pixels at each end; or
        the `percentiles` given). The composite is saved in `crops_subdir` (default
        ``"processed microscopy images"``) with a record in its source's crop manifest.
    channels
        Channels switched on at the start (numbers or names). None: all channels if there
        are at most 7, else the first three.
    colors
        Starting colours of the channels in `channels`. None: ``COMPOSITE_COLORS`` by
        channel number (one channel alone: grey).
    output_name
        File name (.tif) filled in as "Save as"; it can be changed in the widget. Empty or
        None: the composite is not saved, only the choice is kept.
    max_display_px
        Longest side of the preview (every n-th pixel is shown); the saved composite has
        full resolution.
    figsize
        Largest figure size in inches; the figure takes the image's shape.
    switch_to_inline
        After "Done & close" or "Close without saving", switch plots back to inline mode
        (unless other interactive figures are open). Default True.
    y_direction
        ``"down"`` (default): y grows downwards, as in ImageJ and image viewers (the image
        looks as in the file). ``"up"``: y grows upwards (the preview upside down). The
        saved composite is not affected.

    "Close without saving" closes the widget and frees its memory, keeping nothing
    (``.closed_without_saving`` is then True).

    Returns
    -------
    ChannelChoice
        Filled when the widget is closed: ``.channels``, ``.colors``, ``.limits``,
        ``.path``; ``.settings`` (keyword arguments for :func:`make_composite_image`);
        ``.code()`` (the equivalent call, also shown when the widget closes).
    """
    return _channel_widget(
        img,
        channels=channels,
        colors=colors,
        percentiles=percentiles,
        channel_axis=channel_axis,
        channel_names=channel_names,
        output_name=output_name,
        crops_subdir=crops_subdir,
        max_display_px=max_display_px,
        figsize=figsize,
        switch_to_inline=switch_to_inline,
        y_direction=y_direction,
        require_backend="choose_channels",
    )


def _link_range(slider, low_box, high_box):
    """Keep a range slider and its two number boxes (low, high) in step: moving the slider
    updates the boxes; typing in a box moves the slider (a low above the high, or the other
    way round, pushes the other limit along, keeping them one step apart)."""
    busy = {"on": False}

    def from_slider(_):
        if busy["on"]:
            return
        busy["on"] = True
        low_box.value, high_box.value = slider.value
        busy["on"] = False

    def from_boxes(change):
        if busy["on"]:
            return
        low, high = low_box.value, high_box.value
        if low >= high:  # keep them apart, moving the one not just typed
            gap = slider.step or 1
            if change["owner"] is low_box:
                high = min(low + gap, slider.max)
                low = high - gap
            else:
                low = max(high - gap, slider.min)
                high = low + gap
        busy["on"] = True
        low_box.value, high_box.value = low, high
        slider.value = (low, high)
        busy["on"] = False

    slider.observe(from_slider, names="value")
    low_box.observe(from_boxes, names="value")
    high_box.observe(from_boxes, names="value")


def _channel_widget(
    img,
    *,
    channels=None,
    colors=None,
    percentiles=None,
    channel_axis=None,
    channel_names=None,
    output_name=None,
    crops_subdir=CROPS_SUBDIR,
    max_display_px=1500,
    figsize=(8, 8),
    switch_to_inline=True,
    y_direction="down",
    require_backend=None,
):
    """Build and show the channel widget (also usable off-screen, e.g. in tests);
    ``require_backend`` as in :func:`_bbox_widget`."""
    _check_y_direction(y_direction)
    # Read what the widget shows (a thumbnail per channel, and samples for the sliders),
    # then close the file again; saving reads it anew at full resolution.
    with _channel_image(img, channel_axis, channel_names) as image:
        n = image.n_channels
        step = max(1, math.ceil(max(image.height, image.width) / max_display_px))
        every = slice(None, None, step)
        thumbs = [image.plane(c, every, every) for c in range(n)]
        samples = [image.sample(c) for c in range(n)]
    if channels is None:
        on = list(range(n)) if n <= len(COMPOSITE_COLORS) else [0, 1, 2][:n]
    else:
        on = [
            image.index(c) for c in ([channels] if isinstance(channels, (int, str)) else channels)
        ]
    start_colors = [COMPOSITE_COLORS[c % len(COMPOSITE_COLORS)] for c in range(n)]
    if n == 1:
        start_colors = ["white"]
    if colors is not None:
        colors = [colors] if isinstance(colors, str) else list(colors)
        if len(colors) != len(on):
            raise ValueError(f"{len(colors)} colours for {len(on)} channels.")
        for c, colour in zip(on, colors, strict=True):
            start_colors[c] = colour

    integer = np.issubdtype(image.dtype, np.integer)
    result = ChannelChoice()
    result.channel_axis = channel_axis

    # ---------------------------------------------------------------- figure
    if require_backend:
        _require_widget_backend(require_backend)
    with plt.ioff():  # embed the canvas ourselves
        fig, ax = plt.subplots(figsize=figsize)
    if hasattr(fig.canvas, "header_visible"):
        fig.canvas.header_visible = False
    _fit_figure_to_image(fig, image.width, image.height, figsize)
    shown = ax.imshow(
        np.zeros((*thumbs[0].shape, 3), np.uint8),
        extent=[0, image.width, image.height, 0],
        interpolation="nearest",
    )
    _orient_y(ax, y_direction)
    name = image.source.name if image.source is not None else "image"
    ax.set_title(f"{name} ({image.width} x {image.height} px, {n} channels)", fontsize=9)

    # ---------------------------------------------------------------- widgets
    rows = []
    for c in range(n):
        sample = samples[c]
        lo, hi = _clip_limits(sample, percentiles)  # the rule, or the percentiles given
        # The slider spans the full depth of the data type (eg 0-65535 for 16-bit), so a limit
        # can go past the image's own values; the knobs start at the default limits. Floats
        # have no fixed depth: from 0 (or the minimum, if below) to the maximum.
        if integer:
            info = np.iinfo(image.dtype)
            range_lo, range_hi = int(info.min), int(info.max)
            lo, hi = int(lo), max(int(np.ceil(hi)), int(lo) + 1)
            slider = widgets.IntRangeSlider(
                value=(lo, min(hi, range_hi)), min=range_lo, max=range_hi, step=1,
                readout=False,
            )  # fmt: skip
            low_box = widgets.BoundedIntText(value=lo, min=range_lo, max=range_hi)
            high_box = widgets.BoundedIntText(value=min(hi, range_hi), min=range_lo, max=range_hi)
        else:
            range_lo, range_hi = min(0.0, float(sample.min())), float(sample.max())
            if range_hi <= range_lo:
                range_hi = range_lo + 1
            if hi <= lo:
                hi = lo + (range_hi - range_lo) / 100
            slider = widgets.FloatRangeSlider(
                value=(lo, hi), min=range_lo, max=range_hi, step=(range_hi - range_lo) / 1000,
                readout=False,
            )  # fmt: skip
            low_box = widgets.BoundedFloatText(value=lo, min=range_lo, max=range_hi)
            high_box = widgets.BoundedFloatText(value=hi, min=range_lo, max=range_hi)
        slider.description = "limits:"
        slider.continuous_update = False
        slider.layout = widgets.Layout(width="33%")
        for box, tip in ((low_box, "low limit (black)"), (high_box, "high limit (full colour)")):
            box.layout = widgets.Layout(width="11%")
            box.tooltip = f"{image.names[c]}: {tip}; type an exact value"
        _link_range(slider, low_box, high_box)
        colour = start_colors[c]
        options = CHANNEL_COLOR_OPTIONS + ([colour] if colour not in CHANNEL_COLOR_OPTIONS else [])
        rows.append(
            {
                "on": widgets.Checkbox(
                    value=c in on, description=image.names[c], indent=False,
                    layout=widgets.Layout(width="22%"),
                ),
                "color": widgets.Dropdown(
                    options=options, value=colour, layout=widgets.Layout(width="15%")
                ),
                "limits": slider,
                "low": low_box,
                "high": high_box,
            }
        )  # fmt: skip
    del samples  # the sliders have their ranges
    save_as = widgets.Text(
        value="" if output_name is None else str(output_name),
        placeholder="eg composite.tif (empty: not saved, the choice is kept)",
        description="Save as:",
        layout=widgets.Layout(width="70%"),
    )
    finish_btn = widgets.Button(
        description="Done & close",
        button_style="success",
        icon="check",
        tooltip="Keep the choice (and save the full-resolution composite if a file name is "
        "given), then close the widget",
    )
    close_btn = widgets.Button(
        description="Close without saving",
        icon="times",
        layout=widgets.Layout(width="180px"),
        tooltip="Close the widget without keeping a choice or saving; frees its memory",
    )
    status = widgets.HTML()

    def say(msg, kind="plain"):
        """A message in the status line (HTML), coloured by kind (_messages_html)."""
        status.value = _messages_html([(msg, kind)])

    def on_close(_):
        result.closed_without_saving = True
        _finish_widget(ui, fig, "<b>Channel selection closed without saving.</b>", switch_to_inline)
        result.widget = None

    def chosen():
        picked = [c for c in range(n) if rows[c]["on"].value]
        return (
            picked,
            [rows[c]["color"].value for c in picked],
            [tuple(_format_limit(v) for v in rows[c]["limits"].value) for c in picked],
        )

    def redraw(_=None):
        picked, cols, lims = chosen()
        if picked:
            rgbs = [_composite_rgb(col) for col in cols]
            shown.set_data(_composite_block([thumbs[c] for c in picked], rgbs, lims))
            say(f"{len(picked)} of {n} channels on. Preview: every {step}. pixel.")
        else:
            shown.set_data(np.zeros((*thumbs[0].shape, 3), np.uint8))
            say("No channel on: tick at least one.", "error")
        fig.canvas.draw_idle()

    def on_finish(_):
        picked, cols, lims = chosen()
        if not picked:
            say("No channel on: tick at least one.", "error")
            return
        result.channels, result.colors, result.limits = picked, cols, lims
        result.names = [image.names[c] for c in picked]
        result.saved = True
        name_given = save_as.value.strip()
        if name_given:
            say("Saving the full-resolution composite ...")
            try:
                result.path = make_composite_image(
                    img, channel_names=channel_names, output_name=name_given,
                    crops_subdir=crops_subdir, **result.settings,
                )  # fmt: skip
            except Exception as err:  # eg a wrong file suffix: say so, keep the widget open
                result.saved = False
                say(html.escape(str(err)), "error")
                return
        _finish_widget(ui, fig, _channel_summary(result), switch_to_inline)
        result.widget = None

    for row in rows:
        for key in ("on", "color", "limits"):  # the boxes act through the slider
            row[key].observe(redraw, names="value")
    finish_btn.on_click(on_finish)
    close_btn.on_click(on_close)

    channel_rows = [
        widgets.HBox([r["on"], r["color"], r["limits"], r["low"], r["high"]]) for r in rows
    ]
    canvas = fig.canvas if isinstance(fig.canvas, widgets.DOMWidget) else widgets.Output()
    ui = widgets.VBox(
        [*channel_rows, widgets.HBox([save_as, finish_btn, close_btn]), status, canvas]
    )
    redraw()
    result.widget = ui
    result._controls = {
        "rows": rows, "save_as": save_as, "finish": finish_btn, "close": close_btn, "image": shown,
    }  # fmt: skip
    display(ui)
    return result


def _channel_summary(result):
    """HTML shown in place of the channel widget when it closes."""
    rows = "".join(
        f"<tr><td>{c}</td><td>{html.escape(nm)}</td><td>{html.escape(str(col))}</td>"
        f"<td><code>{lim}</code></td></tr>"
        for c, nm, col, lim in zip(
            result.channels, result.names, result.colors, result.limits, strict=True
        )
    )
    saved = f"saved: {html.escape(str(result.path))}" if result.path is not None else "not saved"
    return (
        f"<b>&#10003; Channels chosen</b> &nbsp;|&nbsp; composite {saved}"
        "<table style='margin-top:4px'><tr><th align='left'>channel</th>"
        "<th align='left'>name</th><th align='left'>colour</th><th align='left'>limits</th>"
        f"</tr>{rows}</table>"
        f"The same composite without the widget:<br><code>{html.escape(result.code())}</code>"
    )


# ----------------------------------------------------------------------
# Polygon editor (edit_polygons)
# ----------------------------------------------------------------------


# Screen distance (pixels) within which a click hits a vertex or an edge.
PICK_TOLERANCE_PX = 8

# Around the view, this much more (fraction of the view's width/height, on each side) is
# loaded: background image and editable polygons. Panning or zooming out within it needs no
# reloading; beyond it, "Edit current view" loads the area shown.
_CONTEXT_FRACTION = 1.0

# Outside the loaded area, polygons are drawn as thin outlines that cannot be selected
# ("context"), within the screen plus this much (fraction of the screen's width/height) on
# each side, so panning shows them without delay. They are updated when the view leaves
# that area. At most CONTEXT_MAX_POLYGONS are drawn: beyond that, only those on screen, and
# none if even the screen holds more. The same applies to the dashed reference outlines.
_CONTEXT_EXCESS = 1.0
# Automatic loading (auto_load): reload when the screen comes closer than this fraction of
# its size to the edge of the loaded area (on a side where the image goes on) ...
_AUTO_LOAD_EDGE = 0.5
# ... or when the loaded background is this much coarser than a reload would give (after
# zooming in).
_AUTO_LOAD_COARSER = 1.5
CONTEXT_MAX_POLYGONS = 2000
# Smallest distance (image px) a hole keeps from its polygon's outline and from the other
# holes while vertices are dragged: holes never touch the outline, also after the export to
# ImageJ rounds the coordinates to whole pixels.
HOLE_GAP_PX = 2.0

# Steps kept for "Undo".
MAX_UNDO = 100

# Minimum time between redraws while dragging (seconds).
_DRAG_REDRAW_INTERVAL = 0.03

# Space around the plot, in inches: tick labels (left, bottom), half of the last x label
# (right); above it, the title: _TITLE_LINE_HEIGHT per line plus _TITLE_PAD.
_MARGINS = {"left": 0.72, "right": 0.25, "bottom": 0.45}
_TITLE_FONTSIZE = 9
_TITLE_LINE_HEIGHT = _TITLE_FONTSIZE * 1.25 / 72
_TITLE_PAD = 0.15
_TITLE_WRAP = 80  # characters per title line

# Overlaps smaller than this (px²) are not shown or counted (rounding noise).
_MIN_OVERLAP_AREA = 1e-6

# Colours of the polygons under review. Red marks overlaps and yellow the selected
# polygon, so neither is used here. Other polygons are drawn as grey outlines.
FOCUS_COLORS = ["#1f77b4", "#2ca02c", "#9467bd", "#17becf", "#8c564b", "#e377c2"]
OTHER_COLOR = "#bdbdbd"
MOVE, ADD, DELETE, DRAW = "Move vertex", "Add vertex", "Delete vertex", "Draw new polygon"
MODES = [MOVE, ADD, DELETE, DRAW]
# With a points layer (eg nuclei for voronoi_cells), one more mode: add, move, delete points.
POINTS = "Points"
POINT_COLOR = "deepskyblue"
_NO_POINTS_LAYER = (
    "No points layer: open the editor with points=... (eg points=[] to start with none) to "
    "edit points and get Voronoi cells."
)
# Polygon fill (polygon_fill_alpha > 0): soft colours, neighbours always different, so that
# borders stay visible and spaces between polygons (gaps) show the bare image. No pinks or
# purples: a gap on H&E (pink, purple) must not look like a filled polygon.
POLYGON_FILL_COLORS = [
    "#8dd3c7", "#ffffb3", "#80b1d3", "#fdb462", "#b3de69", "#ccebc5", "#a6cee3", "#ffed6f",
]  # fmt: skip
# The active polygon and the polygons under review are filled this much more than the others
# (at least highlight_fill_alpha), so they stay distinguishable with a fill on.
_HIGHLIGHT_ALPHA_STEP = 0.25
_POINT_OUTSIDE_COLOR = "red"  # points outside every bounding area (no Voronoi cell)
# Keyboard shortcuts of the modes, shown in the button labels; Space held: Pan.
MODE_KEYS = {MOVE: "m", ADD: "a", DELETE: "d", DRAW: "n", POINTS: "p"}
_SPACE_KEYS = (" ", "space")
# Snapping to other polygons: argument value -> button label.
SNAP = {"off": "Off", "vertices": "Vertices", "edges": "Vertices and edges"}
# Vertices of different polygons closer than this (image pixels) count as one shared vertex.
_SHARED_VERTEX_TOL = 1e-6
_SNAP_HELP = {
    "off": "Vertices move freely (no snapping to other polygons).",
    "vertices": "A moved (or new) vertex snaps to the nearest vertex of another polygon within "
    "{px:g} screen pixels; the polygon's own vertices are never snap targets.",
    "edges": "A moved (or new) vertex snaps to the nearest vertex of another polygon within "
    "{px:g} screen pixels, else onto the nearest edge of another polygon (a "
    "vertex nearby wins). With 'Add the vertex to the other polygon' ticked, the other polygon "
    "gets a vertex there too, so the border is shared.",
}
_MOVE_SHARED_HELP = (
    "Moving a vertex also moves the vertices of other polygons at exactly the same place, so "
    "shared borders stay shared (a perfect tiling stays one)."
)
# Snapping (and moving shared vertices) is switched off where the polygons in the loaded area
# have more vertices than this on average: on dense tracings (eg cells traced from a pixel
# mask) vertices are not moved one by one; simplify first.
SNAP_MAX_VERTICES = 60
_SNAP_INSERT_HELP = (
    "A vertex snapped onto an edge of another polygon is added to that edge too (the border "
    "becomes shared; the other polygon counts as edited). Unticked: the vertex only lies on "
    "the edge."
)
_ACTIVATE_HELP = (
    "Click inside another polygon to make it the active one (highlighted); clicking again where "
    "polygons lie on top of each other cycles through them."
)
_MODE_HELP = {
    MOVE: "Drag a vertex of the active polygon to move it (also a vertex of a hole; a hole "
    "keeps clear of the outline). " + _ACTIVATE_HELP,
    ADD: "Click on an edge of the active polygon to add a vertex there (keep the button "
    "pressed to drag it). " + _ACTIVATE_HELP,
    DELETE: "Click a vertex of the active polygon to delete it (a hole left with fewer than 3 "
    "vertices is removed). " + _ACTIVATE_HELP,
    DRAW: "Click to place vertices; close the polygon with a right click, a click on the first "
    "vertex or 'Finish polygon'. Ctrl+Z (click the image first) undoes the last vertex.",
    POINTS: "Click to add a point (eg a nucleus); drag a point to move it; right click on a point "
    "deletes it. Points outside every bounding area (red) would get no Voronoi cell.",
}


def edit_polygons(
    *,
    polygons,
    img=None,
    reference=None,
    focus=None,
    bbox=None,
    margin=30,
    figsize=(9, 8),
    max_display_px=2000,
    switch_to_inline=True,
    y_direction="down",
    snap="off",
    snap_add_vertex=True,
    move_shared=False,
    snap_max_vertices=SNAP_MAX_VERTICES,
    pick_tolerance_px=PICK_TOLERANCE_PX,
    zoom_step=ZOOM_STEP,
    max_undo=MAX_UNDO,
    context_max_polygons=CONTEXT_MAX_POLYGONS,
    hole_gap_px=HOLE_GAP_PX,
    auto_names=True,
    name_prefix="polygon_",
    export_name="edited_polygons",
    polygons_subdir=POLYGONS_SUBDIR,
    rois_subdir=ROIS_SUBDIR,
    field_names=None,
    offset_rois_to_crop=None,
    crops_subdir=CROPS_SUBDIR,
    start_scale=3.0,
    auto_load=True,
    polygon_color=OTHER_COLOR,
    active_color="yellow",
    line_scale=1.0,
    points=None,
    point_prefix="point_",
    point_color=POINT_COLOR,
    show_cells=True,
    point_marker_size=4.9,
    voronoi_cell_color=None,
    voronoi_cell_line_width=0.8,
    vertex_marker_size=3,
    label_font_size=8,
    highlight_fill_alpha=0.25,
    reference_outline_color="black",
    polygon_fill_alpha=0.0,
    polygon_fill_colors=None,
):
    """Open an interactive editor to inspect and fix polygons on the tissue image.

    The polygons in ``polygons`` are drawn filled and can be edited: one polygon at a time
    is active (yellow); its vertices can be moved, added or deleted, and it can be deleted.
    New polygons can be drawn. Overlaps between the shown polygons are shaded red and the
    active polygon's validity and overlaps are reported live, so you can see when a problem
    is fixed. Every change can be undone. The list passed in is not changed: get the edited
    polygons with ``.polygons()``.

    All arguments are given by name, e.g.
    ``edit_polygons(polygons=rois_cut, img=image_path, reference=rois_before)``.

    Parameters
    ----------
    polygons
        The polygons to edit: list of ``(name, Polygon)`` tuples (more fields after the
        polygon are kept as they are), in the same coordinates as ``img``. Polygons with
        holes are shown with their holes open, and the vertices of a hole are edited like
        those of the outline (move, add on a hole's edge, delete). A hole always stays inside
        its polygon, at least 2 px from the outline and from other holes (a dragged vertex,
        of the hole or of the outline, is held back there); deleting a vertex of a hole with
        3 vertices removes the hole, and a polygon without holes left is exported as a
        simple polygon. New holes cannot be drawn.
    img
        Tissue image: path to the TIFF file, or an array (numpy or from
        :func:`open_image`). Only the shown region is read. None: no background.
    focus
        What to look at. One of:

        * None: everything (or ``bbox``);
        * a list of polygon names: one view fitted around these polygons;
        * a list of lists of names: a review queue, one view per group, with Prev/Next;
        * an issues table from :func:`resolve_overlaps` (``return_issues=True``),
          :func:`correct_polygons`, :func:`subdivide_overlaps` or :func:`check_polygons`: a
          review queue, one view per pair, with the
          description of the problem.
    bbox
        (xmin, ymin, xmax, ymax) region to show. Without ``focus``: the region to edit.
        With ``focus``: used for every view instead of fitting around the polygons.
    reference
        Optional second polygon list, drawn as dashed outlines for comparison only (not
        editable), e.g. the polygons before :func:`resolve_overlaps` when editing its
        result. A checkbox hides or shows them. Polygons missing from ``polygons`` (e.g.
        removed as "contained") are found here to fit the view.
    margin
        Space (px) around the focus polygons when fitting the view.
    figsize
        Figure size in inches. The figure keeps this size; each view is enlarged to the
        shape of the plot area (showing more of the surroundings), so the image fills it.
    max_display_px
        Longest side of the displayed background. Affects display speed only.
    switch_to_inline
        "Done" closes the editor and frees its memory (the edited polygons stay available
        through ``.polygons()``); then plots switch back to inline mode, unless other
        interactive figures are open. Default True.
    y_direction
        ``"down"`` (default): y grows downwards, as in ImageJ and image viewers (the image
        looks as in the file). ``"up"``: y grows upwards (the image upside down). Only the
        display changes: the polygons keep their coordinates.
    snap, snap_add_vertex, move_shared
        Snapping, at the start; all three can be changed in the editor ("Snapping") and
        combined. ``snap``: ``"off"`` (default): vertices move freely; ``"vertices"``: a
        dragged vertex (and a vertex of a new polygon) snaps to the nearest vertex of another
        polygon within 8 screen pixels, never to one of its own polygon; ``"edges"``: also
        onto the nearest edge of another polygon, where no vertex is that near (vertices
        win). ``snap_add_vertex`` (default True; a tick box shown with "Vertices and edges"):
        a vertex snapped onto an edge is added to that edge of the other polygon too, so the
        border is shared (the other polygon counts as edited); False: the vertex only lies on
        the edge. ``move_shared`` (default False; a tick box): dragging a vertex also moves
        the vertices of other polygons at exactly the same place (shared borders, eg of a
        tiling from :func:`resolve_overlaps`, :func:`voronoi_cells` or CosMx cells, stay
        shared); with snapping on as well, the vertices moving together never snap to each
        other. Undo restores every polygon changed.
    snap_max_vertices
        Snapping and moving shared vertices are switched off (their controls greyed out, with
        a note) wherever the polygons in the loaded area have more vertices than this on
        average (default 60): on dense tracings (eg cells traced from a pixel mask)
        vertices are not refined one by one; simplify first, eg
        ``simplify_polygons(polygons, tolerance_px=2)``.
        They come back, as chosen, in an area below the limit. None: never switched off.
    pick_tolerance_px
        How close (screen pixels) a click must be to a vertex or an edge to take it, and the
        snapping distance; also how close to the first vertex a click closes a polygon being
        drawn (default 8).
    zoom_step
        Factor of the toolbar's Zoom in / Zoom out buttons (default 2).
    max_undo
        Number of steps Undo can go back (default 100).
    context_max_polygons
        At most this many polygons outside the loaded area are drawn as grey outlines (and
        reference outlines); with more, only those on screen, none if even the screen holds
        more (default 2000).
    hole_gap_px
        Smallest distance (image pixels) a hole keeps from the outline and from the other
        holes while vertices are dragged (default 2; holes never touch the outline, also
        after the ImageJ export rounds to whole pixels).
    auto_names
        Name new polygons automatically (a checkbox in the editor; default True): the name
        field shows the next name, a prefix and a zero-padded number (``polygon_001``,
        ``polygon_002``, ...), counted up after each polygon drawn and skipping names in
        use. Typing in the field changes it: a name ending in a number (``region_010``)
        continues from there (``region_011`` next), a name without one is the prefix
        (``region`` -> ``region_001``). Off: the name typed is used as it is (empty:
        ``new_1``, ...). A name already in use gets a suffix ``_2``, ``_3``, ...
    name_prefix
        Prefix of the automatic names. Default ``"polygon_"``.
    export_name, polygons_subdir, rois_subdir
        "Export GeoJSON" and "Export ImageJ ROIs" save the current polygons (without
        closing the editor) as ``<export_name>.geojson`` in `polygons_subdir` (default
        ``"Polygon files"``, with :func:`save_polys_to_geojson`) and ``<export_name>.zip``
        in `rois_subdir` (default ``"ROIs"``, with :func:`polygons_to_imagej_rois`). The
        name can be changed in the editor. Default ``"edited_polygons"``.
    field_names
        Names of the extra tuple fields after the polygon, for the GeoJSON export (as in
        :func:`save_polys_to_geojson`; default ``field_1``, ...).
    offset_rois_to_crop
        For the ImageJ export: the crop the ROIs should line up with (its offset is
        subtracted, as in :func:`polygons_to_imagej_rois`). None (default): the
        coordinates of ``img``.
    crops_subdir
        Folder of the crops and their manifest, where the offset of ``offset_rois_to_crop`` is
        looked up (as in :func:`polygons_to_imagej_rois`). Default ``"processed microscopy
        images"``. Messages of the exports (eg an offset taken from the crop's file name, or
        a crop that seems altered) are shown in the editor's status line.
    start_scale
        With an empty ``polygons`` list (to draw polygons from scratch) and no ``bbox``:
        the view opens at the centre of the image, showing this many image pixels per
        screen pixel. Default 3.
    auto_load
        Load the surroundings automatically (a checkbox in the editor; default True). The
        background and the editable polygons are loaded for the view plus its size again on
        every side; after a pan (when the mouse is released), a click on the zoom buttons or
        on the toolbar's Home, Back or Forward, the area around the new view is loaded if the
        view came within half its size of the edge of the loaded area, or if the loaded
        background is much coarser than the screen (after zooming in). The active polygon, a
        polygon being drawn and Undo are kept. "Edit current view" (loading by hand) is
        active only while it is off.
    polygon_color, active_color, line_scale
        How the polygons are drawn (not in the editor's controls, to keep them few):
        ``polygon_color`` for the polygons not under review (default light grey,
        ``"#bdbdbd"``), ``active_color`` for the active polygon (default ``"yellow"``), and
        ``line_scale`` multiplies every outline width (default 1; eg 2 for thicker lines on a
        large screen). Any matplotlib colour. The polygons under review keep their own
        colours.
    points
        Optional points to edit with the polygons (Voronoi work), eg nuclei for
        :func:`voronoi_cells`; the polygons are then the bounding areas the points fill, and
        the messages call them "polygons (bounding areas)". ``(name, Point)`` tuples (more
        fields after the point are kept), eg from :func:`load_points_from_roi`. ``[]`` starts
        with none (with ``polygons=[]`` too: Voronoi work from scratch, drawing the bounding
        areas first). They are drawn as dots (``point_color``, default ``"deepskyblue"``), and
        a mode "Points (p)" adds them (a click), moves them (drag) and deletes them (right
        click); new points are named ``point_prefix`` and a number (``point_001``, ...). The
        status line reports what :func:`check_points` would: points outside every bounding
        area (drawn red: no Voronoi cell), points at the same place, bounding areas without
        points or with one. Get the edited points with ``.points()``, the Voronoi cells with
        ``.cells()`` (:func:`voronoi_cells`). None (default): no points layer, no Points mode.
    show_cells
        With points: draw the Voronoi cells :func:`voronoi_cells` would make of them, as
        dashed outlines (a tick box "Show Voronoi cells"; default True). They are recomputed
        when a point or a bounding area changes (on release), only for the areas changed.
    point_marker_size, voronoi_cell_color, voronoi_cell_line_width
        How points and the Voronoi cells preview are drawn: point diameter in points (default
        4.9; points under review 1.7 times larger), colour of the cell outlines (default None:
        ``point_color``) and their width (default 0.8, times ``line_scale``).
    vertex_marker_size, label_font_size, highlight_fill_alpha, reference_outline_color
        Vertex markers (diameter in points, default 3; the active polygon's 2 larger), the
        font size of the names shown (active polygon, polygons and points under review;
        default 8), the fill opacity of the active polygon and of the polygons under review
        (0-1, default 0.25; eg stronger on a dark fluorescence image) and the colour of the
        dashed reference outlines (default ``"black"``; eg ``"white"`` on a dark image). Like
        the colours above: arguments only, not controls.
    polygon_fill_alpha, polygon_fill_colors
        Fill the polygons (in the loaded area) with soft colours, so that spaces between them
        (gaps) show the bare image: ``polygon_fill_alpha`` the opacity (0-1; default 0: no
        fill, outlines only), ``polygon_fill_colors`` the palette: a list of colours or a
        matplotlib colormap name (eg ``"Pastel1"``, ``"tab20"``); None: eight soft colours
        without pinks or purples (teal, yellow, blue, orange, green, ...), so that a gap on an
        H&E image (pink, purple) does not look like a filled polygon.
        Polygons that touch get different colours (as long as the palette has enough: 6 or
        more always suffice for polygons that tile a plane); a polygon keeps its colour
        while its neighbours allow it. The active polygon and the polygons under review keep
        their colours and outlines and are filled more: ``polygon_fill_alpha`` + 0.25, at
        least ``highlight_fill_alpha``, at most 1. With 0 nothing of this runs (no palette,
        no colouring). On H&E, 0.5-0.6 shows gaps more clearly than lower values. Holes stay
        open; the outlines beyond the loaded area, the reference and the Voronoi cells
        preview are not filled.

    Keyboard and mouse shortcuts (click on the image first, so that it receives the keys):
    Ctrl+Z undoes (while drawing a new polygon: its last vertex); m, a, d and n choose the
    modes (Move vertex, Add vertex, Delete vertex, Draw new polygon; shown in the buttons),
    as a click on the button does; Space held down pans (the toolbar's Pan), and releasing it
    returns to the mode before. While Pan or Zoom box (toolbar) is on, no mode is shown
    selected; choosing a mode switches them off; when they are switched off, the last mode
    comes back. Undo (button or Ctrl+Z) undoes nothing when the change to undo is outside
    the view: a message names the polygon, to go there first. A right click closes the
    polygon being drawn (at least three vertices; the right click adds none). New polygons
    are oriented counterclockwise (shapely's ``is_ccw``, as :func:`correct_polygons` does).

    Returns
    -------
    PolygonEditor
        Read the edited polygons in a later cell with ``.polygons()``.
    """
    with plt.ioff():  # the canvas is embedded in the widget below
        editor = PolygonEditor(
            polygons=polygons,
            img=img,
            focus=focus,
            bbox=bbox,
            reference=reference,
            margin=margin,
            figsize=figsize,
            max_display_px=max_display_px,
            switch_to_inline=switch_to_inline,
            y_direction=y_direction,
            snap=snap,
            snap_add_vertex=snap_add_vertex,
            move_shared=move_shared,
            snap_max_vertices=snap_max_vertices,
            pick_tolerance_px=pick_tolerance_px,
            zoom_step=zoom_step,
            max_undo=max_undo,
            context_max_polygons=context_max_polygons,
            hole_gap_px=hole_gap_px,
            auto_names=auto_names,
            name_prefix=name_prefix,
            export_name=export_name,
            polygons_subdir=polygons_subdir,
            rois_subdir=rois_subdir,
            field_names=field_names,
            offset_rois_to_crop=offset_rois_to_crop,
            crops_subdir=crops_subdir,
            start_scale=start_scale,
            auto_load=auto_load,
            polygon_color=polygon_color,
            active_color=active_color,
            line_scale=line_scale,
            points=points,
            point_prefix=point_prefix,
            point_color=point_color,
            show_cells=show_cells,
            point_marker_size=point_marker_size,
            voronoi_cell_color=voronoi_cell_color,
            voronoi_cell_line_width=voronoi_cell_line_width,
            vertex_marker_size=vertex_marker_size,
            label_font_size=label_font_size,
            highlight_fill_alpha=highlight_fill_alpha,
            reference_outline_color=reference_outline_color,
            polygon_fill_alpha=polygon_fill_alpha,
            polygon_fill_colors=polygon_fill_colors,
            require_backend="edit_polygons",
        )
    display(editor.widget)
    return editor


class PolygonEditor:
    """The editor behind :func:`edit_polygons`. Get the edited polygons with :meth:`polygons`
    (and, with points, :meth:`points` and :meth:`cells`)."""

    def __init__(
        self,
        *,
        polygons,
        img=None,
        focus=None,
        bbox=None,
        reference=None,
        margin=30,
        figsize=(9, 8),
        max_display_px=2000,
        switch_to_inline=True,
        y_direction="down",
        snap="off",
        snap_add_vertex=True,
        move_shared=False,
        snap_max_vertices=SNAP_MAX_VERTICES,
        pick_tolerance_px=PICK_TOLERANCE_PX,
        zoom_step=ZOOM_STEP,
        max_undo=MAX_UNDO,
        context_max_polygons=CONTEXT_MAX_POLYGONS,
        hole_gap_px=HOLE_GAP_PX,
        auto_names=True,
        name_prefix="polygon_",
        export_name="edited_polygons",
        polygons_subdir=POLYGONS_SUBDIR,
        rois_subdir=ROIS_SUBDIR,
        field_names=None,
        offset_rois_to_crop=None,
        crops_subdir=CROPS_SUBDIR,
        start_scale=3.0,
        auto_load=True,
        polygon_color=OTHER_COLOR,
        active_color="yellow",
        line_scale=1.0,
        points=None,
        point_prefix="point_",
        point_color=POINT_COLOR,
        show_cells=True,
        point_marker_size=4.9,
        voronoi_cell_color=None,
        voronoi_cell_line_width=0.8,
        vertex_marker_size=3,
        label_font_size=8,
        highlight_fill_alpha=0.25,
        reference_outline_color="black",
        polygon_fill_alpha=0.0,
        polygon_fill_colors=None,
        require_backend=None,  # see _require_widget_backend; edit_polygons passes its name
    ):
        _check_y_direction(y_direction)
        for colour in (polygon_color, active_color):
            to_rgba(colour)  # a clear error for an unknown colour, before anything is drawn
        if not (isinstance(line_scale, (int, float)) and line_scale > 0):
            raise ValueError(f"line_scale must be a number > 0, not {line_scale!r}")
        self._polygon_color, self._active_color = polygon_color, active_color
        to_rgba(point_color)
        self._point_color = point_color
        self._point_prefix = point_prefix
        if points is not None:
            if hasattr(points, "geometry") and hasattr(points, "columns"):
                raise TypeError(
                    "points must be a list of (name, Point) tuples, not a GeoDataFrame."
                )
            points = list(points)
            wrong = [str(e[0]) for e in points if not isinstance(e[1], Point)]
            if wrong:
                raise TypeError(f"points must be (name, Point) tuples; not a Point: {wrong[:5]}")
        self._points = points  # None: no points layer
        self._original_points = None if points is None else list(points)
        self._point_drawn = []  # indices of the points drawn (in the loaded area)
        self._show_cells_initial = bool(show_cells)
        # how things are drawn (arguments only, not controls)
        for name, colour in (("voronoi_cell_color", voronoi_cell_color),
                             ("reference_outline_color", reference_outline_color)):  # fmt: skip
            if colour is not None:
                try:
                    to_rgba(colour)
                except ValueError:
                    raise ValueError(f"{name}: not a colour: {colour!r}") from None
        for name, value in (("point_marker_size", point_marker_size),
                            ("voronoi_cell_line_width", voronoi_cell_line_width),
                            ("vertex_marker_size", vertex_marker_size),
                            ("label_font_size", label_font_size)):  # fmt: skip
            _check_number(name, value, above=0)
        _check_number("highlight_fill_alpha", highlight_fill_alpha, at_least=0)
        if highlight_fill_alpha > 1:
            raise ValueError(
                f"highlight_fill_alpha must be between 0 and 1, not {highlight_fill_alpha!r}"
            )
        self._point_marker_size = float(point_marker_size)
        self._voronoi_cell_color = voronoi_cell_color or point_color
        self._voronoi_cell_line_width = float(voronoi_cell_line_width)
        self._vertex_marker_size = float(vertex_marker_size)
        self._label_font_size = float(label_font_size)
        self._highlight_fill_alpha = float(highlight_fill_alpha)
        self._reference_outline_color = reference_outline_color
        _check_number("polygon_fill_alpha", polygon_fill_alpha, at_least=0)
        if polygon_fill_alpha > 1:
            raise ValueError(
                f"polygon_fill_alpha must be between 0 and 1, not {polygon_fill_alpha!r}"
            )
        self._fill_alpha = float(polygon_fill_alpha)
        # no fill (alpha 0): no palette, no colouring at all (faces stay "none")
        self._fill_palette = _fill_palette(polygon_fill_colors) if self._fill_alpha > 0 else []
        self._fill_colours = {}  # polygon index -> palette index (neighbours differ)
        self._fill_key = None
        self._cell_cache = {}  # (area, its points) -> cell outlines, for the cells preview
        self._line_scale = float(line_scale)
        self._auto_load_initial = auto_load
        self._auto_names_initial = auto_names
        self._name_prefix = name_prefix
        self._export_name_initial = export_name
        self._polygons_subdir = polygons_subdir
        self._rois_subdir = rois_subdir
        self._field_names = field_names
        self._offset_rois_to_crop = offset_rois_to_crop
        self._crops_subdir = crops_subdir
        self._start_scale = float(start_scale)
        if snap not in SNAP:
            raise ValueError(f"snap must be one of {list(SNAP)}, not {snap!r}")
        self._initial_snap = (snap, bool(snap_add_vertex), bool(move_shared))
        if snap_max_vertices is not None and not (
            isinstance(snap_max_vertices, (int, np.integer)) and snap_max_vertices >= 3
        ):
            raise ValueError(
                f"snap_max_vertices must be a whole number >= 3 or None, not {snap_max_vertices!r}"
            )
        self._snap_max_vertices = snap_max_vertices
        _check_number("pick_tolerance_px", pick_tolerance_px, above=0)
        _check_zoom_step(zoom_step)
        _check_number("hole_gap_px", hole_gap_px, at_least=0)
        for name, value, low in (("max_undo", max_undo, 1), ("context_max_polygons",
                                 context_max_polygons, 0)):  # fmt: skip
            if not (isinstance(value, (int, np.integer)) and value >= low):
                raise ValueError(f"{name} must be a whole number >= {low}, not {value!r}")
        self._pick_px = float(pick_tolerance_px)
        self._zoom_step = float(zoom_step)
        self._max_undo = int(max_undo)
        self._context_max_polygons = int(context_max_polygons)
        self._hole_gap_px = float(hole_gap_px)
        self._snap_blocked = False  # the polygons loaded too dense for snapping
        self._snap_mean_vertices = 0.0
        self._draw_edge_snaps = {}  # vertices of the polygon being drawn snapped onto edges
        self._y_direction = y_direction
        self.switch_to_inline = switch_to_inline
        if hasattr(polygons, "geometry") and hasattr(polygons, "columns"):
            raise TypeError(
                "edit_polygons takes a list of (name, Polygon) tuples, not a GeoDataFrame."
            )
        self._original = list(polygons)
        self._entries = list(polygons)
        self._n_fields = len(self._entries[0]) if self._entries else 2
        self._reference = dict((e[0], e[1]) for e in reference) if reference else {}
        self._reference_geoms = np.array(
            [g if g is not None else Polygon() for g in self._reference.values()]
        )
        self._reference_tree = shapely.STRtree(self._reference_geoms)
        self._entries_tree = None  # spatial index of self._entries, rebuilt after edits
        if img is not None and is_path(img):
            self._img = _channels_last(open_image(img), _tiff_axes(img))  # (C, H, W): a view
        else:
            self._img = None if img is None else _channels_last(img)
        self._bbox = tuple(bbox) if bbox is not None else None
        self._margin = margin
        self._max_display_px = max_display_px

        self._items = self._build_items(focus)
        self._item = 0
        self._selected = None  # the active polygon: index into self._entries
        self._undo = []
        self._drag = None
        self._draw_points = []
        self._last_draw = 0.0
        self._new_counter = 0

        if require_backend:  # inputs checked: now the figure, which needs widget mode
            _require_widget_backend(require_backend)
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self._setup_figure()
        self._build_widgets()
        self._connect()
        self._load_item(0)

    def polygons(self):
        """The edited polygons (with points: the bounding areas): a new list of tuples, in
        the original order.

        Deleted polygons are left out; polygons drawn new are appended at the end. Each
        polygon is oriented as :func:`correct_polygons` does (outline counterclockwise, holes
        clockwise, shapely's convention): editing can turn a ring around.
        """
        return [_oriented_entry(e) for e in self._entries]

    def points(self):
        """The edited points: a new list of ``(name, Point)`` tuples, in the original order,
        new points at the end. Only with a points layer (``points=``; else an error)."""
        if self._points is None:
            raise RuntimeError(_NO_POINTS_LAYER)
        return list(self._points)

    def cells(self, **options):
        """The Voronoi cells of the current points and bounding areas (the polygons):
        :func:`voronoi_cells` of :meth:`points` and :meth:`polygons`, eg
        ``cells(clean_areas=True)``."""
        from .geometries import voronoi_cells

        if self._points is None:
            raise RuntimeError(_NO_POINTS_LAYER)
        return voronoi_cells(self.points(), self.polygons(), **options)

    @property
    def point_changes(self):
        """Names of the points that were moved, added or deleted, as a dict of lists."""
        if self._points is None:
            return {"moved": [], "added": [], "deleted": []}
        before = {e[0]: e[1] for e in self._original_points}
        after = {e[0]: e[1] for e in self._points}
        return {
            "moved": [n for n in after if n in before and after[n] is not before[n]],
            "added": [n for n in after if n not in before],
            "deleted": [n for n in before if n not in after],
        }

    @property
    def changes(self):
        """Names of the polygons that were edited, added or deleted, as a dict of lists."""
        before = {e[0]: e[1] for e in self._original}
        after = {e[0]: e[1] for e in self._entries}
        return {
            "edited": [n for n in after if n in before and after[n] is not before[n]],
            "added": [n for n in after if n not in before],
            "deleted": [n for n in before if n not in after],
        }

    def go_to(self, item):
        """Show review item number ``item`` (0-based)."""
        self._load_item(int(item) % len(self._items))

    def __repr__(self):
        return (
            f"PolygonEditor({len(self._entries)} {self._polygons_word()}"
            + ("" if self._points is None else f", {len(self._points)} points")
            + f"; changes: {self._change_counts_text()}). {self._results_text()}"
        )

    def _build_items(self, focus):
        """Turn ``focus`` into a list of {"names", "label"} review items."""
        if focus is None:
            label = "All polygons" if self._bbox is None else "Region"
            if not self._entries:
                label = "New polygons"
            return [{"names": [], "label": label}]
        if hasattr(focus, "columns"):  # issues table
            items = {}
            for row in focus.itertuples(index=False):
                names = [n for n in (row.polygon_1, row.polygon_2) if isinstance(n, str) and n]
                key = tuple(names)
                text = f"{row.issue}: {row.description}"
                if key in items:
                    items[key]["label"] += f"; {text}"
                else:
                    items[key] = {"names": names, "label": f"{' × '.join(names)} — {text}"}
            if not items:
                raise ValueError("The issues table is empty: nothing to review.")
            return list(items.values())
        focus = list(focus)
        if all(isinstance(f, str) for f in focus):
            return [{"names": focus, "label": ", ".join(focus)}]
        items = []
        for group in focus:
            names = [group] if isinstance(group, str) else list(group)
            items.append({"names": names, "label": " × ".join(names)})
        return items

    def _geometry_of(self, name):
        for e in self._entries:
            if e[0] == name:
                return e[1]
        for e in self._points or []:
            if e[0] == name:
                return e[1]
        return self._reference.get(name)

    def _item_view(self, item):
        """(xmin, ymin, xmax, ymax) to show for a review item."""
        if self._bbox is not None:
            return self._bbox
        geoms = [self._geometry_of(n) for n in item["names"]]
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if not geoms:
            geoms = [e[1] for e in self._entries if e[1] is not None and not e[1].is_empty]
        if not geoms:
            return self._start_view()
        xmin, ymin, xmax, ymax = shapely.total_bounds(geoms)
        m = self._margin
        return (xmin - m, ymin - m, xmax + m, ymax + m)

    def _start_view(self):
        """No polygons to show: the centre of the image, `start_scale` image pixels per
        screen pixel (or (0, 0, 100, 100) without an image)."""
        if self._img is None:
            return (0, 0, 100, 100)
        height, width = self._img.shape[:2]
        fig_w, fig_h = self.fig.get_size_inches()
        sp = self.fig.subplotpars
        dpi = self.fig.dpi
        w = fig_w * (sp.right - sp.left) * dpi * self._start_scale
        h = fig_h * (sp.top - sp.bottom) * dpi * self._start_scale
        cx, cy = width / 2, height / 2
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def _setup_figure(self):
        canvas = self.fig.canvas
        if hasattr(canvas, "header_visible"):
            canvas.header_visible = False
        if hasattr(canvas, "capture_scroll"):
            canvas.capture_scroll = False  # the mouse wheel scrolls the notebook, not the plot
        toolbar = getattr(canvas, "toolbar", None)
        if toolbar is not None and hasattr(toolbar, "toolitems"):
            # Zoom in / Zoom out buttons in the toolbar (the sidebar of the plot): the browser
            # side sends the method name of a button, which is called on the toolbar.
            toolbar.zoom_in = lambda *_: self._zoom(1 / self._zoom_step)
            toolbar.zoom_out = lambda *_: self._zoom(self._zoom_step)
            # Home, Back and Forward change the view without a mouse release on the image:
            # load the area around the new view too (auto_load), as after a pan or a zoom
            for name in ("home", "back", "forward"):
                if hasattr(toolbar, name):
                    setattr(toolbar, name, self._then_auto_load(getattr(toolbar, name)))
            self._wrap_navigation(toolbar)
            self._take_over_keys(canvas, toolbar)
            toolbar.toolitems = [
                (t[0], "Pan (or hold Space)", *t[2:]) if t[3] == "pan" else t
                for t in toolbar.toolitems
                if t[0] != "Download"
            ] + [
                ("Zoom in", f"Zoom in ({self._zoom_step:g} x)", "search-plus", "zoom_in"),
                ("Zoom out", f"Zoom out ({self._zoom_step:g} x)", "search-minus", "zoom_out"),
            ]
        fig_w, fig_h = self.fig.get_size_inches()
        m = _MARGINS
        self.fig.subplots_adjust(
            left=m["left"] / fig_w, right=1 - m["right"] / fig_w, bottom=m["bottom"] / fig_h
        )  # the top follows the title: _fit_title_space

    def _title(self):
        label = _short(self._items[self._item]["label"], 240)
        return "\n".join(textwrap.wrap(label, _TITLE_WRAP))

    def _fit_title_space(self):
        """Room above the plot for the current title's lines, and no more."""
        n_lines = self._title().count("\n") + 1
        fig_h = self.fig.get_size_inches()[1]
        self.fig.subplots_adjust(top=1 - (n_lines * _TITLE_LINE_HEIGHT + _TITLE_PAD) / fig_h)

    def _shaped_view(self, view):
        """``view`` enlarged around its centre to the shape of the plot area.

        The plot area has a fixed shape and the image is shown with equal aspect, so a view
        of another shape would leave empty bands beside or above and below it; this shows
        more of the surroundings instead.
        """
        xmin, ymin, xmax, ymax = view
        w, h = xmax - xmin, ymax - ymin
        fig_w, fig_h = self.fig.get_size_inches()
        sp = self.fig.subplotpars
        box_aspect = (fig_h * (sp.top - sp.bottom)) / (fig_w * (sp.right - sp.left))
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        if h / w < box_aspect:
            h = w * box_aspect
        else:
            w = h / box_aspect
        return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    def _build_widgets(self):
        W = widgets
        self._prev_btn = W.Button(
            icon="arrow-left", tooltip="Previous item", layout={"width": "40px"}
        )
        self._next_btn = W.Button(icon="arrow-right", tooltip="Next item", layout={"width": "40px"})
        self._item_list = W.Dropdown(layout={"width": "auto", "flex": "1"})
        # nothing to edit yet (an empty list): start drawing
        start_mode = DRAW if not self._entries else MOVE
        modes = MODES + ([POINTS] if self._points is not None else [])
        self._mode = W.ToggleButtons(
            options=[(f"{mode} ({MODE_KEYS[mode]})", mode) for mode in modes],
            value=start_mode,
            style={"button_width": "150px"},
        )
        self._mode_before_nav = start_mode  # the mode to return to after Pan / Zoom box
        self._switching_mode = False  # the mode changed by navigation, not by the user
        self._space_pan = False  # Pan switched on by holding Space
        snap, snap_add_vertex, move_shared = self._initial_snap
        self._snap = W.ToggleButtons(
            options=[(label, value) for value, label in SNAP.items()],
            value=snap,
            style={"button_width": "150px"},
            tooltips=[_SNAP_HELP[v].format(px=self._pick_px) for v in SNAP],
        )
        self._snap_add_vertex = W.Checkbox(
            value=snap_add_vertex,
            description="Add the vertex to the other polygon",
            indent=False,
            tooltip=_SNAP_INSERT_HELP,
            layout={"width": "auto"},
        )
        self._move_shared = W.Checkbox(
            value=move_shared,
            description="Move shared vertices together",
            indent=False,
            tooltip=_MOVE_SHARED_HELP,
            layout={"width": "auto"},
        )
        self._load_view_btn = W.Button(
            description="Edit current view",
            icon="crosshairs",
            tooltip="Load the background and make the polygons editable for the area "
            "shown now (after panning or zooming out beyond the loaded area)",
            layout={"width": "160px"},
        )
        self._auto_load = W.Checkbox(
            value=self._auto_load_initial,
            description="Auto-load when panning",
            indent=False,
            layout={"width": "190px"},
        )
        self._show_cells = W.Checkbox(
            value=self._show_cells_initial,
            description="Show Voronoi cells",
            indent=False,
            layout={"width": "auto"},
        )
        self._show_cells.observe(lambda _: self._redraw(), names="value")
        self._show_reference = W.Checkbox(
            value=True, description="Show reference outlines (dashed)", indent=False
        )
        self._undo_btn = W.Button(description="Undo", icon="undo", layout={"width": "90px"})
        self._delete_btn = W.Button(
            description="Delete polygon",
            icon="trash",
            button_style="danger",
            layout={"width": "140px"},
        )
        self._finish_btn = W.Button(
            description="Finish polygon", icon="check", layout={"width": "140px"}
        )
        self._new_name = W.Text(placeholder="name of new polygon", layout={"width": "180px"})
        self._auto_names = W.Checkbox(
            value=self._auto_names_initial, description="Auto-fill names", indent=False,
            layout={"width": "140px"},
        )  # fmt: skip
        if self._auto_names.value:
            self._new_name.value = self._next_auto_name(self._name_prefix)
        self._auto_names.observe(self._on_auto_names, names="value")
        self._export_name = W.Text(
            value=self._export_name_initial, description="Export as:", layout={"width": "260px"}
        )
        self._export_geojson_btn = W.Button(
            description="Export GeoJSON", icon="download", layout={"width": "150px"},
            tooltip="Save the current polygons as <name>.geojson (polygon files folder); "
            "the editor stays open",
        )  # fmt: skip
        self._export_rois_btn = W.Button(
            description="Export ImageJ ROIs", icon="download", layout={"width": "170px"},
            tooltip="Save the current polygons as an ImageJ ROI set <name>.zip (ROIs "
            "folder); the editor stays open",
        )  # fmt: skip
        self._export_geojson_btn.on_click(lambda _: self._export("geojson"))
        self._export_rois_btn.on_click(lambda _: self._export("imagej"))
        self._reset_btn = W.Button(
            description="Fit view",
            icon="expand",
            tooltip="Back to the area of the current focus item",
            layout={"width": "100px"},
        )
        self._done_btn = W.Button(
            description="Done", icon="check", button_style="success", layout={"width": "90px"}
        )
        self._help = W.HTML()
        self._status = W.HTML()

        self._prev_btn.on_click(lambda _: self.go_to(self._item - 1))
        self._next_btn.on_click(lambda _: self.go_to(self._item + 1))
        self._item_list.observe(self._on_item_list, names="value")
        self._mode.observe(self._on_mode, names="value")
        self._snap.observe(self._on_snap, names="value")
        self._snap_add_vertex.observe(
            lambda change: self._say_info(_SNAP_INSERT_HELP) if change["new"] else None,
            names="value",
        )
        self._move_shared.observe(
            lambda change: self._say_info(_MOVE_SHARED_HELP) if change["new"] else None,
            names="value",
        )
        self._sync_snap_controls()
        self._undo_btn.on_click(lambda _: self._undo_step())
        self._delete_btn.on_click(lambda _: self._delete_selected())
        self._finish_btn.on_click(lambda _: self._finish_new_polygon())
        self._reset_btn.on_click(lambda _: self._back_to_item())
        self._load_view_btn.on_click(lambda _: self._edit_current_view())
        self._auto_load.observe(self._sync_load_button, names="value")
        self._sync_load_button()
        self._show_reference.observe(lambda _: self._refresh_outlines(), names="value")
        self._done_btn.on_click(lambda _: self._done())

        def label(title, note=""):
            return W.HTML(f"<b>{title}</b>" + (f" <i>({note})</i>" if note else ""))

        rows = []
        if len(self._items) > 1:
            rows += [
                label("Focus area navigation"),
                W.HBox([self._prev_btn, self._next_btn, self._item_list]),
            ]
        rows += [
            label("Mode", "what a click on the image does"),
            self._mode,
            label("Snapping to other polygons", "when moving or placing vertices"),
            W.HBox([self._snap, self._snap_add_vertex]),
            self._move_shared,
            label("Actions"),
            W.HBox(
                [
                    self._undo_btn,
                    self._delete_btn,
                    self._reset_btn,
                    self._load_view_btn,
                    self._auto_load,
                    self._done_btn,
                ]
            ),
            W.HBox([self._new_name, self._auto_names, self._finish_btn]),
            W.HBox([self._export_name, self._export_geojson_btn, self._export_rois_btn]),
        ]
        if self._reference:
            rows.append(self._show_reference)
        if self._points is not None:
            rows.append(self._show_cells)
        rows += [
            self._help,
            # With `%matplotlib widget` the canvas is a widget; otherwise (e.g. in tests,
            # off-screen) it cannot be embedded and a placeholder takes its place.
            self.fig.canvas if isinstance(self.fig.canvas, W.DOMWidget) else W.Output(),
            self._status,
        ]
        self.widget = W.VBox(rows)
        self._on_mode({"new": self._mode.value})  # the help of the start mode

    def _connect(self):
        c = self.fig.canvas
        c.mpl_connect("button_press_event", self._on_press)
        c.mpl_connect("motion_notify_event", self._on_motion)
        c.mpl_connect("button_release_event", self._on_release)
        c.mpl_connect("key_press_event", self._on_key)
        c.mpl_connect("key_release_event", self._on_key_release)

    def _load_item(self, index):
        self._item = index
        self._selected = None
        self._draw_points = []
        item = self._items[index]
        self._focus_names = set(item["names"])
        self._fit_title_space()
        self._set_view(self._shaped_view(self._item_view(item)))
        self._redraw()
        self._fit_view()
        self._refresh_item_list()

    def _set_view(self, view):
        """Load the area around ``view``: background image, and the polygons to draw."""
        self._view = view
        xmin, ymin, xmax, ymax = view
        w, h = xmax - xmin, ymax - ymin
        self._region = (
            xmin - _CONTEXT_FRACTION * w,
            ymin - _CONTEXT_FRACTION * h,
            xmax + _CONTEXT_FRACTION * w,
            ymax + _CONTEXT_FRACTION * h,
        )
        self._read_background()

    def _read_background(self):
        """Read the image in the loaded region (once per item or "Edit current view")."""
        self._bg = None
        if self._img is None:
            return
        H, W = self._img.shape[0], self._img.shape[1]
        xmin, ymin, xmax, ymax = self._region
        box = (
            max(0, int(xmin)),
            max(0, int(ymin)),
            min(W, int(np.ceil(xmax))),
            min(H, int(np.ceil(ymax))),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            return  # the region lies outside the image
        region, extent = _crop_image(self._img, box, self._max_display_px)
        self._bg = (_display_ready(region), extent)

    def _visible_indices(self):
        """Indices of the polygons in the loaded region: drawn and editable."""
        if not self._entries:
            return []
        geoms = np.array([e[1] if e[1] is not None else Polygon() for e in self._entries])
        return list(np.flatnonzero(shapely.intersects(geoms, shapely.box(*self._region))))

    def _take_over_keys(self, canvas, toolbar):
        """matplotlib's own keys (eg "p": Pan, "o": Zoom box, "h": Home) keep working,
        except those the editor uses (its mode keys and Space)."""
        manager = getattr(canvas, "manager", None)
        handler_id = getattr(manager, "key_press_handler_id", None)
        if handler_id is None:
            return
        from matplotlib.backend_bases import key_press_handler

        own = {MODE_KEYS[m] for m in MODES} | set(_SPACE_KEYS)
        if self._points is not None:
            own.add(MODE_KEYS[POINTS])
        canvas.mpl_disconnect(handler_id)
        manager.key_press_handler_id = canvas.mpl_connect(
            "key_press_event",
            lambda event: None if event.key in own else key_press_handler(event, canvas, toolbar),
        )

    def _wrap_navigation(self, toolbar):
        """Pan and Zoom box (toolbar buttons, the keys of matplotlib, Space): while on, no
        mode is shown selected; when switched off, the last mode comes back."""
        for name in ("pan", "zoom"):
            tool = getattr(toolbar, name)

            def wrapped(*args, _tool=tool, **kwargs):
                result = _tool(*args, **kwargs)
                self._after_navigation_toggle()
                return result

            setattr(toolbar, name, wrapped)

    def _navigation(self):
        """The toolbar tool on: "PAN", "ZOOM" or "NONE" (also without a toolbar)."""
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        mode = getattr(toolbar, "mode", None)
        return getattr(mode, "name", "NONE") if mode else "NONE"

    def _set_mode_quietly(self, mode):
        """Show ``mode`` (None: none selected) without the effects of choosing it."""
        self._switching_mode = True
        try:
            self._mode.value = mode
        finally:
            self._switching_mode = False

    def _after_navigation_toggle(self):
        toolbar = self.fig.canvas.toolbar
        nav = self._navigation()
        if hasattr(toolbar, "_current_action"):  # the button shown pressed (ipympl)
            toolbar._current_action = {"PAN": "pan", "ZOOM": "zoom"}.get(nav, "")
        if nav == "NONE":
            self._space_pan = False
            if self._mode.value is None:
                self._set_mode_quietly(self._mode_before_nav)
        elif self._mode.value is not None:
            self._mode_before_nav = self._mode.value
            self._set_mode_quietly(None)

    def _navigation_off(self):
        """Switch off Pan / Zoom box (eg when a mode is chosen)."""
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        nav = self._navigation()
        if nav == "PAN":
            toolbar.pan()
        elif nav == "ZOOM":
            toolbar.zoom()

    def _choose_mode(self, mode):
        """A mode chosen by its key: as a click on its button (Pan / Zoom box switched off)."""
        if self._mode.value == mode:
            self._navigation_off()
        else:
            self._mode.value = mode  # _on_mode switches navigation off

    def _then_auto_load(self, navigate):
        """``navigate`` (a toolbar button's method), then the area around the new view loaded
        if needed (auto_load)."""

        def wrapped(*args, **kwargs):
            result = navigate(*args, **kwargs)
            self._navigated()
            return result

        return wrapped

    def _navigated(self):
        """After a change of the view by the toolbar: load its surroundings if needed."""
        if not self._maybe_auto_load():
            self.fig.canvas.draw_idle()

    def _sync_load_button(self, _change=None):
        """ "Edit current view" only while automatic loading is off: with it on, every way of
        moving the view (pan, zoom, Home, Back, Forward) loads what is needed by itself."""
        on = self._auto_load.value
        self._load_view_btn.disabled = on
        self._load_view_btn.tooltip = (
            "Loading happens automatically (Auto-load when panning); untick it to load by hand"
            if on
            else "Load the background and make the polygons editable for the area shown now "
            "(after panning or zooming out beyond the loaded area)"
        )

    def _edit_current_view(self):
        """Make the area shown now editable, with its background (after panning/zooming)."""
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        self._set_view((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        self._redraw()  # keeps the current zoom
        self._say_info("The area shown is loaded and editable.")

    def _back_to_item(self):
        """Back to the area of the current focus item."""
        self._set_view(self._shaped_view(self._item_view(self._items[self._item])))
        self._redraw()
        self._fit_view()

    def _redraw(self):
        """Redraw everything, keeping the current zoom."""
        ax = self.ax
        limits = (ax.get_xlim(), ax.get_ylim()) if getattr(self, "_drawn", False) else None
        ax.clear()  # also removes the axis-limit callbacks: connected again below
        self._drawn = True
        self._artists = {}
        if self._bg is not None:
            region, (x0, x1, y0, y1) = self._bg
            ax.imshow(region, extent=(x0, x1, y1, y0), cmap="gray", interpolation="nearest")

        # Context outlines and reference outlines: one collection each, filled in by
        # _update_context for the area around the screen.
        self._entries_tree = None
        self._context_lines = LineCollection(
            [],
            colors=self._polygon_color,
            linewidths=0.7 * self._line_scale,
            alpha=0.9,
            zorder=1,
        )
        self._reference_lines = LineCollection(
            [],
            colors=self._reference_outline_color,
            linestyles="--",
            linewidths=0.8 * self._line_scale,
            alpha=0.7,
            zorder=2,
        )
        ax.add_collection(self._context_lines, autolim=False)
        ax.add_collection(self._reference_lines, autolim=False)
        self._context_window = None

        visible = self._visible_indices()
        self._visible_set = set(visible)
        self._update_snap_availability(visible)
        n_focus = 0
        fill = self._polygon_fill(visible) if self._fill_alpha > 0 else {}
        highlight = min(
            1.0, max(self._highlight_fill_alpha, self._fill_alpha + _HIGHLIGHT_ALPHA_STEP)
        )
        for idx in visible:
            name, geom = self._entries[idx][0], self._entries[idx][1]
            in_focus = name in self._focus_names
            if in_focus:
                color = FOCUS_COLORS[n_focus % len(FOCUS_COLORS)]
                n_focus += 1
            else:
                color = self._polygon_color
            selected = idx == self._selected
            if selected:
                face = to_rgba(self._active_color, highlight)
            elif in_focus:
                face = to_rgba(color, highlight)
            elif idx in fill:
                face = to_rgba(fill[idx], self._fill_alpha)
            else:
                face = "none"  # outlines only: the tissue stays visible
            patches = []
            for part in _parts(geom):
                patch = _polygon_patch(
                    part,
                    facecolor=face,
                    edgecolor=self._active_color if selected else color,
                    linewidth=(2.5 if selected else (1.8 if in_focus else 0.9)) * self._line_scale,
                )
                ax.add_patch(patch)
                patches.append(patch)
            markers = None
            if isinstance(geom, Polygon) and (selected or in_focus or len(visible) <= 60):
                coords = np.concatenate(_rings(geom))  # outline and holes
                (markers,) = ax.plot(
                    coords[:, 0],
                    coords[:, 1],
                    "o",
                    linestyle="none",
                    markersize=self._vertex_marker_size + (2 if selected else 0),
                    color=self._active_color if selected else color,
                    markeredgecolor="black",
                    markeredgewidth=0.5,
                    zorder=4,
                )
            if in_focus or selected:
                p = geom.representative_point()
                ax.text(
                    p.x,
                    p.y,
                    name,
                    fontsize=self._label_font_size,
                    ha="center",
                    va="center",
                    zorder=5,
                    bbox=dict(facecolor="white", alpha=0.6, pad=1, edgecolor="none"),
                )
            self._artists[idx] = (patches, markers)

        self._draw_overlaps(visible)
        if self._points is not None:
            self._draw_point_layer()
        if self._draw_points:
            pts = np.asarray(self._draw_points)
            ax.plot(pts[:, 0], pts[:, 1], "o-", color="red", markersize=5, zorder=6)

        ax.set_aspect("equal")  # views are shaped to the plot area: _shaped_view
        ax.set_title(self._title(), fontsize=_TITLE_FONTSIZE)
        if limits is not None:
            ax.set_xlim(limits[0])
            ax.set_ylim(limits[1])
        ax.callbacks.connect("xlim_changed", lambda _ax: self._update_context())
        ax.callbacks.connect("ylim_changed", lambda _ax: self._update_context())
        self._update_context()
        self._update_status()
        self.fig.canvas.draw_idle()

    def _polygon_fill(self, visible):
        """{polygon index: fill colour} for the polygons ``visible``: polygons that touch get
        different colours; each keeps its previous colour where its neighbours allow it.
        Recomputed only when the loaded polygons change."""
        key = tuple((i, id(self._entries[i][1])) for i in visible)
        if key != self._fill_key:
            geoms = [self._entries[i][1] for i in visible]
            ok = [g is not None and not g.is_empty for g in geoms]
            idx = [i for i, good in zip(visible, ok, strict=True) if good]
            arr = np.array([g for g, good in zip(geoms, ok, strict=True) if good], dtype=object)
            neighbours = {i: set() for i in idx}
            if len(arr):
                a, b = shapely.STRtree(arr).query(arr, predicate="intersects")
                for p, q in zip(a.tolist(), b.tolist(), strict=True):
                    if p != q:
                        neighbours[idx[p]].add(idx[q])
            self._fill_colours = _colour_neighbours(
                neighbours, len(self._fill_palette), self._fill_colours
            )
            self._fill_key = key
        return {i: self._fill_palette[c] for i, c in self._fill_colours.items()}

    def _point_xy(self):
        return np.array([[e[1].x, e[1].y] for e in self._points], dtype=float).reshape(-1, 2)

    def _check_points(self):
        """What check_points reports, for the points and the areas (the polygons) now."""
        areas = [
            (e[0], e[1])
            for e in self._entries
            if isinstance(e[1], (Polygon, MultiPolygon)) and not e[1].is_empty
        ]
        found = _points_in_areas(self._points, areas)
        counts = [len(found["members"][i]) for i in range(len(areas))]
        self._point_areas, self._point_members = areas, found["members"]
        return {
            "outside": set(found["outside"]),
            "repeated": [str(n) for n, _ in found["repeated"]],
            "in_several": [str(n) for n, _ in found["in_several"]],
            "empty": [str(areas[i][0]) for i, c in enumerate(counts) if c == 0],
            "single": [str(areas[i][0]) for i, c in enumerate(counts) if c == 1],
        }

    def _draw_cells_preview(self):
        """The cells voronoi_cells would make (dashed), for the areas in the loaded area;
        each area's cells computed once for its points (cached)."""
        region = shapely.box(*self._region)
        segments, cache = [], {}
        for i, (_, area) in enumerate(self._point_areas):
            members = self._point_members[i]
            if len(members) < 2 or not area.intersects(region):
                continue  # one point: the cell is the area itself (drawn already)
            # the area's shape itself (not its id, which a new object may reuse) and its points
            key = (area.wkb, tuple((str(n), p.x, p.y) for n, p in members))
            if key not in self._cell_cache:
                try:
                    cells, _ = _voronoi_in_area(members, area)
                except (shapely.errors.GEOSException, ValueError, StopIteration):
                    cells = []  # eg an invalid area: no preview for it
                self._cell_cache[key] = [
                    np.asarray(ring.coords)
                    for _, cell in cells
                    for part in _parts(cell)
                    for ring in [part.exterior, *part.interiors]
                ]
            cache[key] = self._cell_cache[key]
            segments += cache[key]
        self._cell_cache = cache  # only what is in use now
        self.ax.add_collection(
            LineCollection(
                segments, colors=self._voronoi_cell_color, linestyles="--",
                linewidths=self._voronoi_cell_line_width * self._line_scale, alpha=0.9,
                zorder=3,
            ),
            autolim=False,
        )  # fmt: skip

    def _draw_point_layer(self):
        """The points in the loaded area as one scatter (fast to update while dragging);
        points outside every area in red, points under review larger, with their name; and
        the cells preview."""
        self._point_check = self._check_points()
        if self._show_cells.value:
            self._draw_cells_preview()
        xy = self._point_xy()
        self._point_artist, self._point_drawn = None, []
        if not len(xy):
            return
        rx0, ry0, rx1, ry1 = self._region
        drawn = np.flatnonzero(
            (xy[:, 0] >= rx0) & (xy[:, 0] <= rx1) & (xy[:, 1] >= ry0) & (xy[:, 1] <= ry1)
        )
        self._point_drawn = drawn.tolist()
        if not len(drawn):
            return
        names = [self._points[i][0] for i in drawn]
        outside = self._point_check["outside"]
        colours = [_POINT_OUTSIDE_COLOR if str(n) in outside else self._point_color for n in names]
        d = self._point_marker_size  # diameter; a scatter's size is the marker's area
        sizes = [(1.7 * d) ** 2 if n in self._focus_names else d**2 for n in names]
        self._point_artist = self.ax.scatter(
            xy[drawn, 0], xy[drawn, 1], s=sizes, c=colours, edgecolors="black",
            linewidths=0.6, zorder=5,
        )  # fmt: skip
        for i in drawn:
            if self._points[i][0] in self._focus_names:
                self.ax.annotate(
                    str(self._points[i][0]), (xy[i, 0], xy[i, 1]), xytext=(6, 6),
                    textcoords="offset points", fontsize=self._label_font_size, zorder=6,
                    bbox=dict(facecolor="white", alpha=0.6, pad=1, edgecolor="none"),
                )  # fmt: skip

    def _points_status(self):
        """The status line's report on the points: (HTML, kind)."""
        check = self._point_check
        problems = []
        if check["outside"]:
            problems.append(
                f"{len(check['outside'])} outside every bounding area (red: no Voronoi cell)"
            )
        if check["repeated"]:
            problems.append(f"{len(check['repeated'])} at the same place as another (left out)")
        if check["in_several"]:
            problems.append(
                f"{len(check['in_several'])} in more than one bounding area (to the first)"
            )
        if check["empty"]:
            problems.append("bounding areas without points (no Voronoi cells): "
                            f"{', '.join(check['empty'][:5])}"
                            + (" ..." if len(check["empty"]) > 5 else ""))  # fmt: skip
        if check["single"]:
            problems.append("bounding areas with one point (one Voronoi cell): "
                            f"{', '.join(check['single'][:5])}"
                            + (" ..." if len(check["single"]) > 5 else ""))  # fmt: skip
        text = f"Points: {len(self._points)}"
        if not problems:
            return (
                html.escape(text + ", each in one bounding area; every bounding area has points."),
                "plain",
            )
        return html.escape(text + "; " + "; ".join(problems) + "."), "warning"

    def _nearest_point(self, event):
        """Index (in the points list) of the drawn point nearest to the click, within the
        pick tolerance, or None."""
        if not self._point_drawn or event.x is None:
            return None
        xy = self._point_xy()[self._point_drawn]
        d = np.hypot(*(self._to_screen(xy) - np.array([event.x, event.y])).T)
        k = int(np.argmin(d))
        return self._point_drawn[k] if d[k] <= self._pick_px else None

    def _next_point_name(self):
        used = {str(e[0]) for e in self._points}
        k = len(self._points) + 1
        while f"{self._point_prefix}{k:03d}" in used:
            k += 1
        return f"{self._point_prefix}{k:03d}"

    def _press_points(self, event):
        """Points mode: a click adds a point, a drag moves one, a right click deletes one."""
        k = self._nearest_point(event)
        if event.button == 3:
            if k is not None:
                self._push_undo()
                name = self._points.pop(k)[0]
                self._redraw()
                self._say_info(f"Deleted point '{name}'.")
            return
        if event.button != 1:
            return
        if k is not None:
            self._drag = {"kind": "point", "point": k, "moved": False}
            return
        self._push_undo()
        n_fields = len(self._original_points[0]) if self._original_points else 2
        name = self._next_point_name()
        self._points.append((name, Point(event.xdata, event.ydata)) + (None,) * (n_fields - 2))
        self._redraw()
        self._say_info(f"Added point '{name}'.")

    def _refresh_outlines(self):
        self._update_context(force=True)
        self.fig.canvas.draw_idle()

    def _update_context(self, force=False):
        """Fill the context and reference outlines for the screen and its surroundings.

        Called whenever the axis limits change (pan, zoom); does nothing while the screen
        stays inside the area already covered.
        """
        if not hasattr(self, "_context_lines"):
            return
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        screen = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        covered = self._context_window
        if (
            not force
            and covered is not None
            and covered[0] <= screen[0]
            and covered[1] <= screen[1]
            and screen[2] <= covered[2]
            and screen[3] <= covered[3]
        ):
            return
        w, h = screen[2] - screen[0], screen[3] - screen[1]
        window = (
            screen[0] - _CONTEXT_EXCESS * w,
            screen[1] - _CONTEXT_EXCESS * h,
            screen[2] + _CONTEXT_EXCESS * w,
            screen[3] + _CONTEXT_EXCESS * h,
        )
        self._context_window = window

        if self._entries_tree is None:
            self._entries_geoms = np.array(
                [e[1] if e[1] is not None else Polygon() for e in self._entries]
            )
            self._entries_tree = shapely.STRtree(self._entries_geoms)
        context = _outline_segments(
            self._entries_tree, self._entries_geoms, window, screen, exclude=self._visible_set,
            max_polygons=self._context_max_polygons,
        )  # fmt: skip
        self._context_lines.set_segments(context)

        reference = []
        if self._reference and self._show_reference.value:
            reference = _outline_segments(
                self._reference_tree, self._reference_geoms, window, screen,
                max_polygons=self._context_max_polygons,
            )  # fmt: skip
        self._reference_lines.set_segments(reference)

    def _draw_overlaps(self, visible):
        geoms = [self._entries[i][1] for i in visible]
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if len(geoms) < 2:
            return
        tree = shapely.STRtree(geoms)
        for a, b in zip(*tree.query(geoms, predicate="intersects"), strict=True):
            if a >= b:
                continue
            try:
                overlap = geoms[a].intersection(geoms[b])
            except shapely.errors.GEOSException:
                continue
            if overlap.area <= _MIN_OVERLAP_AREA:
                continue
            for part in _parts(overlap):
                self.ax.add_patch(
                    _polygon_patch(
                        part,
                        facecolor="red",
                        alpha=0.5,
                        edgecolor="red",
                        hatch="////",
                        zorder=3,
                    )
                )

    def _fit_view(self):
        xmin, ymin, xmax, ymax = self._view
        self.ax.set_xlim(xmin, xmax)
        # y down (default), as in ImageJ; or up
        self.ax.set_ylim((ymax, ymin) if self._y_direction == "down" else (ymin, ymax))
        self.fig.canvas.draw_idle()

    def _update_status(self):
        parts = [
            (
                f"<b>Item {self._item + 1}/{len(self._items)}</b>: "
                f"{html.escape(self._items[self._item]['label'])}",
                "plain",
            )
        ]
        point_names = {e[0] for e in self._points or []}
        missing = [
            n for n in self._focus_names if self._index_of(n) is None and n not in point_names
        ]
        if missing:
            parts.append(
                (
                    f"Not in the polygon list (removed?): {html.escape(', '.join(missing))}",
                    "warning",
                )
            )
        item_problems = self._focus_problems()
        if self._focus_names:
            if item_problems:
                parts.append(("; ".join(item_problems), "warning"))
            else:
                parts.append(
                    ("&#10003; No overlaps or invalid shapes among these polygons.", "plain")
                )
        if self._selected is not None:
            parts.append((self._describe(self._selected), "plain"))
        if self._snap_blocked:
            parts.append((html.escape(self._snap_blocked_text()), "warning"))
        if self._points is not None and hasattr(self, "_point_check"):
            parts.append(self._points_status())
        parts.append((html.escape(f"Changes so far: {self._change_counts_text()}."), "plain"))
        self._status.value = _messages_html(parts)

    def _polygons_word(self):
        """What the polygons are called: with points (Voronoi work) they are the bounding
        areas of the Voronoi cells."""
        return "polygons" if self._points is None else "polygons (bounding areas)"

    def _change_counts_text(self):
        """Eg "polygons (bounding areas) 2 edited, 0 added, 0 deleted; points 7 moved, ..."."""
        c = self.changes
        text = (
            f"{self._polygons_word()} {len(c['edited'])} edited, {len(c['added'])} added, "
            f"{len(c['deleted'])} deleted"
        )
        if self._points is not None:
            p = self.point_changes
            text += (
                f"; points {len(p['moved'])} moved, {len(p['added'])} added, "
                f"{len(p['deleted'])} deleted"
            )
        return text

    def _results_text(self):
        """How to get the results, eg "Get the polygons with .polygons()"."""
        if self._points is None:
            return "Get the polygons with .polygons()."
        return (
            "Get the polygons (bounding areas) with .polygons(), the points with .points(), "
            "and the Voronoi cells with .cells()."
        )

    def _describe(self, idx):
        name, geom = self._entries[idx][0], self._entries[idx][1]
        if isinstance(geom, Polygon):
            holes = len(geom.interiors)
            n = f"{len(geom.exterior.coords) - 1} vertices" + (
                f", {holes} hole(s)" if holes else ""
            )
        else:  # a MultiPolygon: shown, not editable
            parts = list(geom.geoms)
            vertices = sum(len(ring) for part in parts for ring in _rings(part))
            n = f"{len(parts)} parts, {vertices} vertices (not editable)"
        text = f"<b>Active: {html.escape(str(name))}</b> — {n}, area {geom.area:.1f} px², "
        if geom.is_valid:
            text += "valid"
        else:
            reason = html.escape(explain_validity(geom))
            text += _message_html(f"invalid: {reason}", "warning")
        overlaps = self._overlaps_of(idx)
        if overlaps:
            listed = ", ".join(f"{html.escape(str(o))} ({a:.1f} px²)" for o, a in overlaps)
            text += "; " + _message_html(f"overlaps {listed}", "warning")
        if isinstance(geom, MultiPolygon):
            text += " (several parts: only the polygon can be deleted)"
        return text

    def _overlaps_of(self, idx):
        geom = self._entries[idx][1]
        result = []
        for j in self._visible_indices():
            if j == idx:
                continue
            other = self._entries[j][1]
            try:
                area = geom.intersection(other).area
            except shapely.errors.GEOSException:
                continue
            if area > _MIN_OVERLAP_AREA:
                result.append((self._entries[j][0], area))
        return result

    def _focus_problems(self):
        idxs = [i for i in (self._index_of(n) for n in self._focus_names) if i is not None]
        problems = []
        for i in list(idxs):
            g = self._entries[i][1]
            if g is None or g.is_empty:  # nothing to draw or compare: named, left out below
                problems.append(f"'{html.escape(str(self._entries[i][0]))}' is missing or empty")
                idxs.remove(i)
            elif not g.is_valid:
                problems.append(f"'{html.escape(str(self._entries[i][0]))}' is invalid")
        for a in idxs:
            for b in idxs:
                if a < b:
                    try:
                        area = self._entries[a][1].intersection(self._entries[b][1]).area
                    except shapely.errors.GEOSException:
                        continue
                    if area > _MIN_OVERLAP_AREA:
                        problems.append(
                            f"'{html.escape(str(self._entries[a][0]))}' and "
                            f"'{html.escape(str(self._entries[b][0]))}' overlap ({area:.1f} px²)"
                        )
        return problems

    def _refresh_item_list(self):
        if len(self._items) <= 1:
            return
        options = [(f"{i + 1}. {_short(it['label'], 90)}", i) for i, it in enumerate(self._items)]
        self._item_list.unobserve(self._on_item_list, names="value")
        self._item_list.options = options
        self._item_list.value = self._item
        self._item_list.observe(self._on_item_list, names="value")

    def _index_of(self, name):
        for i, e in enumerate(self._entries):
            if e[0] == name:
                return i
        return None

    def _push_undo(self):
        points = None if self._points is None else list(self._points)
        self._undo.append((list(self._entries), self._selected, points))
        del self._undo[: -self._max_undo]

    def _undo_step(self):
        if not self._undo:
            self._say("Nothing to undo.")
            return
        hidden = self._undo_outside_view()
        if hidden:
            self._say(
                f"Not undone: the last change (to {html.escape(', '.join(hidden))}) is outside "
                "the view. Go there first (eg with Back, or zoom out), then undo again.",
                "warning",
            )
            return
        self._entries, self._selected, points = self._undo.pop()
        if points is not None:
            self._points = points
        self._redraw()

    def _undo_outside_view(self):
        """The names of the polygons (and points) the next undo would change, if none of them
        is in the current view (else an empty list): an undo should be seen happening."""
        before, _, before_points = self._undo[-1]
        changed = []
        for now, then in ((self._entries, before), (self._points, before_points)):
            if now is None or then is None:
                continue
            now_ids, then_ids = {id(e[1]) for e in now}, {id(e[1]) for e in then}
            changed += [e for e in now if id(e[1]) not in then_ids]
            changed += [e for e in then if id(e[1]) not in now_ids]
        shapes = [e for e in changed if e[1] is not None and not e[1].is_empty]
        if not shapes:
            return []
        (x0, x1), (y0, y1) = sorted(self.ax.get_xlim()), sorted(self.ax.get_ylim())
        for _, geom, *_ in shapes:
            gx0, gy0, gx1, gy1 = geom.bounds
            if gx0 <= x1 and gx1 >= x0 and gy0 <= y1 and gy1 >= y0:
                return []
        return sorted({str(e[0]) for e in shapes})

    def _set_geometry(self, idx, geom):
        entry = self._entries[idx]
        self._entries[idx] = (entry[0], geom, *entry[2:])

    # Vertices are addressed by ring and position: ring 0 is the outline, 1, 2, ... the holes.

    def _move_vertex(self, idx, vertex, x, y, ring=0):
        rings = _rings(self._entries[idx][1])
        rings[ring][vertex] = (x, y)
        self._set_geometry(idx, _from_rings(rings))

    def _insert_vertex(self, idx, edge, x, y, ring=0):
        rings = _rings(self._entries[idx][1])
        rings[ring] = np.insert(rings[ring], edge + 1, (x, y), axis=0)
        self._set_geometry(idx, _from_rings(rings))

    def _delete_vertex(self, idx, vertex, ring=0):
        """Delete a vertex; a hole left with fewer than 3 vertices is removed. Returns False
        if nothing was deleted, "hole" if a hole was removed, else True."""
        rings = _rings(self._entries[idx][1])
        if len(rings[ring]) > 3:
            rings[ring] = np.delete(rings[ring], vertex, axis=0)
            self._set_geometry(idx, _from_rings(rings))
            return True
        if ring == 0:
            self._say("A polygon needs at least 3 vertices: delete the polygon instead.")
            return False
        del rings[ring]  # a hole cannot have fewer than 3 vertices: it is removed
        self._set_geometry(idx, _from_rings(rings))
        return "hole"

    def _delete_selected(self):
        if self._selected is None:
            self._say("Click inside a polygon first to make it active.")
            return
        self._push_undo()
        name = self._entries[self._selected][0]
        del self._entries[self._selected]
        self._selected = None
        self._redraw()
        self._say(f"Deleted '{html.escape(str(name))}'. Undo brings it back.", "plain")

    def _finish_new_polygon(self):
        if len(self._draw_points) < 3:
            self._say(f"Place at least 3 vertices first (mode '{DRAW}').")
            return
        typed = self._new_name.value.strip()
        renamed = ""
        if self._auto_names.value:
            name = self._next_auto_name(typed or self._name_prefix)
        elif not typed:
            self._new_counter += 1
            name = f"new_{self._new_counter}"
            while self._index_of(name) is not None:
                self._new_counter += 1
                name = f"new_{self._new_counter}"
        else:
            name = self._free_name(typed)
            if name != typed:
                renamed = f" ('{html.escape(typed)}' was taken)"
        self._push_undo()
        shared = set()
        for point in self._draw_points:  # vertices snapped onto other polygons' edges
            if point in self._draw_edge_snaps:
                owner, ring = self._draw_edge_snaps[point]
                if self._add_vertex_on_edge(owner, ring, *point):
                    shared.add(str(self._entries[owner][0]))
        self._draw_edge_snaps = {}
        polygon = orient(Polygon(self._draw_points), sign=1.0)  # counterclockwise
        entry = (name, polygon) + (None,) * (self._n_fields - 2)
        self._entries.append(entry)
        self._selected = len(self._entries) - 1
        self._focus_names.add(name)
        self._draw_points = []
        self._new_name.value = self._next_auto_name(name) if self._auto_names.value else ""
        self._redraw()
        problem = "" if polygon.is_valid else f" It is not valid: {explain_validity(polygon)}."
        added_to = (
            f" Vertices added to {html.escape(', '.join(sorted(shared)))} where it meets them."
            if shared
            else ""
        )
        self._say(
            f"Added '{html.escape(name)}'{renamed}.{added_to}{html.escape(problem)}",
            "warning" if problem else "plain",
        )

    def _free_name(self, name):
        """``name``, or ``name_2``, ``name_3``, ... if it is in use."""
        if self._index_of(name) is None:
            return name
        k = 2
        while self._index_of(f"{name}_{k}") is not None:
            k += 1
        return f"{name}_{k}"

    def _next_auto_name(self, text):
        """The first free automatic name from ``text``: a name ending in a number counts on
        from that number (same zero padding); otherwise ``text`` is the prefix of a
        3-digit number from 001 (``polygon_`` -> ``polygon_001``; ``region`` ->
        ``region_001``)."""
        import re

        match = re.fullmatch(r"(.*?)(\d+)", text)
        if match:
            prefix, digits = match.group(1), match.group(2)
            number, width = int(digits), len(digits)
            if self._index_of(text) is not None:  # in use (eg just drawn): the next one
                number += 1
        else:
            prefix = text if text.endswith(("_", "-", " ")) or not text else f"{text}_"
            number, width = 1, 3
        while self._index_of(f"{prefix}{number:0{width}d}") is not None:
            number += 1
        return f"{prefix}{number:0{width}d}"

    def _on_auto_names(self, change):
        if change["new"]:
            self._new_name.value = self._next_auto_name(
                self._new_name.value.strip() or self._name_prefix
            )

    def _export(self, kind):
        """Save the current polygons, and points if any, in one file (GeoJSON or ImageJ ROI
        set); the editor stays open."""
        from .geometries import polygons_to_imagej_rois, save_polys_to_geojson

        name = self._export_name.value.strip()
        if not name:
            self._say("Type a file name in 'Export as' first.")
            return
        polygons = [
            _oriented_entry(e)
            for e in self._entries
            if isinstance(e[1], (Polygon, MultiPolygon)) and not e[1].is_empty
        ]
        multipart = [str(e[0]) for e in polygons if isinstance(e[1], MultiPolygon)]
        # Warnings (eg an offset from the crop's file name) would not reach the notebook from
        # a button: they are shown in the status line.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if multipart:
                how = (
                    "kept as MultiPolygons"
                    if kind == "geojson"
                    else "written as one ROI per part, <name>_part1, <name>_part2, ..."
                )
                shown = ", ".join(multipart[:10]) + (", ..." if len(multipart) > 10 else "")
                warnings.warn(
                    f"{len(multipart)} polygon(s) are made of several parts (MultiPolygon), "
                    f"{how}: {shown}",
                    stacklevel=2,
                )
            try:
                if kind == "geojson":
                    stem = name[:-8] if name.lower().endswith(".geojson") else name
                    path = save_polys_to_geojson(
                        polygons + list(self._points or []), f"{stem}.geojson",
                        subdir=self._polygons_subdir, field_names=self._field_names,
                    )  # fmt: skip
                else:
                    path = polygons_to_imagej_rois(
                        polygons, name, subdir=self._rois_subdir,
                        offset_rois_to_crop=self._offset_rois_to_crop,
                        crops_subdir=self._crops_subdir, points=self._points,
                    )  # fmt: skip
            except Exception as err:  # eg wrong field names: say so, keep the editor open
                self._say(f"Export failed: {html.escape(str(err))}")
                return
        self.last_export = path
        points = "" if self._points is None else f" and {len(self._points)} point(s)"
        message = f"Exported {len(polygons)} polygon(s){points} to {path}"
        if kind != "geojson":  # (the note polygons_to_imagej_rois logs would not show here)
            message += " (coordinates rounded to whole pixels, as ImageJ ROIs are written)"
        if not caught:
            self._say_info(message)
            return
        notes = "".join(f"<br>&#9888; {html.escape(str(w.message))}" for w in caught)
        self._say(html.escape(message) + notes, "warning")  # something to check

    def _on_key(self, event):
        """Ctrl+Z (Cmd+Z): undo; while drawing a new polygon, remove its last vertex. m, a, d,
        n: the modes; Space held: Pan."""
        mode = {key: m for m, key in MODE_KEYS.items()}.get(event.key)
        if mode == POINTS and self._points is None:
            mode = None  # no points layer
        if mode is not None:
            self._choose_mode(mode)
            return
        if event.key in _SPACE_KEYS:
            toolbar = getattr(self.fig.canvas, "toolbar", None)
            if toolbar is not None and self._navigation() != "PAN":
                if self._navigation() == "ZOOM":
                    toolbar.zoom()  # off first
                toolbar.pan()
                self._space_pan = True  # (after: switching on resets it)
            return
        if event.key not in ("ctrl+z", "cmd+z", "super+z"):
            return
        if self._draw_points:
            self._draw_points.pop()
            self._redraw()
            self._say_info(f"Removed the last vertex ({len(self._draw_points)} left).")
        else:
            self._undo_step()

    def _on_key_release(self, event):
        """Space released: Pan off again, if Space switched it on."""
        if event.key in _SPACE_KEYS and self._space_pan and self._navigation() == "PAN":
            self.fig.canvas.toolbar.pan()

    def _in_view(self):
        """Indices of the loaded polygons that reach into the current view: the only ones a
        dragged or placed vertex can reach (before panning or loading again)."""
        loaded = getattr(self, "_visible_set", None)
        if not loaded:
            return []
        (x0, x1), (y0, y1) = sorted(self.ax.get_xlim()), sorted(self.ax.get_ylim())
        idx = np.array(sorted(loaded))
        geoms = np.array(
            [Polygon() if self._entries[i][1] is None else self._entries[i][1] for i in idx],
            dtype=object,
        )
        return list(idx[shapely.intersects(geoms, shapely.box(x0, y0, x1, y1))])

    def _vertex_table(self, exclude=None, indices=None):
        """All vertices of the polygons (``indices``; None: all), holes included: (owner
        index, ring, vertex index, xy array), without the vertices of polygon ``exclude``."""
        owners, rings, vertices, xy = [], [], [], []
        chosen = range(len(self._entries)) if indices is None else indices
        for idx in chosen:
            geom = self._entries[idx][1]
            if idx == exclude or not isinstance(geom, Polygon) or geom.is_empty:
                continue
            for r, coords in enumerate(_rings(geom)):
                owners.append(np.full(len(coords), idx))
                rings.append(np.full(len(coords), r))
                vertices.append(np.arange(len(coords)))
                xy.append(coords)
        if not xy:
            return np.empty(0, int), np.empty(0, int), np.empty(0, int), np.empty((0, 2))
        return tuple(np.concatenate(a) for a in (owners, rings, vertices, xy))

    def _on_snap(self, change):
        self._sync_snap_controls()
        self._say_info(_SNAP_HELP[change["new"]].format(px=self._pick_px))

    def _update_snap_availability(self, visible):
        """Snapping and moving shared vertices off (controls greyed out) while the polygons in
        the loaded area have more than ``snap_max_vertices`` vertices on average."""
        geoms = np.array(
            [g for g in (self._entries[i][1] for i in visible) if isinstance(g, Polygon)],
            dtype=object,
        )
        if len(geoms):
            counts = (
                shapely.get_num_coordinates(geoms) - 1 - shapely.get_num_interior_rings(geoms)
            )  # every ring's closing vertex left out
            self._snap_mean_vertices = float(np.mean(counts))
        else:
            self._snap_mean_vertices = 0.0
        limit = self._snap_max_vertices
        blocked = limit is not None and self._snap_mean_vertices > limit
        if blocked == self._snap_blocked:
            return
        self._snap_blocked = blocked
        for control in (self._snap, self._snap_add_vertex, self._move_shared):
            control.disabled = blocked
        if blocked:
            self._say(html.escape(self._snap_blocked_text()), "warning")

    def _snap_blocked_text(self):
        return (
            "Snapping and moving shared vertices are off here: the polygons in this area have "
            f"{self._snap_mean_vertices:.0f} vertices on average (more than "
            f"{self._snap_max_vertices}). To refine shapes by moving vertices, simplify them "
            "first, eg sst.simplify_polygons(polygons, tolerance_px=2)."
        )

    def _sync_snap_controls(self):
        """The tick box for adding the vertex to the other polygon only with edge snapping."""
        self._snap_add_vertex.layout.display = None if self._snap.value == "edges" else "none"

    def _snap_targets(self, exclude=None, moving=()):
        """What a vertex can snap to (by the snapping chosen; None when off): the vertices of
        the other polygons, and with "edges" their edges as segments. Left out: polygon
        ``exclude`` (the one being edited) and the ``moving`` vertices (owner, vertex, ring)
        moving with it, with the edges that touch them."""
        snap = self._snap.value
        if snap == "off" or self._snap_blocked:
            return None
        owners, rings, vertices, xy = self._vertex_table(exclude=exclude, indices=self._in_view())
        keep = np.ones(len(xy), dtype=bool)
        for o, v, r in moving:  # a few vertices: one comparison over the table each
            keep &= ~((owners == o) & (rings == r) & (vertices == v))
        targets = {"vertices": (owners[keep], rings[keep], vertices[keep], xy[keep])}
        if snap == "edges" and len(xy):
            # segment k of a ring: from vertex k to the next (the last one back to vertex 0)
            nxt = np.arange(len(xy)) + 1
            ring_id = np.stack([owners, rings], axis=1)
            last = np.r_[np.any(ring_id[1:] != ring_id[:-1], axis=1), True]
            first = np.r_[0, np.flatnonzero(last)[:-1] + 1]
            starts = np.repeat(first, np.diff(np.r_[first, len(xy)]))
            nxt[last] = starts[last]
            ok = keep & keep[nxt]
            targets["edges"] = (owners[ok], rings[ok], xy[ok], xy[nxt][ok])
        return targets

    def _snap_point(self, event, targets):
        """(x, y, what) where the vertex snaps to (``what``: {"owner", "kind": "vertex" or
        "edge", and for an edge "ring"}), or None. A vertex within reach wins over an edge."""
        if targets is None or event.xdata is None:
            return None
        hit = self._snap_target(event, targets["vertices"])
        if hit is not None:
            return hit[0], hit[1], {"owner": hit[2], "kind": "vertex"}
        if "edges" not in targets:
            return None
        owners, rings, a, b = targets["edges"]
        if not len(a):
            return None
        (sx0, _), (sx1, _) = self._to_screen([(0, 0), (1, 0)])
        tol = self._pick_px / max(abs(sx1 - sx0), 1e-12)  # in data units (equal aspect)
        px, py = event.xdata, event.ydata
        near = np.flatnonzero(
            (np.minimum(a[:, 0], b[:, 0]) - tol <= px)
            & (np.maximum(a[:, 0], b[:, 0]) + tol >= px)
            & (np.minimum(a[:, 1], b[:, 1]) - tol <= py)
            & (np.maximum(a[:, 1], b[:, 1]) + tol >= py)
        )
        if not len(near):
            return None
        a, b = a[near], b[near]
        ab = b - a
        t = np.clip(((px - a[:, 0]) * ab[:, 0] + (py - a[:, 1]) * ab[:, 1])
                    / np.maximum((ab**2).sum(axis=1), 1e-12), 0, 1)  # fmt: skip
        foot = a + t[:, None] * ab
        d = np.hypot(foot[:, 0] - px, foot[:, 1] - py)
        k = int(np.argmin(d))
        if d[k] > tol:
            return None
        what = {"owner": int(owners[near[k]]), "kind": "edge", "ring": int(rings[near[k]])}
        return float(foot[k, 0]), float(foot[k, 1]), what

    def _add_vertex_on_edge(self, owner, ring, x, y):
        """Add (x, y) as a vertex of polygon ``owner`` (ring ``ring``) on the edge it lies on,
        unless a vertex is there already. True if added."""
        geom = self._entries[owner][1]
        if not isinstance(geom, Polygon):
            return False
        coords = _rings(geom)[ring]
        p = np.array([x, y])
        if np.min(np.hypot(*(coords - p).T)) <= _SHARED_VERTEX_TOL:
            return False
        a, b = coords, np.roll(coords, -1, axis=0)
        ab = b - a
        t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum((ab**2).sum(axis=1), 1e-12), 0, 1)
        d = np.hypot(*(a + t[:, None] * ab - p).T)
        self._insert_vertex(owner, int(np.argmin(d)), x, y, ring)
        return True

    def _snap_target(self, event, table):
        """(x, y, owner) of the vertex in ``table`` nearest to the mouse within the pick
        tolerance (screen pixels), or None."""
        owners, _, _, xy = table
        if not len(xy) or event.xdata is None:
            return None
        (sx0, _), (sx1, _) = self._to_screen([(0, 0), (1, 0)])
        tol = self._pick_px / max(abs(sx1 - sx0), 1e-12)  # in data units (equal aspect)
        near = np.flatnonzero(
            (np.abs(xy[:, 0] - event.xdata) <= tol) & (np.abs(xy[:, 1] - event.ydata) <= tol)
        )
        if not len(near):
            return None
        screen = self._to_screen(xy[near])
        d = np.hypot(screen[:, 0] - event.x, screen[:, 1] - event.y)
        k = int(np.argmin(d))
        if d[k] > self._pick_px:
            return None
        x, y = xy[near[k]]
        return float(x), float(y), int(owners[near[k]])

    def _shared_vertices(self, idx, vertex, ring=0):
        """[(polygon index, vertex index, ring)] of other polygons' vertices at the same
        place (eg a cell drawn in a hole, sharing vertices with the hole)."""
        owners, rings, vertices, xy = self._vertex_table(exclude=idx, indices=self._in_view())
        point = _rings(self._entries[idx][1])[ring][vertex]
        same = np.flatnonzero(np.hypot(*(xy - point).T) <= _SHARED_VERTEX_TOL)
        return [(int(owners[k]), int(vertices[k]), int(rings[k])) for k in same]

    def _update_artists(self, idx):
        """Fast update of one polygon's artists while dragging (full redraw on release)."""
        patches, markers = self._artists.get(idx, ([], None))
        geom = self._entries[idx][1]
        if patches and isinstance(patches[0], PathPatch):  # a polygon with holes
            patches[0].set_path(_polygon_path(geom))
        elif patches:
            patches[0].set_xy(np.asarray(geom.exterior.coords))
        if markers is not None:
            coords = np.concatenate(_rings(geom))
            markers.set_data(coords[:, 0], coords[:, 1])

    def _to_screen(self, coords):
        return self.ax.transData.transform(np.asarray(coords, dtype=float))

    def _nearest_vertex(self, event, candidates):
        """(index, vertex, ring) of the vertex nearest to the click (outline or hole),
        within the tolerance."""
        best, best_d = None, self._pick_px
        click = np.array([event.x, event.y])
        for idx in candidates:
            geom = self._entries[idx][1]
            if not isinstance(geom, Polygon):
                continue
            for ring, coords in enumerate(_rings(geom)):
                d = np.hypot(*(self._to_screen(coords) - click).T)
                v = int(np.argmin(d))
                if d[v] <= best_d:
                    best, best_d = (idx, v, ring), d[v]
        return best

    def _nearest_edge(self, event, idx):
        """(edge, x, y, ring): the edge of polygon ``idx`` (outline or hole) nearest to the
        click and the point on it, if within the tolerance."""
        geom = self._entries[idx][1]
        if not isinstance(geom, Polygon):
            return None
        click = np.array([event.x, event.y])
        best, best_d = None, self._pick_px
        for ring, part in enumerate([geom.exterior, *geom.interiors]):
            world = np.asarray(part.coords)
            screen = self._to_screen(world)
            for k in range(len(screen) - 1):
                a, b = screen[k], screen[k + 1]
                ab = b - a
                t = np.clip(np.dot(click - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
                d = np.hypot(*(a + t * ab - click))
                if d <= best_d:
                    point = world[k] + t * (world[k + 1] - world[k])
                    best, best_d = (k, point[0], point[1], ring), d
        return best

    def _polygons_at(self, x, y):
        """Loaded polygons under (x, y), including those within 1 screen pixel of it (a
        click exactly on an outline can land a rounding error outside the polygon)."""
        point = shapely.Point(x, y)
        (x0, x1), width_px = self.ax.get_xlim(), self.ax.get_window_extent().width
        one_px = abs(x1 - x0) / max(width_px, 1)
        return [
            i
            for i in self._visible_indices()
            if self._entries[i][1] is not None
            and shapely.dwithin(self._entries[i][1], point, one_px)
        ]

    def _toolbar_active(self):
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        return bool(getattr(toolbar, "mode", ""))

    def _on_press(self, event):
        if event.inaxes is not self.ax or self._toolbar_active():
            return
        mode = self._mode.value
        if mode == POINTS:
            self._press_points(event)
            return
        if event.button == 3 and mode == DRAW:  # right click: close the polygon being drawn
            self._finish_new_polygon()
            return
        if event.button != 1:
            return
        x, y = event.xdata, event.ydata

        if mode == DRAW:
            if len(self._draw_points) >= 3:
                first = self._to_screen([self._draw_points[0]])[0]
                if np.hypot(event.x - first[0], event.y - first[1]) <= self._pick_px:
                    self._finish_new_polygon()
                    return
            hit = self._snap_point(event, self._snap_targets())
            if hit is not None:
                x, y, what = hit
                if what["kind"] == "edge" and self._snap_add_vertex.value:
                    # added to the other polygon when the new one is finished (one undo)
                    self._draw_edge_snaps[(x, y)] = (what["owner"], what["ring"])
            self._draw_points.append((x, y))
            self._redraw()
            return

        # Vertices and edges are only ever taken from the active polygon: neighbouring
        # polygons often share vertices, and a click there must not switch polygons.
        active = self._selected
        if active is not None:
            vertex = self._nearest_vertex(event, [active])
            if mode == MOVE and vertex is not None:
                self._drag = self._start_drag(active, vertex[1], moved=False, ring=vertex[2])
                return
            if mode == DELETE and vertex is not None:
                self._push_undo()
                deleted = self._delete_vertex(*vertex)
                if deleted:
                    self._redraw()
                else:
                    self._undo.pop()
                if deleted == "hole":
                    left = len(self._entries[active][1].interiors)
                    self._say_info(
                        f"Hole removed ({left} left)."
                        if left
                        else "Hole removed: the polygon has no holes now (exported as a "
                        "simple polygon)."
                    )
                return
            if mode == ADD:
                if vertex is not None:
                    return  # already a vertex: nothing to add
                edge = self._nearest_edge(event, active)
                if edge is not None:
                    k, px, py, ring = edge
                    self._push_undo()
                    self._insert_vertex(active, k, px, py, ring)
                    self._drag = self._start_drag(active, k + 1, moved=True, ring=ring)
                    self._redraw()
                    return

        # Not on a vertex/edge of the active polygon: a click to change the active polygon.
        self._activate_at(x, y)

    def _start_drag(self, idx, vertex, moved, ring=0):
        """The state of a vertex drag, with what the snapping mode needs."""
        drag = {"index": idx, "vertex": vertex, "ring": ring, "moved": moved, "partners": []}
        if self._move_shared.value and not self._snap_blocked:
            drag["partners"] = self._shared_vertices(idx, vertex, ring)
        # never to its own polygon, nor to the vertices moving with it
        drag["targets"] = self._snap_targets(idx, [(idx, vertex, ring), *drag["partners"]])
        drag["snapped_to"] = None
        # Polygons with holes whose holes keep clear of the outline (and of each other)
        # while dragging: those that are clear now.
        moving = {idx, *(other for other, _, _ in drag["partners"])}
        drag["keep_clear"] = [
            i
            for i in moving
            if self._entries[i][1].interiors
            and _holes_clear(self._entries[i][1], self._hole_gap_px)
        ]
        drag["last"] = tuple(_rings(self._entries[idx][1])[ring][vertex])  # last allowed
        drag["held"] = False
        return drag

    def _dragged(self, drag, x, y):
        """{polygon index: geometry} after moving the dragged vertex (and its partners) to
        (x, y)."""
        moves = [(drag["index"], drag["vertex"], drag["ring"]), *drag["partners"]]
        rings = {}
        for idx, vertex, ring in moves:
            rings.setdefault(idx, _rings(self._entries[idx][1]))[ring][vertex] = (x, y)
        return {idx: _from_rings(r) for idx, r in rings.items()}

    def _allowed_position(self, drag, x, y):
        """(x, y), or the nearest point towards it from the last allowed position where the
        holes stay clear of the outline (at least HOLE_GAP_PX, never touching)."""
        if not drag["keep_clear"]:
            return x, y

        def clear(px, py):
            geoms = self._dragged(drag, px, py)
            return all(_holes_clear(geoms[i], self._hole_gap_px) for i in drag["keep_clear"])

        if clear(x, y):
            return x, y
        (x0, y0), lo, hi = drag["last"], 0.0, 1.0
        for _ in range(12):  # halve the step: the furthest allowed point on the way
            mid = (lo + hi) / 2
            if clear(x0 + mid * (x - x0), y0 + mid * (y - y0)):
                lo = mid
            else:
                hi = mid
        drag["held"] = True
        return x0 + lo * (x - x0), y0 + lo * (y - y0)

    def _activate_at(self, x, y):
        """Make the polygon under (x, y) active.

        Inside the active polygon, where other polygons lie too, the next one becomes active
        (repeated clicks cycle through them); inside the active polygon only, or on empty
        space, nothing changes.
        """
        under = self._polygons_at(x, y)
        if not under or under == [self._selected]:
            return
        if self._selected in under:
            self._selected = under[(under.index(self._selected) + 1) % len(under)]
        else:
            self._selected = under[0]
        self._redraw()

    def _on_motion(self, event):
        if self._drag is None or event.inaxes is not self.ax or event.xdata is None:
            return
        drag = self._drag
        if not drag["moved"]:
            self._push_undo()  # only now: a click without dragging changes nothing
            drag["moved"] = True
        x, y = event.xdata, event.ydata
        if drag.get("kind") == "point":
            k = drag["point"]
            entry = self._points[k]
            self._points[k] = (entry[0], Point(x, y), *entry[2:])
            if self._point_artist is not None and k in self._point_drawn:
                offsets = self._point_artist.get_offsets()
                offsets[self._point_drawn.index(k)] = (x, y)
                self._point_artist.set_offsets(offsets)
            now = time.monotonic()
            if now - self._last_draw > _DRAG_REDRAW_INTERVAL:
                self._last_draw = now
                self.fig.canvas.draw_idle()
            return
        drag["snapped_to"] = None
        hit = self._snap_point(event, drag["targets"])
        if hit is not None:
            x, y, drag["snapped_to"] = hit
        allowed = self._allowed_position(drag, x, y)
        if allowed != (x, y):
            x, y = allowed
            drag["snapped_to"] = None
        drag["last"] = (x, y)
        for idx, geom in self._dragged(drag, x, y).items():  # shared vertices move along
            self._set_geometry(idx, geom)
            self._update_artists(idx)
        now = time.monotonic()
        if now - self._last_draw > _DRAG_REDRAW_INTERVAL:
            self._last_draw = now
            self.fig.canvas.draw_idle()

    def _on_release(self, event):
        if self._drag is None:
            self._maybe_auto_load()  # eg the end of a pan or a zoom box
            return
        drag, self._drag = self._drag, None
        if not drag["moved"]:
            return
        if drag.get("kind") == "point":
            self._redraw()
            self._say_info(f"Moved point '{self._points[drag['point']][0]}'.")
            return
        what = drag["snapped_to"]
        added = (
            what is not None
            and what["kind"] == "edge"
            and self._snap_add_vertex.value
            and self._add_vertex_on_edge(what["owner"], what["ring"], *drag["last"])
        )  # (in the same undo step as the move)
        self._redraw()
        if drag["held"]:
            self._say_info(
                f"Holes keep at least {self._hole_gap_px:g} px from the outline and from each "
                "other: the vertex was held back there.",
                "note",
            )
        elif what is not None:
            name = self._entries[what["owner"]][0]
            if what["kind"] == "vertex":
                self._say_info(f"Vertex snapped to a vertex of '{name}'.")
            elif added:
                self._say_info(f"Vertex snapped onto an edge of '{name}', and added to it there.")
            else:
                self._say_info(f"Vertex snapped onto an edge of '{name}'.")
        elif drag["partners"]:
            names = sorted({str(self._entries[i][0]) for i, _, _ in drag["partners"]})
            self._say_info(f"Moved together with the shared vertex of {', '.join(names)}.")

    def _zoom(self, factor):
        """Zoom around the centre of the view: ``factor`` < 1 in, > 1 out (toolbar buttons
        Zoom in / Zoom out); then load the surroundings if needed (auto_load)."""
        if self.ax is None:
            return
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        self.ax.set_xlim(cx + (x0 - cx) * factor, cx + (x1 - cx) * factor)
        self.ax.set_ylim(cy + (y0 - cy) * factor, cy + (y1 - cy) * factor)  # keeps y direction
        if not self._maybe_auto_load():
            self.fig.canvas.draw_idle()

    def _needs_loading(self):
        """Why the area around the current view should be loaded, or None."""
        if self.ax is None or getattr(self, "_region", None) is None:
            return None
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        sx0, sx1, sy0, sy1 = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        w, h = sx1 - sx0, sy1 - sy0
        rx0, ry0, rx1, ry1 = self._region
        # Sides where the image (or, without one, the plane) goes on beyond the loaded area
        if self._img is not None:
            height, width = self._img.shape[:2]
            ends = (rx0 <= 0, ry0 <= 0, rx1 >= width, ry1 >= height)
        else:
            ends = (False, False, False, False)
        m = _AUTO_LOAD_EDGE
        near = (
            (not ends[0] and sx0 - m * w < rx0)
            or (not ends[1] and sy0 - m * h < ry0)
            or (not ends[2] and sx1 + m * w > rx1)
            or (not ends[3] and sy1 + m * h > ry1)
        )
        if near:
            return "edge"
        if self._bg is not None:
            region, (ex0, ex1, _, _) = self._bg
            bg_px = (ex1 - ex0) / max(region.shape[1], 1)  # image px per background px now
            # ... and after loading the area around this view (as _crop_image reads it)
            span = (1 + 2 * _CONTEXT_FRACTION) * max(w, h)
            new_px = max(1.0, np.ceil(span / self._max_display_px))
            if bg_px > _AUTO_LOAD_COARSER * new_px:
                return "resolution"
        return None

    def _maybe_auto_load(self):
        """Load the area around the view if it is needed (see auto_load)."""
        if self.ax is None or not self._auto_load.value or self._drag is not None:
            return False
        reason = self._needs_loading()
        if reason is None:
            return False
        (x0, x1), (y0, y1) = self.ax.get_xlim(), self.ax.get_ylim()
        self._set_view((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        self._redraw()  # keeps the current zoom, the active polygon and a polygon being drawn
        self._say_info(
            "Loaded the area around the view"
            + (" (sharper background)." if reason == "resolution" else ".")
        )
        return True

    def _on_item_list(self, change):
        if change["new"] is not None and change["new"] != self._item:
            self._load_item(change["new"])

    def _on_mode(self, change):
        if change["new"] is None:  # Pan or Zoom box on: no mode shown, nothing else changes
            return
        if not self._switching_mode:  # chosen by the user (button or key)
            self._draw_points = []
            self._mode_before_nav = change["new"]
            if hasattr(self, "_artists"):
                self._navigation_off()
        self._help.value = _messages_html(
            [(f"<i>{html.escape(_MODE_HELP[change['new']])}</i>", "plain")]
        )
        if hasattr(self, "_artists"):
            self._redraw()

    def _say(self, message, kind="error"):
        """A message (HTML) in the help line, coloured by kind (_messages_html)."""
        self._help.value = _messages_html([(message, kind)])

    def _say_info(self, message, kind="plain"):
        """A message (plain text) in the help line: a result (plain), or a note."""
        self._help.value = _messages_html([(html.escape(message), kind)])

    def _done(self):
        get = html.escape(self._results_text().replace("Get", "Get, in a new cell,", 1))
        for method in (".polygons()", ".points()", ".cells()"):
            get = get.replace(method, f"<code>{method}</code>")
        summary = f"<b>&#10003; Done</b>: {html.escape(self._change_counts_text())}. {get}"
        _finish_widget(self.widget, self.fig, summary, self.switch_to_inline)
        # Free the memory: keep only the polygons (for .polygons() and .changes).
        self.fig = self.ax = self._img = self._bg = None
        self._artists, self._undo = {}, []
        self._reference_tree = self._entries_tree = None


def _fill_palette(colours):
    """The fill palette: a list of colours, a colormap name, or None (POLYGON_FILL_COLORS)."""
    if colours is None:
        return list(POLYGON_FILL_COLORS)
    if isinstance(colours, str):
        cmap = matplotlib.colormaps[colours]  # an error names the valid ones
        listed = getattr(cmap, "colors", None)
        return list(listed) if listed is not None else [cmap(k / 11) for k in range(12)]
    palette = list(colours)
    if not palette:
        raise ValueError("polygon_fill_colors is empty.")
    for c in palette:
        to_rgba(c)  # a clear error for an unknown colour
    return palette


def _colour_neighbours(neighbours, n_colours, previous=None):
    """{node: colour index}: touching nodes (``neighbours``: {node: set of nodes}) get
    different colours. Smallest-last order (at most 6 colours for polygons tiling a plane);
    a node keeps its ``previous`` colour where its neighbours allow it. With too few colours,
    the colour least used among its neighbours."""
    previous = previous or {}
    import heapq

    degree = {v: len(n) for v, n in neighbours.items()}
    heap = [(d, k, v) for k, (v, d) in enumerate(degree.items())]
    heapq.heapify(heap)
    tie = {v: k for k, v in enumerate(degree)}
    remaining, order = set(neighbours), []
    while heap:  # smallest-last: repeatedly take the node with the fewest neighbours left
        d, _, v = heapq.heappop(heap)
        if v not in remaining or d != degree[v]:
            continue  # an outdated entry
        order.append(v)
        remaining.discard(v)
        for u in neighbours[v]:
            if u in remaining:
                degree[u] -= 1
                heapq.heappush(heap, (degree[u], tie[u], u))
    colours = {}
    for v in reversed(order):
        used = [colours[u] for u in neighbours[v] if u in colours]
        if previous.get(v) is not None and previous[v] < n_colours and previous[v] not in used:
            colours[v] = previous[v]
            continue
        free = [c for c in range(n_colours) if c not in used]
        colours[v] = free[0] if free else min(range(n_colours), key=used.count)
    return colours


def _oriented_entry(entry):
    """``entry`` with its polygon oriented: outline counterclockwise, holes clockwise
    (shapely's ``orient``; each part of a MultiPolygon); other values as they are."""
    geom = entry[1]
    if isinstance(geom, Polygon) and not geom.is_empty:
        geom = orient(geom, sign=1.0)
    elif isinstance(geom, MultiPolygon):
        geom = MultiPolygon([orient(part, sign=1.0) for part in geom.geoms])
    return (entry[0], geom, *entry[2:])


def _rings(polygon):
    """The vertices of each ring of a polygon (closing vertex left out), as arrays that can be
    changed: the outline, then the holes."""
    return [np.array(r.coords)[:-1] for r in [polygon.exterior, *polygon.interiors]]


def _from_rings(rings):
    return Polygon(rings[0], holes=list(rings[1:]))


def _holes_clear(polygon, gap=HOLE_GAP_PX):
    """Whether every hole lies inside the outline, at least ``gap`` from it and from the
    other holes."""
    outline = Polygon(polygon.exterior)
    holes = [Polygon(r) for r in polygon.interiors]
    for k, hole in enumerate(holes):
        if not outline.contains(hole) or hole.exterior.distance(outline.exterior) < gap:
            return False
        if any(hole.distance(other) < gap for other in holes[k + 1 :]):
            return False
    return True


def _parts(geom):
    """The polygons of a Polygon or MultiPolygon (other geometry types: none)."""
    if isinstance(geom, Polygon) and not geom.is_empty:
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    if hasattr(geom, "geoms"):  # GeometryCollection, e.g. from an intersection
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
    return []


def _outline_segments(tree, geoms, window, screen, exclude=(), max_polygons=CONTEXT_MAX_POLYGONS):
    """Outlines (lists of xy) of the polygons in ``window``, or only those on ``screen``
    if there are more than ``max_polygons``; none if even the screen holds more."""
    for area in (window, screen):
        hits = [i for i in tree.query(shapely.box(*area)) if i not in exclude]
        if len(hits) <= max_polygons:
            break
    else:
        return []
    return [
        np.asarray(ring.coords)
        for i in hits
        for part in _parts(geoms[i])
        for ring in [part.exterior, *part.interiors]
    ]


def _short(text, n):
    return text if len(text) <= n else text[: n - 1] + "…"
