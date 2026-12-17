"""Images: memory-efficient reading of large TIFFs, and regions for display.

``tifffile.imread`` loads a whole image into memory, which for a full-resolution Visium HD
slide can be several gigabytes. The functions here open an image *lazily*: you get an
array-like object with the image's shape, and only the pixels you slice are read from disk.
JPEG and PNG files (e.g. JPEG crops) are read whole.
"""

from __future__ import annotations

import logging
import math
import warnings
from contextlib import contextmanager

import numpy as np
import tifffile
import zarr

from ._utils import PathLike, as_path, is_path
from .config import CROPS_SUBDIR, project_path

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Image formats
# ----------------------------------------------------------------------


TIF_SUFFIXES = (".tif", ".tiff")

# Formats read whole into memory (no lazy reading): fine for crops, not for whole slides.
PLAIN_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
IMAGE_SUFFIXES = TIF_SUFFIXES + PLAIN_IMAGE_SUFFIXES


# ----------------------------------------------------------------------
# Regions for display
# ----------------------------------------------------------------------


# Throughout the package a bbox is (xmin, ymin, xmax, ymax) in full-resolution
# image pixels, with xmax/ymax exclusive: img[ymin:ymax, xmin:xmax].

# Regions larger than this (longest side, in pixels) are downsampled for display.
# A figure cannot show more detail than this anyway, and it keeps memory use low.
MAX_DISPLAY_PX = 8000


def _crop_image(img, bbox=None, max_px: int | None = MAX_DISPLAY_PX):
    """Read the ``bbox`` region of an image, ready to show with ``imshow``.

    Parameters
    ----------
    img
        Path to a TIFF file, or an image array of shape (H, W) or (H, W, C): a numpy
        array or a lazy array from :func:`spatial_sc_tools.open_image`. Only the
        requested region is read; a file given by path is closed again afterwards. An
        image stored channels first (C, H, W) is read as (H, W, C), with a warning.
    bbox
        (xmin, ymin, xmax, ymax), or None for the whole image. A bbox reaching past the
        image's edges is cut to the image: only the part inside it is read.
    max_px
        If the region's longest side exceeds this, only every n-th pixel is read so that
        it fits. None disables downsampling.

    Returns
    -------
    region : numpy.ndarray
        Empty (no rows or columns) if the bbox lies entirely outside the image.
    extent : list
        [xmin, xmax, ymin, ymax] of the region read (the bbox cut to the image), to pass to
        ``imshow(..., extent=extent)`` so that the image lines up with geometries in
        original-image coordinates.
    """
    if is_path(img):
        axes = _tiff_axes(img)
        with _opened_image(img) as opened:
            return _crop_image(_channels_last(opened, axes), bbox, max_px)
    img = _channels_last(img)  # (C, H, W): read as (H, W, C), with a warning
    height, width = img.shape[0], img.shape[1]
    if bbox is None:
        x_min, y_min, x_max, y_max = 0, 0, width, height
    else:
        # Cut to the image: a negative start would wrap around (numpy), and a region
        # shorter than the bbox would be stretched over it, out of line with the polygons.
        x_min, y_min, x_max, y_max = (int(v) for v in bbox)
        x_min, x_max = min(max(x_min, 0), width), min(max(x_max, 0), width)
        y_min, y_max = min(max(y_min, 0), height), min(max(y_max, 0), height)
    step = 1
    if max_px is not None:
        step = max(1, math.ceil(max(x_max - x_min, y_max - y_min) / max_px))
    region = np.asarray(img[y_min:y_max:step, x_min:x_max:step])
    return region, [x_min, x_max, y_min, y_max]


# Direction of the y axis in plots and widgets: "down" (y grows downwards, as in image files,
# ImageJ and image viewers) or "up" (as in a mathematical plot).
Y_DIRECTIONS = ("down", "up")


def _check_y_direction(y_direction):
    if y_direction not in Y_DIRECTIONS:
        raise ValueError(f"y_direction must be 'down' or 'up', not {y_direction!r}")


def _orient_y(ax, y_direction):
    """Point the y axis down (larger y lower on screen, as in image viewers) or up.

    Only the axis limits change; everything drawn keeps its coordinates.
    """
    _check_y_direction(y_direction)
    low, high = sorted(ax.get_ylim())
    ax.set_ylim((high, low) if y_direction == "down" else (low, high))


# How much of an image's value range is clipped when it is scaled to 8-bit, for display (every
# plot and widget) and in outputs (crops of images that are not 8-bit, composites), unless
# percentiles are given: at each end, 0.05 % of the pixels, at most 100 pixels. Enough for
# stray hot or dead pixels, while a sparse real signal (eg a few nuclei in a large field) stays
# in range, where a fixed percentage would clip it whole.
CLIP_FRACTION = 0.0005
CLIP_MAX_PX = 100
CLIP_RULE = "0.05 % of the pixels at each end, at most 100"


def _clip_count(n_values: int) -> int:
    """How many values are clipped at each end of ``n_values`` (see ``CLIP_FRACTION``)."""
    return min(CLIP_MAX_PX, int(round(CLIP_FRACTION * n_values)))


def _clip_limits(values, percentiles=None) -> tuple[float, float]:
    """(low, high) for scaling ``values`` (the finite ones): by the clip rule (``percentiles``
    None: the ``_clip_count`` darkest and brightest left out), or the two ``percentiles``."""
    values = np.asarray(values).ravel()
    if values.dtype.kind == "f":
        values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0
    if percentiles is not None:
        lo, hi = np.percentile(values, percentiles)
        return float(lo), float(hi)
    k = _clip_count(values.size)
    if k == 0:
        return float(values.min()), float(values.max())
    part = np.partition(values, (k, values.size - 1 - k))
    return float(part[k]), float(part[values.size - 1 - k])


def _display_ready(region):
    """Image region ready for imshow: uint8 as is, other types stretched to 0..1 between the
    limits of the clip rule over the region (``CLIP_RULE``). Values that are not finite (NaN, eg
    in a float image) are left out and shown black."""
    if region.ndim == 3 and region.shape[-1] not in (3, 4):
        region = region[..., 0]  # multichannel: show the first channel
    if region.dtype == np.uint8:
        return region
    region = region.astype(np.float32)
    finite = np.isfinite(region)
    if not finite.any():
        return np.zeros_like(region)
    lo, hi = _clip_limits(region)  # the finite values
    out = np.clip((region - lo) / (hi - lo + 1e-9), 0, 1)
    out[~finite] = 0
    return out


# ----------------------------------------------------------------------
# Reading images lazily
# ----------------------------------------------------------------------


def _can_memmap(path, level: int) -> bool:
    """Check the file exists and the level is valid; True if it can be memory-mapped."""
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path.resolve()}")
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        n_levels = len(series.levels)
        if not 0 <= level < n_levels:
            raise ValueError(f"level must be between 0 and {n_levels - 1} for {path.name}")
        return level == 0 and series.dataoffset is not None


def _is_plain_image(path) -> bool:
    """JPEG or PNG: formats that are read whole (not lazily), e.g. JPEG crops."""
    return as_path(path).suffix.lower() in PLAIN_IMAGE_SUFFIXES


def _read_plain_image(path) -> np.ndarray:
    """Read a JPEG/PNG file into memory, as (H, W) or (H, W, C) uint8."""
    from PIL import Image

    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None  # crops can be large
    try:
        with Image.open(project_path(path)) as im:
            return np.asarray(im)
    finally:
        Image.MAX_IMAGE_PIXELS = limit


def _plain_image_size(path) -> tuple[int, int]:
    """(width, height) of a JPEG/PNG file, from its header (no pixels read)."""
    from PIL import Image

    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None  # crops can be large
    try:
        with Image.open(project_path(path)) as im:
            return im.size
    finally:
        Image.MAX_IMAGE_PIXELS = limit


def open_image(path: PathLike, level: int = 0):
    """Open a TIFF image lazily, without loading it into memory.

    JPEG and PNG files (e.g. JPEG crops from the slicer) are also accepted; they cannot be
    read lazily and are loaded whole.

    Parameters
    ----------
    path
        Path to a .tif/.tiff file (or .jpg/.jpeg/.png). ``"~"`` is expanded; a relative
        path is taken inside the project directory (see :func:`set_project_dir`).
    level
        Pyramid level for multi-resolution TIFFs: 0 is full resolution, higher levels
        are smaller. Ignored for images without a pyramid (only level 0 exists).

    Returns
    -------
    numpy.memmap or zarr.Array
        Behaves like a read-only numpy array for ``.shape``, ``.dtype``, ``.ndim`` and
        slicing. Slicing returns a regular numpy array. Use ``numpy.asarray(img)`` to
        load the whole image, if you really need to.

    Examples
    --------
    >>> img = open_image("slide.tif")
    >>> img.shape
    (60000, 45000, 3)
    >>> region = img[1000:3000, 5000:8000]   # reads only this region from disk
    """
    path = project_path(path)  # relative paths: inside the project directory
    if _is_plain_image(path):
        return _read_plain_image(path)
    if _can_memmap(path, level):
        return tifffile.memmap(path, mode="r")
    # The file stays open while the returned array is in use.
    return zarr.open(tifffile.imread(path, aszarr=True, level=level), mode="r")


@contextmanager
def _opened_image(path, level: int = 0):
    """Like open_image(), but closes the file when the ``with`` block ends."""
    path = project_path(path)  # relative paths: inside the project directory
    if _is_plain_image(path):
        yield _read_plain_image(path)
        return
    if _can_memmap(path, level):
        yield tifffile.memmap(path, mode="r")
        return
    with tifffile.imread(path, aszarr=True, level=level) as store:
        yield zarr.open(store, mode="r")


def read_region(img, bbox) -> np.ndarray:
    """Read one rectangular region of an image into memory, at full resolution.

    Parameters
    ----------
    img
        A path to an image file, or an array (numpy or from :func:`open_image`) of shape
        (H, W) or (H, W, C). An image stored channels first (C, H, W) is read as (H, W, C),
        with a warning (as by the plots).
    bbox
        (xmin, ymin, xmax, ymax) in pixels; xmax and ymax are exclusive. A bbox reaching past
        the image's edges is cut to the image (as in the plots): only the part inside it is
        read, so the region can be smaller than the bbox; entirely outside: an empty region.

    Returns
    -------
    numpy.ndarray
        ``img[ymin:ymax, xmin:xmax]`` of the bbox cut to the image.
    """
    return _crop_image(img, bbox, max_px=None)[0]


def _is_channels_first(shape, axes=None) -> bool:
    """True for (C, H, W) images: RGB stored plane by plane, or several channels (eg a CosMx
    Morphology2D stack). Told by the TIFF's axis letters (``axes``) if known, else by the
    shape: the first axis is the channels if it is the smaller outer axis and at most 16
    (the rule of :func:`make_composite_image`)."""
    if len(shape) != 3:
        return False
    if axes is not None and len(axes) != 3:
        axes = None
    try:
        return _channel_axis_of(shape, axes) == 0
    except ValueError:  # eg a z stack, or no axis of at most 16: not a channel image
        return False


def _image_height_width(shape) -> tuple[int, int]:
    """(height, width) of an image shape, for (H, W), (H, W, C) and (C, H, W) layouts."""
    if len(shape) not in (2, 3):
        raise ValueError(f"Unsupported image shape {shape}; expected 2 or 3 dimensions.")
    if _is_channels_first(shape):
        return shape[1], shape[2]
    return shape[0], shape[1]


def _tiff_axes(path):
    """The axis letters of a TIFF file's first series (eg "CYX", "YXS"), or None."""
    path = project_path(path)
    if path.suffix.lower() not in TIF_SUFFIXES:
        return None
    try:
        with tifffile.TiffFile(path) as tif:
            return tif.series[0].axes
    except Exception:  # not readable here: the shape alone decides
        return None


class _ChannelsLastView:
    """A channels-first (C, H, W) image seen as (H, W, C): ``view[rows, cols]`` reads that
    region of every channel (lazily, if the image is lazy) with the channels last."""

    def __init__(self, array):
        self.array = array
        channels, height, width = array.shape
        self.shape = (height, width, channels)
        self.dtype = array.dtype
        self.ndim = 3

    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        rows, cols, channels = (*key, *[slice(None)] * (3 - len(key)))
        region = np.asarray(self.array[channels, rows, cols])
        # channels by a slice: still the first axis of the region, moved last
        return np.moveaxis(region, 0, -1) if isinstance(channels, slice) else region

    def __array__(self, dtype=None, copy=None):
        whole = np.moveaxis(np.asarray(self.array), 0, -1)
        return whole if dtype is None else whole.astype(dtype)


def _channels_last(img, axes=None):
    """``img``, or, if it is stored channels first (C, H, W), a view of it with the channels
    last (with a warning): the plots, the editor and the exports take (H, W, C) images."""
    if isinstance(img, _ChannelsLastView) or not _is_channels_first(img.shape, axes):
        return img
    channels, height, width = img.shape
    shown = (
        "shown as a colour image"
        if channels in (3, 4)
        else "only the first channel is shown. For a proper view make an RGB composite "
        "first (make_composite_image or choose_channels) and use it as the image"
    )
    warnings.warn(
        f"The image is stored channels first ({channels} x {height} x {width}): read as "
        f"{width} x {height} px with {channels} channels; {shown}.",
        stacklevel=3,
    )
    return _ChannelsLastView(img)


def read_thumbnail(path: PathLike, max_px: int = 2000):
    """Read a small version of a (possibly huge) TIFF image for display.

    Uses the smallest pyramid level that is still at least ``max_px`` on its longest
    side, if the file has a pyramid; then keeps every n-th pixel so the result is at
    most ``max_px``. Only a small amount of memory is used either way.

    Returns
    -------
    thumbnail : numpy.ndarray
        Shape (h, w) or (h, w, C); channels-first images are moved to channels-last.
    full_height, full_width : int
        Size of the full-resolution image, for converting thumbnail coordinates back.
    """
    path = project_path(path)  # relative paths: inside the project directory
    if _is_plain_image(path):
        img = _read_plain_image(path)
        full_h, full_w = img.shape[0], img.shape[1]
        step = max(1, math.ceil(max(full_h, full_w) / max_px))
        return img[::step, ::step], full_h, full_w
    with tifffile.TiffFile(path) as tif:
        level_shapes = [lvl.shape for lvl in tif.series[0].levels]
    full_h, full_w = _image_height_width(level_shapes[0])

    level = 0
    for i, shape in enumerate(level_shapes):  # levels go from largest to smallest
        if max(_image_height_width(shape)) >= max_px:
            level = i

    with _opened_image(path, level=level) as img:
        h, w = _image_height_width(img.shape)
        step = max(1, math.ceil(max(h, w) / max_px))
        if _is_channels_first(img.shape):
            thumb = np.moveaxis(np.asarray(img[:, ::step, ::step]), 0, -1)
        else:
            thumb = np.asarray(img[::step, ::step])
    logger.debug(
        "Thumbnail of %s: level %d, step %d, shape %s", path.name, level, step, thumb.shape
    )
    return thumb, full_h, full_w


# ----------------------------------------------------------------------
# Multi-channel images (eg fluorescence, 16-bit): 8-bit RGB composites
# ----------------------------------------------------------------------


# Default colours of the channels of a composite, in channel order (one channel: grey).
COMPOSITE_COLORS = ["blue", "green", "red", "magenta", "cyan", "yellow", "white"]
# Colour names that mean something else in a composite than in matplotlib: "green" is
# matplotlib's dark green (0, 0.5, 0); in fluorescence it is pure green.
_COMPOSITE_COLOR_NAMES = {"green": "#00ff00"}

# Pixels per channel used to estimate the percentile limits (every n-th pixel).
_PERCENTILE_SAMPLE_PX = 4_000_000

# Rows of the image converted at a time: about this many pixels per block.
_COMPOSITE_BLOCK_PX = 2**24


def _channel_axis_of(shape, axes=None, channel_axis=None):
    """The channel axis of an image shape: None for (H, W), else 0 or 2.

    Uses ``channel_axis`` if given, then the TIFF's axis letters (``axes``, eg "CYX", "YXS",
    "IYX", "QYX": C channels, S samples, I or Q pages of a file without axis information),
    then the shape: the first or last axis, whichever is smaller and has at most 16
    entries.
    """
    ndim = len(shape)
    if ndim == 2:
        if channel_axis is not None:
            raise ValueError(f"The image has one channel (shape {tuple(shape)}).")
        return None
    if ndim != 3:
        raise ValueError(
            f"Unsupported image shape {tuple(shape)} (axes {axes or 'unknown'}): expected "
            "(H, W), (H, W, C) or (C, H, W). Select one plane (eg one z slice) first, eg "
            "with numpy, and pass the array."
        )
    if channel_axis is not None:
        axis = channel_axis % 3
        if axis == 1:
            raise ValueError("channel_axis must be the first (0) or last (-1) axis.")
        return axis
    if axes is not None and len(axes) == 3:
        for letter in "CSIQ":
            if axes.find(letter) in (0, 2):
                return axes.find(letter)
        if any(letter in axes for letter in "ZT"):
            raise ValueError(
                f"The image's axes are {axes} (shape {tuple(shape)}): no channel axis. Pass "
                "channel_axis=0 or -1 to treat the first or last axis as channels."
            )
    first, last = shape[0], shape[2]
    if min(first, last) > 16:
        raise ValueError(
            f"Cannot tell the channel axis of an image of shape {tuple(shape)}: pass "
            "channel_axis=0 (channels first) or -1 (channels last)."
        )
    return 0 if first < last else 2


def _tiff_channel_names(tif, n_channels):
    """Channel names stored in a TIFF (ImageJ labels or OME channel names), else None."""
    names = None
    if tif.is_imagej and tif.imagej_metadata:
        names = tif.imagej_metadata.get("Labels")
    if not names and tif.is_ome and tif.ome_metadata:
        import xml.etree.ElementTree as ET

        try:
            root = ET.fromstring(tif.ome_metadata)
            names = [
                el.get("Name")
                for el in root.iter()
                if el.tag.endswith("}Channel") or el.tag == "Channel"
            ]
        except ET.ParseError:
            names = None
    if names and len(names) == n_channels and all(names):
        return [str(n) for n in names]
    return None


@contextmanager
def _channel_image(img, channel_axis=None, channel_names=None):
    """``with _channel_image(img) as image:`` an image (path or array) seen as channels.

    A file is opened lazily (as by :func:`open_image`) and closed when the block ends; its
    header gives the axis letters and any stored channel names.
    """
    if not is_path(img):
        yield _ChannelImage(img, None, None, None, channel_axis, channel_names)
        return
    path = project_path(img)
    axes = file_names = None
    if path.suffix.lower() in TIF_SUFFIXES:
        with tifffile.TiffFile(path) as tif:  # header only: axes and channel names
            series = tif.series[0]
            axes = series.axes
            axis = _channel_axis_of(series.shape, axes, channel_axis)
            file_names = _tiff_channel_names(tif, 1 if axis is None else series.shape[axis])
    with _opened_image(path) as array:
        yield _ChannelImage(array, path, axes, file_names, channel_axis, channel_names)


class _ChannelImage:
    """An image array seen as channels: plane(c, ...) reads one channel (lazily, if the
    array is lazy). Made by :func:`_channel_image`."""

    def __init__(self, array, source, axes, file_names, channel_axis, channel_names):
        self.array, self.source = array, source
        shape = array.shape
        if not (axes and len(axes) == len(shape)):
            axes = None
        self.axis = _channel_axis_of(shape, axes, channel_axis)
        self.n_channels = 1 if self.axis is None else shape[self.axis]
        rows_cols = [d for i, d in enumerate(shape) if i != self.axis]
        self.height, self.width = rows_cols[0], rows_cols[1]
        self.dtype = array.dtype
        self.shape = tuple(int(d) for d in shape)
        if channel_names is not None:
            if len(channel_names) != self.n_channels:
                raise ValueError(
                    f"{len(channel_names)} channel_names for {self.n_channels} channels."
                )
            self.names = [str(n) for n in channel_names]
        else:
            self.names = file_names or [f"channel {i}" for i in range(self.n_channels)]

    def index(self, channel):
        """Channel number of a channel given by number or name."""
        if isinstance(channel, str):
            if channel not in self.names:
                raise ValueError(f"No channel named {channel!r}; channels: {self.names}.")
            return self.names.index(channel)
        c = int(channel)
        if not -self.n_channels <= c < self.n_channels:
            raise ValueError(f"Channel {c} does not exist ({self.n_channels} channels).")
        return c % self.n_channels

    def plane(self, c, rows=slice(None), cols=slice(None)):
        """One channel (by number) of the region ``rows`` x ``cols``, as a 2D array."""
        if self.axis is None:
            return np.asarray(self.array[rows, cols])
        if self.axis == 0:
            return np.asarray(self.array[c, rows, cols])
        return np.asarray(self.array[rows, cols, c])

    def sample(self, c):
        """Every n-th pixel of a channel (at most about _PERCENTILE_SAMPLE_PX pixels)."""
        step = max(1, math.ceil(math.sqrt(self.height * self.width / _PERCENTILE_SAMPLE_PX)))
        return self.plane(c, slice(None, None, step), slice(None, None, step))


def _percentile_limits(sample, percentiles):
    """(low, high) of a channel: the clip rule (``percentiles`` None) or the percentiles."""
    return _clip_limits(sample, percentiles)


def _composite_block(planes, colors_rgb, limits):
    """8-bit RGB image: each channel scaled to 0..1 between its limits, times its colour,
    added up (as fluorescence composites are), clipped at 1."""
    out = np.zeros((*planes[0].shape, 3), np.float32)
    for plane, rgb, (lo, hi) in zip(planes, colors_rgb, limits, strict=True):
        scaled = (plane.astype(np.float32) - lo) / max(hi - lo, 1e-9)
        np.clip(scaled, 0, 1, out=scaled)
        out += scaled[..., None] * np.asarray(rgb, np.float32)
    np.clip(out, 0, 1, out=out)
    return np.round(out * 255).astype(np.uint8)


def _composite_settings(image, channels, colors, limits, percentiles):
    """Channel numbers, RGB colours and (low, high) limits of a composite."""
    if channels is None:
        channels = list(range(image.n_channels))
    elif isinstance(channels, (int, str, np.integer)):
        channels = [channels]
    channels = [image.index(c) for c in channels]
    if not channels:
        raise ValueError("Choose at least one channel.")
    if len(set(channels)) != len(channels):
        raise ValueError(f"A channel is chosen twice: {channels}.")
    if colors is None:
        if len(channels) == 1:
            colors = ["white"]
        elif len(channels) <= len(COMPOSITE_COLORS):
            colors = COMPOSITE_COLORS[: len(channels)]
        else:
            raise ValueError(
                f"{len(channels)} channels but only {len(COMPOSITE_COLORS)} default colours: "
                "choose channels=[...] or give colors=[...]."
            )
    elif isinstance(colors, str):
        colors = [colors]
    if len(colors) != len(channels):
        raise ValueError(f"{len(colors)} colours for {len(channels)} channels.")
    if limits is None:
        limits = [None] * len(channels)
    if len(limits) != len(channels):
        raise ValueError(f"{len(limits)} limits for {len(channels)} channels.")
    used = []
    for c, lim in zip(channels, limits, strict=True):
        if lim is None:
            lim = _percentile_limits(image.sample(c), percentiles)
        lo, hi = (float(v) for v in lim)
        if hi <= lo:
            raise ValueError(f"Limits of {image.names[c]}: high ({hi}) must exceed low ({lo}).")
        used.append((lo, hi))
    return channels, list(colors), [_composite_rgb(c) for c in colors], used


def _composite_rgb(color):
    """(r, g, b) of a colour, 0..1; "green" is pure green (see _COMPOSITE_COLOR_NAMES)."""
    from matplotlib.colors import to_rgb

    if isinstance(color, str):
        color = _COMPOSITE_COLOR_NAMES.get(color.lower(), color)
    return to_rgb(color)


def _format_limit(v):
    return int(v) if float(v).is_integer() else round(float(v), 4)


def make_composite_image(
    img,
    *,
    channels=None,
    colors=None,
    limits=None,
    percentiles=None,
    channel_axis: int | None = None,
    channel_names=None,
    output_name: PathLike | None = None,
    crops_subdir: PathLike = CROPS_SUBDIR,
):
    """An 8-bit RGB composite of a multi-channel (eg 16-bit fluorescence) image.

    The other functions of the package show images of shape (H, W) or (H, W, 3/4). A
    multi-channel image (eg a CosMx ``Morphology2D`` TIFF: 5 channels, 16-bit, stored
    channels first) is converted here once: each chosen channel is scaled to 0..1 between
    its two limits (below: black, above: full colour), given a colour, and the colours are
    added up, as in a fluorescence microscope's composite view. The result has the same
    pixel grid as the input, so all coordinates (ROIs, polygons, transcripts) stay valid.

    Parameters
    ----------
    img
        Path to an image file (relative: inside the project directory) or an array, of
        shape (H, W), (H, W, C) or (C, H, W), any data type. TIFFs are read lazily, one
        block of rows at a time.
    channels
        Channels to use, by number (0 = first) or by name (see `describe_channels`), in the
        order of `colors`. None (default): all channels.
    colors
        One colour per channel: any matplotlib colour ("blue", "#ff8800", (1, 0.5, 0));
        "green" is pure green (#00ff00), as in microscope software (matplotlib's "green"
        is dark green). None: ``COMPOSITE_COLORS`` in order (blue, green, red, magenta,
        cyan, yellow, white); one channel alone is shown in grey.
    limits
        One (low, high) pair of intensity values per channel, or None for a channel to use the
        default limits. None (default): the default limits for every channel.
    percentiles
        The default limits of each channel: None (default) the clip rule, 0.05 % of its pixels
        left out at each end, at most 100 (the brightest few saturated: stray pixels, while a
        sparse signal, eg a few nuclei, keeps its range); or (low, high) percentiles of its
        intensities, eg (1, 99.5) for a stronger contrast. Estimated on every n-th pixel (about
        4 million pixels per channel).
    channel_axis
        0 (channels first) or -1 (channels last). None (default): from the TIFF's axis
        information, else the smaller of the first and last axes (at most 16 channels).
    channel_names
        Names of all channels of the image, in order (eg from a CosMx
        ``Morphology_ChannelID_Dictionary.txt``). None: names stored in the TIFF (ImageJ
        labels or OME channel names), else "channel 0", "channel 1", ...
    output_name
        File name (.tif/.tiff) to save the composite under, in `crops_subdir`. None
        (default): the composite is returned as an array and not saved.
    crops_subdir
        Folder of the saved file and its manifest record, inside the project directory: the
        folder of images made from an original (as the slicer's crops). Default
        ``"processed microscopy images"`` (``CROPS_SUBDIR``).

    Returns
    -------
    numpy.ndarray or Path
        The composite, shape (H, W, 3), uint8; or, with `output_name`, the saved file's
        path. The file is an RGB TIFF with lossless LZW compression that ImageJ opens
        directly (as the slicer's crops are written), and can be given to any function of
        the package as the image.

    Notes
    -----
    A saved composite gets a record in the crop manifest of its source
    (``<source>_crops_metadata.json`` in `crops_subdir`), as the slicer's crops do: the
    offset of the source (so :func:`find_crop_offset` and ``to_original_coordinates`` find
    it: (0, 0) for an original, the crop's offset for a crop), the source file
    (``file_origin``, ``source_path``) and, under ``"composite"``, how it was made
    (channels with names, colours, limits, the clip rule or percentiles, channel axis, data type and
    shape, package version).

    The output is kept in memory while it is built (H x W x 3 bytes: about 60 MB for a CosMx
    FOV); the input is read block by block, and a file is closed again at the end. The
    limits used are printed, so the same composite can be made again with these limits.
    """
    with _channel_image(img, channel_axis, channel_names) as image:
        return _make_composite(
            image, channels, colors, limits, percentiles, output_name, crops_subdir
        )


def _make_composite(image, channels, colors, limits, percentiles, output_name, crops_subdir):
    from_percentiles = limits is None or any(lim is None for lim in limits)
    channels, colors, rgbs, used = _composite_settings(image, channels, colors, limits, percentiles)
    logger.info(
        "Composite of %s: channels=%s, colors=%s, limits=%s",
        image.source.name if image.source is not None else "array",
        [image.names[c] for c in channels],
        colors,
        [tuple(_format_limit(v) for v in lim) for lim in used],
    )
    out = np.empty((image.height, image.width, 3), np.uint8)
    rows = max(1, _COMPOSITE_BLOCK_PX // max(image.width, 1))
    for y0 in range(0, image.height, rows):
        block = slice(y0, min(y0 + rows, image.height))
        planes = [image.plane(c, block) for c in channels]
        out[block] = _composite_block(planes, rgbs, used)
    if output_name is None:
        return out
    from .crops import (
        COMPOSITE_CROP_MODE,
        _pixel_sample,
        _record_derived_image,
        _write_imagej_tiff,
    )

    path = project_path(as_path(crops_subdir) / output_name)
    if path.suffix.lower() not in TIF_SUFFIXES:
        raise ValueError(f"output_name must end in .tif or .tiff: {output_name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_imagej_tiff(path, out)
    logger.info("Composite saved: %s", path)
    details = {
        "channels": channels,
        "channel_names": [image.names[c] for c in channels],
        "colors": [c if isinstance(c, str) else list(c) for c in colors],
        "limits": [[_format_limit(v) for v in lim] for lim in used],
        "percentiles": list(percentiles) if from_percentiles and percentiles else None,
        "clip": CLIP_RULE if from_percentiles and percentiles is None else None,
        "channel_axis": image.axis,
        "source_dtype": str(image.dtype),
        "source_shape": list(image.shape),
        "made_by": f"spatial_sc_tools {_package_version()} make_composite_image",
    }
    _record_derived_image(
        path, image.source, image.width, image.height, crops_subdir, COMPOSITE_CROP_MODE, details,
        pixel_sample=_pixel_sample(out),
    )  # fmt: skip
    return path


def _package_version():
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("spatial-sc-tools")
    except PackageNotFoundError:
        return "unknown"


def describe_channels(
    img, *, channel_axis: int | None = None, channel_names=None, percentiles=None
):
    """The channels of an image, with their intensity range, to choose a composite.

    Parameters
    ----------
    img, channel_axis, channel_names
        As in `make_composite_image`.
    percentiles
        As in `make_composite_image`: the clip rule (None, default) or two percentiles;
        ``low`` and ``high`` report those limits.

    Returns
    -------
    pandas.DataFrame
        One row per channel: ``channel`` (number), ``name``, ``dtype``, ``min``, ``low``
        and ``high`` (the default limits), ``max``; estimated on every n-th pixel (about 4
        million per channel), so ``min``/``max`` can miss single extreme pixels.
    """
    import pandas as pd

    with _channel_image(img, channel_axis, channel_names) as image:
        return _describe_channels(image, percentiles, pd)


def _describe_channels(image, percentiles, pd):
    rows = []
    for c in range(image.n_channels):
        sample = image.sample(c)
        lo, hi = _percentile_limits(sample, percentiles)
        rows.append(
            {
                "channel": c,
                "name": image.names[c],
                "dtype": str(image.dtype),
                "min": sample.min().item(),
                "low": lo,
                "high": hi,
                "max": sample.max().item(),
            }
        )
    logger.info(
        "%s: %d x %d px, %d channel(s), channel axis %s.",
        image.source.name if image.source is not None else "Array",
        image.width,
        image.height,
        image.n_channels,
        image.axis,
    )
    return pd.DataFrame(rows)
