"""Crops of a slide image: writing them, their manifest, and finding a crop's offset.

Crops (made with ``launch_image_slicer``) and other images derived from an original (eg
composites of multi-channel images, ``make_composite_image``) are saved in the project's
folder of processed images, with a JSON manifest (``<image>_crops_metadata.json``)
recording where each sits in the original image, so that coordinates on it can be moved
back to the full image, and where it came from.
"""

from __future__ import annotations

import json
import logging
import math
import re
import warnings
from datetime import datetime, timezone

import numpy as np
import tifffile
from PIL import Image

from ._utils import PathLike, as_path
from .config import CROPS_SUBDIR, get_project_dir, project_path
from .images import (
    CLIP_RULE,
    IMAGE_SUFFIXES,
    TIF_SUFFIXES,
    _clip_count,
    _is_channels_first,
    _read_plain_image,
    open_image,
)

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Crop names, manifest and offsets
# ----------------------------------------------------------------------


CROP_MANIFEST_GLOB = "*_crops_metadata.json"

# Matches the "(<x> x <y>)" part of names written by _crop_filename(); spaces optional.
_CROP_OFFSET_PATTERN = re.compile(r"\((\d+)\s*x\s*(\d+)\)")


def _crop_filename(stem: str, left: int, top: int, suffix: str) -> str:
    """Name of a cropped image, e.g. ``"slide_cropped (1200 x 3400).tif"``.

    This is the single definition of the naming scheme; _get_coord_offset_from_filename()
    parses the same pattern back.
    """
    return f"{stem}_cropped ({left} x {top}){suffix}"


def _matches_crop_name(image_name: PathLike, filename: str) -> bool:
    """True if a manifest's ``filename`` is the crop ``image_name`` refers to.

    With an image extension (.tif, .jpg, ...) the names must be equal; without one, the
    names are compared without their extension (so "slide_cropped (1 x 2)" finds the .tif
    or the .jpg crop).
    """
    name = as_path(image_name).name
    if name.lower().endswith(IMAGE_SUFFIXES):
        return filename == name
    return as_path(filename).stem == name


def _get_coord_offset_from_filename(filename: PathLike) -> tuple[int, int] | None:
    """Parse the crop offset from a crop file name such as ``"slide_cropped (1200 x 3400).tif"``.

    Returns
    -------
    (x, y), or None if the name contains no ``(<x> x <y>)`` part. If several are present,
    the last one is used.
    """
    matches = _CROP_OFFSET_PATTERN.findall(as_path(filename).name)
    if not matches:
        return None
    x, y = matches[-1]
    return int(x), int(y)


ORIGINAL_CROP_MODE = "original"  # crop_mode of the manifest entry for the original image


def _manifest_records(folders) -> list:
    """All records of the crop manifests in ``folders`` (oldest manifest first)."""
    records = []
    for folder in folders:
        folder = as_path(folder)
        if folder.is_dir():
            for manifest in sorted(folder.glob(CROP_MANIFEST_GLOB)):
                records += json.loads(manifest.read_text())
    return records


def find_crop_offset(image_name: PathLike, crops_subdir: PathLike = CROPS_SUBDIR):
    """Where an image sits in its original image, and how that was found.

    The crop manifests (``*_crops_metadata.json``) in ``crops_subdir`` of the project
    directory are searched. They list the crops and the original image they were cut from,
    so both are found. Only the file name of ``image_name`` is used.

    Returns
    -------
    (offset, source)
        ``source`` is one of:

        * ``"original"``: the image is an original (it has the manifest's original entry, or
          crops were made from it): offset (0, 0);
        * ``"manifest"``: a crop listed in a manifest: its recorded offset;
        * ``"filename"``: not in a manifest, offset read from a ``(<x> x <y>)`` in the name;
        * ``"unknown"``: none of these: offset None.

    Notes
    -----
    If the image file is found (``image_name`` as a path, or the file name in
    ``crops_subdir``), it is compared with its manifest record: its size (from the file's
    header) and a sample of 45 pixels (15 along the top, middle and bottom rows). If they
    differ, a warning says that the image seems to have been altered since it was made, so
    its position data might be wrong. A missing file is not checked.
    """
    offset, source, record = _crop_lookup(image_name, crops_subdir)
    if record is not None:
        _check_image_file(image_name, record, crops_subdir)
    return offset, source


def _crop_lookup(image_name, crops_subdir):
    """(offset, source, record) of :func:`find_crop_offset`; record: the image's own newest
    manifest record, or None."""
    records = _manifest_records([project_path(crops_subdir)])
    record = _newest_record(image_name, records)
    if record is not None:
        if record.get("crop_mode") == ORIGINAL_CROP_MODE:
            return (0, 0), "original", record
        return (record["crop_x"], record["crop_y"]), "manifest", record
    # Crops were made from it: an original. Not when they were placed by the offset in its
    # name (it is a crop in no manifest; see _parent_record): then that offset, below.
    if any(
        _matches_crop_name(image_name, e.get("file_origin", "")) and not e.get("parent_offset_from")
        for e in records
    ):
        return (0, 0), "original", None
    offset = _get_coord_offset_from_filename(image_name)
    if offset is not None:
        return offset, "filename", None
    return None, "unknown", None


def _recorded_size(image_name, crops_subdir):
    """(width, height) of the image as recorded in its manifest record, or None."""
    _, _, record = _crop_lookup(image_name, crops_subdir)
    if record is None or record.get("crop_width") is None:
        return None
    return int(record["crop_width"]), int(record["crop_height"])


# A sample of a saved image's pixels, stored in its manifest record to recognise the image
# later: this many evenly spaced pixels in each of its top, middle and bottom rows.
_SAMPLE_COLUMNS = 15
# Mean difference (grey levels, 0-255) above which a sample counts as another image:
# saving a JPEG crop again changes the sample by 0 (quality 95) to about 2 (quality 75); a
# brightness change of 5 reaches it; a different image usually differs by tens. The check
# recognises another image under a crop's name; it cannot prove that an image is untouched.
_SAMPLE_TOLERANCE = 5

ALTERED_IMAGE_MESSAGE = (
    "It seems the image '{name}' has been altered since it was created ({details}). Please "
    "check alignment with your data: image position data might be wrong."
)


def _sample_positions(height, width):
    """Rows and columns of the pixel sample of an image of this size."""
    rows = sorted({0, height // 2, height - 1})
    columns = np.unique(np.linspace(0, width - 1, _SAMPLE_COLUMNS).round().astype(int))
    return rows, [int(c) for c in columns]


def _sample_values(img, rows, columns):
    """The pixels of ``img`` (array, or lazy array: only these rows are read) at
    ``rows`` x ``columns``."""
    return np.stack([np.asarray(img[r])[columns] for r in rows])


def _pixel_sample(img):
    """``{"rows", "columns", "values"}``: the pixel sample of an image, for its record."""
    rows, columns = _sample_positions(img.shape[0], img.shape[1])
    return {
        "rows": rows,
        "columns": columns,
        "values": _sample_values(img, rows, columns).tolist(),
    }


def _image_file(image_name, record, crops_subdir):
    """The file an image name refers to (a path as given, or the recorded file name in
    ``crops_subdir`` or the project directory), or None if there is none."""
    given = project_path(image_name)
    candidates = [given] if given.suffix.lower() in IMAGE_SUFFIXES else []
    candidates += [
        project_path(crops_subdir, record["filename"]),
        given.parent / record["filename"],
        project_path(record["filename"]),
    ]
    return next((p for p in candidates if p.is_file()), None)


def _check_image_file(image_name, record, crops_subdir):
    """Warn if an image file differs from its manifest record: its size (header only) or its
    pixel sample. Nothing happens if the file is not found."""
    from .images import _image_height_width, _is_plain_image, _opened_image, _plain_image_size

    path = _image_file(image_name, record, crops_subdir)
    if path is None or record.get("crop_width") is None:
        return
    try:
        if _is_plain_image(path):
            width, height = _plain_image_size(path)
        else:
            with tifffile.TiffFile(path) as tif:
                height, width = _image_height_width(tif.series[0].shape)
    except Exception:  # not readable as an image: nothing to compare
        return
    details = None
    recorded = (int(record["crop_width"]), int(record["crop_height"]))
    if (width, height) != recorded:
        details = f"{recorded[0]} x {recorded[1]} px recorded, {width} x {height} px found"
    elif record.get("pixel_sample"):
        sample = record["pixel_sample"]
        with _opened_image(path) as img:
            found = _sample_values(img, sample["rows"], sample["columns"]).astype(float)
        expected = np.asarray(sample["values"], dtype=float)
        if found.shape == expected.shape:  # else other channels (eg made grey): not compared
            difference = float(np.abs(found - expected).mean())
            if difference > _SAMPLE_TOLERANCE:
                details = (
                    f"its pixels differ from those recorded by {difference:.0f} grey levels "
                    "on average"
                )
    if details is not None:
        warnings.warn(ALTERED_IMAGE_MESSAGE.format(name=path.name, details=details), stacklevel=4)


def _newest_record(image_name, records):
    """The newest manifest record of ``image_name`` (records in manifest order), or None."""
    record = None
    for entry in records:
        if _matches_crop_name(image_name, entry["filename"]):
            record = entry  # the newest record wins
    return record


def _parent_record(image_name, crops_subdir, image_folder=None):
    """The manifest record of ``image_name`` if it was made from an original image (a crop,
    or a composite), with the original's name: then crops of it are crops of that original.
    None for an original image, or an image not listed in a manifest.

    Looked for in the manifests in ``crops_subdir``, then in those in ``image_folder`` (the
    folder of the image file, if another one); a record found there has ``"found_in"`` (that
    folder) added. Not found, but the name has a ``(<x> x <y>)`` offset: a stand-in record
    with that offset, the image itself as ``file_origin`` and ``"offset_from": "file name"``.
    """
    crops_folder = project_path(crops_subdir)
    folders = [crops_folder]
    if image_folder is not None and project_path(image_folder).resolve() != crops_folder.resolve():
        folders.append(project_path(image_folder))
    for folder in folders:
        record = _newest_record(image_name, _manifest_records([folder]))
        if record is None:
            continue
        if record.get("crop_mode") == ORIGINAL_CROP_MODE:
            return None
        if not record.get("file_origin"):  # eg a composite of an array: no original to refer to
            return None
        if folder is not crops_folder:
            record = {**record, "found_in": str(folder)}
        return record
    offset = _get_coord_offset_from_filename(image_name)
    if offset is None:
        return None  # an original image (or one of unknown origin): its crops start at (0, 0)
    return {
        "filename": as_path(image_name).name,
        "file_origin": as_path(image_name).name,
        "crop_x": offset[0],
        "crop_y": offset[1],
        "offset_from": "file name",
    }


def _name_base(record, records, _depth=0):
    """The image whose name crops of ``record``'s image are named after: the nearest image the
    crop shows the pixels of. A crop (of a crop, ...) of an original: the original; a
    composite, or a crop of one: the composite (another image on the same pixel grid; named
    after the original, its crops would take the names of the original's own crops). A link
    of the chain not found in ``records``: its own name."""
    if record.get("crop_mode") == COMPOSITE_CROP_MODE:
        return record["filename"]
    if record.get("parent") and _depth < 50:
        parent = _newest_record(record["parent"], records)
        if parent is None:
            return record["parent"]
        return _name_base(parent, records, _depth + 1)
    return record.get("file_origin") or record["filename"]


def _shown_folder(folder) -> str:
    """A folder for a message: relative to the project directory when inside it (eg
    "my crops/"), else as it is; in quotes, to set it apart from the text."""
    folder = as_path(folder)
    try:
        shown = folder.resolve().relative_to(get_project_dir().resolve()).as_posix()
    except ValueError:
        shown = folder.as_posix()
    return "the project folder" if shown == "." else f"\u201c{shown}/\u201d"


def _parent_warning(base_name, parent, crops_subdir):
    """The warning about an image cut that is a crop found outside ``crops_subdir``, or a
    crop whose offset is known only from its file name (see :func:`_parent_record`); None
    otherwise."""
    name = as_path(base_name).name
    if parent.get("offset_from") == "file name":
        return (
            f"The loaded image ({name}) has an offset in its name, ({parent['crop_x']}, "
            f"{parent['crop_y']}), but no record in a crop manifest (looked in "
            f"{_shown_folder(project_path(crops_subdir))} and in the image's own folder). Its "
            "crops are recorded at their position in the original image using the offset from "
            "the name: please check that the name is right. If its manifest is in another "
            "folder, pass that folder as crops_subdir."
        )
    if parent.get("found_in"):
        return (
            f"The loaded image ({name}) is recorded in the crop manifest in "
            f"{_shown_folder(parent['found_in'])}, not in the defined crops_subdir "
            f"{_shown_folder(project_path(crops_subdir))}. Crops and manifests are in two "
            "folders. The new crops will get offset positions based on that record and "
            "recorded as requested in the crops_subdir. This is not optimal. Keeping all crops "
            "of an image in one folder avoids mix-ups."
        )
    return None


def _warn_about_parent(base_name, parent, crops_subdir):
    """Warn as :func:`_parent_warning` says, if it says anything."""
    message = _parent_warning(base_name, parent, crops_subdir)
    if message:
        warnings.warn(message, stacklevel=3)


def _get_crop_offset(
    image_name: PathLike, crops_subdir: PathLike = CROPS_SUBDIR
) -> tuple[int, int]:
    """Find where an image sits in the original image (see :func:`find_crop_offset`).

    An original image gets (0, 0) and a crop listed in a manifest its recorded offset. Not
    listed: the ``(<x> x <y>)`` in the file name is used, else (0, 0) (assumed original),
    each with a warning.

    Returns
    -------
    (x_offset, y_offset) in original-image pixels.
    """
    offset, source = find_crop_offset(image_name, crops_subdir)
    if source in ("original", "manifest"):
        return offset
    reason = (
        f"'{as_path(image_name).name}' is not listed in a crop manifest in "
        f"{project_path(crops_subdir)}."
    )
    if source == "filename":
        warnings.warn(
            f"{reason} Using the offset {offset} from the file name instead.", stacklevel=2
        )
        return offset
    warnings.warn(
        f"{reason} The file name has no '(<x> x <y>)' offset either. "
        "Assuming this is the original, uncropped image: offset set to (0, 0).",
        stacklevel=2,
    )
    return 0, 0


# ----------------------------------------------------------------------
# Writing crops
# ----------------------------------------------------------------------


def _to_uint8_if_needed(arr: np.ndarray, value_range=None) -> np.ndarray:
    """Stretch a non-uint8 array to 0..255 and convert to uint8: ``value_range`` (low, high)
    maps to 0..255, values outside are clipped; None: the array's own min..max."""
    if arr.dtype == np.uint8:
        return arr
    arr = arr.astype(np.float32)
    amin, amax = (np.min(arr), np.max(arr)) if value_range is None else value_range
    if amax > amin:  # in place (same steps as 255 * (arr - amin) / (amax - amin)): one copy
        arr -= amin
        arr *= 255
        arr /= amax - amin
        return np.clip(arr, 0, 255, out=arr).astype(np.uint8)
    return np.zeros_like(arr, dtype=np.uint8)


# Converting crops of images that are not 8-bit (eg 16-bit fluorescence) to 8-bit:
INTENSITY_SCALINGS = ("global", "local")  # one range for the whole image / each crop its own
# The values mapped to 0 and 255: by default the clip rule of images.py (CLIP_RULE: 0.05 % of
# the pixels at each end, at most 100), so a few very bright (or dark) pixels do not squeeze
# the contrast of everything else; or two percentiles given ((0, 100): the plain min..max).
DEFAULT_INTENSITY_PERCENTILES = None
# Rows read at a time for the whole image's range (bytes): little memory for any image size.
_RANGE_STRIP_BYTES = 16 * 2**20
_FLOAT_BINS = 65536  # histogram bins for images that are not 8/16-bit integers


def _check_percentiles(percentiles):
    if percentiles is None:  # the clip rule
        return
    low, high = percentiles
    if not 0 <= low < high <= 100:
        raise ValueError(
            f"percentiles must be (low, high) with 0 <= low < high <= 100, not {percentiles}"
        )


def _percentile_range(strips, dtype, percentiles) -> tuple[float, float]:
    """The (low, high) limits of all values in ``strips()`` (a function returning the pieces
    of an image, eg strips of rows): by the clip rule (``percentiles`` None: the
    ``_clip_count`` lowest and highest values left out), or two percentiles. From a histogram
    built piece by piece: one piece in memory at a time. Exact for 8/16-bit integers; others
    are binned between min and max (``_FLOAT_BINS`` bins, read twice)."""
    dtype = np.dtype(dtype)
    if dtype.kind in "ui" and dtype.itemsize <= 2:
        offset = int(np.iinfo(dtype).min)
        counts = np.zeros(int(np.iinfo(dtype).max) - offset + 1, np.int64)
        for piece in strips():
            values = np.asarray(piece).ravel()
            counts += np.bincount(values.astype(np.int64) - offset if offset else values,
                                  minlength=counts.size)  # fmt: skip
        lows = highs = np.arange(counts.size, dtype=np.float64) + offset
    else:
        low, high = np.inf, -np.inf
        for piece in strips():
            piece = np.asarray(piece)
            low, high = min(low, float(np.nanmin(piece))), max(high, float(np.nanmax(piece)))
        if not high > low:
            return low, high
        edges = np.linspace(low, high, _FLOAT_BINS + 1)
        counts = np.zeros(_FLOAT_BINS, np.int64)
        for piece in strips():
            counts += np.histogram(np.asarray(piece), bins=edges)[0]
        lows, highs = edges[:-1], edges[1:]
    cumulative = np.cumsum(counts)
    total = int(cumulative[-1])
    if total == 0:
        return 0.0, 0.0

    def at_rank(rank):  # the value of the rank-th value in increasing order (1 = lowest)
        return int(np.searchsorted(cumulative, max(1, rank)))

    if percentiles is None:  # the clip rule: k values left out at each end
        k = _clip_count(total)
        return float(lows[at_rank(k + 1)]), float(highs[at_rank(total - k)])
    low_rank, high_rank = (math.ceil(q / 100 * total) for q in percentiles)
    return float(lows[at_rank(low_rank)]), float(highs[at_rank(high_rank)])


def _image_range(img, percentiles=DEFAULT_INTENSITY_PERCENTILES) -> tuple[float, float]:
    """(low, high) limits of a whole image (lazy array from :func:`open_image`; the clip rule,
    or percentiles), read in strips of rows: one strip in memory at a time, the file read once."""
    row_bytes = max(1, int(np.prod(img.shape[1:])) * np.dtype(img.dtype).itemsize)
    step = max(1, _RANGE_STRIP_BYTES // row_bytes)

    def strips():
        for top in range(0, img.shape[0], step):
            yield img[top : top + step]

    return _percentile_range(strips, img.dtype, percentiles)


def _edges_by_subdiv(total: int, parts: int) -> list[int]:
    """Split 0..total into ``parts`` near-equal intervals; return the edges."""
    base, rem = divmod(total, parts)
    sizes = [base + 1 if i < rem else base for i in range(parts)]
    edges = [0]
    for s in sizes:
        edges.append(edges[-1] + s)
    edges[-1] = total
    return edges


def _make_bboxes(W, H, *, nx=None, ny=None, tile_w=None, tile_h=None):
    """Grid of (top, bottom, left, right) boxes covering a W x H image, without gaps.

    Pass either ``nx, ny`` (number of parts) or ``tile_w, tile_h`` (tile size in pixels).
    """
    if nx is not None and ny is not None:
        xs = _edges_by_subdiv(W, nx)
        ys = _edges_by_subdiv(H, ny)
        return [
            (ys[j], ys[j + 1], xs[i], xs[i + 1])
            for j in range(len(ys) - 1)
            for i in range(len(xs) - 1)
        ]
    if tile_w is not None and tile_h is not None:
        boxes = []
        y = 0
        while y < H:
            bottom = min(H, y + tile_h)
            x = 0
            while x < W:
                right = min(W, x + tile_w)
                boxes.append((y, bottom, x, right))
                x = right
            y = bottom
        return boxes
    raise ValueError("Pass either (nx, ny) or (tile_w, tile_h).")


# Classic TIFF files cannot exceed 4 GB; larger crops need BigTIFF, which ImageJ only opens
# through Bio-Formats.
_CLASSIC_TIFF_LIMIT = 2**32 - 2**25


def _write_imagej_tiff(path, data, channels_first=False):
    """Write an image the way ImageJ's own TIFF reader opens it directly, its layout stated.

    ``data``: (H, W) greyscale, or (H, W, C). Lossless LZW compression, no tiles.

    * Greyscale, and colour (3 or 4 channels): one page, RGB with the samples stored
      together. JPEG compression is lossy, and ImageJ cannot decode it itself:
      it passes such files to Bio-Formats, which asks for import options and may open the
      colour channels as a 3-slice stack.
    * Other numbers of channels (eg 2 or 5), or ``channels_first=True`` (an image that was
      stored channels first, kept so): channels first, as an ImageJ hyperstack with the axes
      "CYX" stated, so ImageJ opens it as one image with C channels and every reader knows
      the layout. Types ImageJ cannot store (other than 8/16-bit integers and
      32-bit floats) get the axes in a plain TIFF description instead.
    """
    colour = data.ndim == 3 and data.shape[-1] in (3, 4) and not channels_first
    bigtiff = data.nbytes > _CLASSIC_TIFF_LIMIT
    if bigtiff:
        logger.warning(
            "Crop %s is larger than 4 GB and is saved as BigTIFF: ImageJ opens it only via "
            "Bio-Formats. Choose a smaller crop to avoid this.",
            path.name,
        )
    if data.ndim == 3 and not colour:  # several channels: channels first, axes stated
        stack = np.ascontiguousarray(np.moveaxis(data, -1, 0))
        imagej = not bigtiff and stack.dtype in (np.uint8, np.uint16, np.float32)
        tifffile.imwrite(
            path, stack, photometric="minisblack", compression="lzw", bigtiff=bigtiff,
            imagej=imagej, metadata={"axes": "CYX"},
        )  # fmt: skip
        return
    tifffile.imwrite(
        path,
        data,
        photometric="rgb" if colour else "minisblack",
        planarconfig="contig" if colour else None,
        compression="lzw",
        metadata=None,  # no tifffile JSON description
        bigtiff=bigtiff,
    )


# JPEG files cannot be wider or taller than this.
_JPEG_MAX_SIDE = 65_500
CROP_FORMATS = ("tiff", "jpeg")


def _write_jpeg(path, data, quality):
    """Write an 8-bit image as a plain JPEG file (opened directly by ImageJ)."""

    if max(data.shape[:2]) > _JPEG_MAX_SIDE:
        raise ValueError(
            f"JPEG images cannot be larger than {_JPEG_MAX_SIDE} px on a side "
            f"(crop is {data.shape[1]} x {data.shape[0]}); save it as TIFF or crop smaller."
        )
    if data.ndim == 3 and data.shape[-1] == 4:
        data = data[..., :3]  # JPEG has no transparency
    # 4:4:4 (no chroma subsampling): colour edges stay sharp for tracing ROIs.
    Image.fromarray(data).save(path, format="JPEG", quality=quality, subsampling=0)


def _overwrite_history(old, new) -> dict:
    """``{"overwritten": [...]}`` for a crop that replaces a file of a different size.

    Crop file names encode only the position, so a crop with the same corner but another
    size overwrites the earlier file. That is reported in a warning (with what is needed to
    recreate the lost crop) and documented in the manifest: the new record lists every
    overwritten version (date and dimensions), oldest first.
    """
    if old is None or old.get("file_origin") != new["file_origin"]:
        return {}
    history = list(old.get("overwritten", []))
    if (old.get("crop_width"), old.get("crop_height")) == (new["crop_width"], new["crop_height"]):
        return {"overwritten": history} if history else {}  # same crop again: nothing lost
    lost = {
        "date": old.get("date"),
        "crop_x": old.get("crop_x"),
        "crop_y": old.get("crop_y"),
        "crop_width": old.get("crop_width"),
        "crop_height": old.get("crop_height"),
    }
    warnings.warn(
        f"'{new['filename']}' overwrote an earlier crop of {new['file_origin']} with the same "
        f"corner but another size: {lost['crop_width']} x {lost['crop_height']} px at "
        f"x={lost['crop_x']}, y={lost['crop_y']} (saved {lost['date']}); the new one is "
        f"{new['crop_width']} x {new['crop_height']} px. To recreate the earlier crop, crop "
        "that box again and save it under another name. Recorded under 'overwritten' in the "
        "crop manifest.",
        stacklevel=3,
    )
    return {"overwritten": [*history, lost]}


def _save_crops(
    img,
    boxes,
    crops_subdir: PathLike,
    base_name: str,
    crop_mode: str,
    manifest_mode: str = "append",
    file_format: str = "tiff",
    jpeg_quality: int = 95,
    intensity_scaling: str = "global",
    intensity_percentiles=DEFAULT_INTENSITY_PERCENTILES,
    value_range=None,
    image_folder=None,
):
    """Write each (top, bottom, left, right) box of ``img`` as an image ImageJ opens directly.

    ``file_format="tiff"``: lossless LZW TIFF (default); ``"jpeg"``: a plain .jpg file, much
    smaller but lossy (``jpeg_quality`` 1-100).

    Images that are not 8-bit (eg 16-bit fluorescence) are converted to 8-bit: a low and a
    high value become 0 and 255, values outside are clipped. They are set by the clip rule
    (``intensity_percentiles=None``, default: 0.05 % of the pixels at each end, at most 100)
    or by two percentiles (``intensity_percentiles=(low, high)``; (0, 100): the min..max).
    ``intensity_scaling="global"`` (default): over the whole image, so all crops share one
    contrast (read strip by strip: little memory, one pass over the file; or ``value_range``
    if already known); ``"local"``: over each crop. The range used, and the rule or the
    percentiles, are recorded per crop in the manifest. 8-bit images are saved as they are.

    Crops go into ``crops_subdir`` of the project directory, together with a JSON
    manifest recording each crop's position. Only one crop at a time is read into memory.

    If ``base_name`` is itself a crop (or a composite) listed in a manifest, its crops are
    crops of the original image: positions (``crop_x``, ``crop_y``, and the ``(<x> x <y>)``
    in the file name) are in the original, they are recorded in the original's manifest with
    ``file_origin`` the original, and ``parent``, ``parent_x``, ``parent_y`` give the image
    cut and the position in it. The image cut gets no "original" entry. They are named like
    the original's own crops, ``<original>_cropped (<x> x <y>)``, after the nearest image whose
    pixels they show: the original for a crop (of a crop, ...) of it, a composite for a crop
    of a composite (another image on the same grid). A crop with the corner of an earlier one
    replaces it, as any crop with the same name (see ``_overwrite_history``).

    The record of ``base_name`` is looked for in the manifests in ``crops_subdir``, then in
    ``image_folder`` (the folder of the image file; a warning says that crops and manifests
    are then in two folders). Not found, but the name has a ``(<x> x <y>)`` offset: the offset
    from the name is used (with a warning), the crops are recorded at their position in the
    original with ``parent_offset_from: "file name"``, ``file_origin`` is the image cut (the
    original's name is not known) and the image cut gets no "original" entry; the crops are
    named after the image cut, ``<image cut>_cropped (<x> x <y>)`` (x, y in the original).

    Each record also holds a sample of the crop's pixels as saved (``pixel_sample``: 15
    evenly spaced pixels in its top, middle and bottom rows), so that a different file under
    the crop's name is recognised later (see :func:`find_crop_offset`).

    Returns
    -------
    (list of saved paths, manifest path)
    """
    if file_format not in CROP_FORMATS:
        raise ValueError(f"file_format must be one of {CROP_FORMATS}, not {file_format!r}")
    stem, suffix = as_path(base_name).stem, as_path(base_name).suffix
    if file_format == "jpeg":
        suffix = ".jpg"
    elif suffix.lower() not in TIF_SUFFIXES:
        suffix = ".tif"
    timestamp = datetime.now(timezone.utc).isoformat()

    # A crop of a crop (or of a composite): its position in the original image is the
    # parent's offset plus the box, and it is recorded with the original's crops.
    parent = _parent_record(base_name, crops_subdir, image_folder)
    if parent is None:
        origin, x0, y0 = base_name, 0, 0
    else:
        _warn_about_parent(base_name, parent, crops_subdir)
        origin, x0, y0 = parent["file_origin"], int(parent["crop_x"]), int(parent["crop_y"])
        logger.info(
            "%s is a crop of %s at (%d, %d): its crops are recorded in %s's coordinates.",
            base_name, origin, x0, y0, origin,
        )  # fmt: skip
        if not parent.get("offset_from"):  # its original is known: named like a direct crop
            folders = [project_path(crops_subdir)]
            if parent.get("found_in"):
                folders.append(as_path(parent["found_in"]))
            stem = as_path(_name_base(parent, _manifest_records(folders))).stem

    crops_dir = project_path(crops_subdir)
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = crops_dir / f"{as_path(origin).stem}_crops_metadata.json"
    old_records = (
        json.loads(manifest_path.read_text())
        if manifest_mode == "append" and manifest_path.exists()
        else []
    )
    previous = {r["filename"]: r for r in old_records}  # the newest record per file

    if intensity_scaling not in INTENSITY_SCALINGS:
        raise ValueError(
            f"intensity_scaling must be one of {INTENSITY_SCALINGS}, not {intensity_scaling!r}"
        )
    _check_percentiles(intensity_percentiles)
    converted = np.dtype(img.dtype) != np.uint8
    if converted and intensity_scaling == "global" and value_range is None:
        value_range = _image_range(img, intensity_percentiles)  # one range for all crops
    saved = []
    records = []
    for top, bottom, left, right in boxes:
        cropped = np.asarray(img[top:bottom, left:right])
        out_name = _crop_filename(stem, left + x0, top + y0, suffix)  # position in the original
        out_path = crops_dir / out_name
        crop_range = None
        if converted:
            crop_range = (
                value_range
                if intensity_scaling == "global"
                else _image_range(cropped, intensity_percentiles)  # strips: little memory
            )
        cropped = _to_uint8_if_needed(cropped, crop_range)
        # A sample of the pixels as saved, to recognise the file later (JPEG: read back,
        # as compression changes the pixels a little)
        if file_format == "jpeg":
            _write_jpeg(out_path, cropped, jpeg_quality)
            sample = _pixel_sample(_read_plain_image(out_path))
        else:
            _write_imagej_tiff(out_path, cropped)
            sample = _pixel_sample(cropped)
        del cropped
        saved.append(out_path)
        record = {
            "date": timestamp,
            "filename": out_name,
            "file_origin": origin,
            "crop_x": left + x0,
            "crop_y": top + y0,
            "crop_width": right - left,
            "crop_height": bottom - top,
            "crop_mode": crop_mode,
        }
        if parent is not None:  # the image it was cut from, and where in it
            record.update(parent=base_name, parent_x=left, parent_y=top)
            if parent.get("offset_from"):  # the image cut is in no manifest
                record["parent_offset_from"] = parent["offset_from"]
        if converted:  # original value = low + pixel / 255 * (high - low), within the range
            record["intensity_scaling"] = intensity_scaling
            if intensity_percentiles is None:
                record["intensity_clip"] = CLIP_RULE
            else:
                record["intensity_percentiles"] = list(intensity_percentiles)
            record["intensity_range"] = [float(crop_range[0]), float(crop_range[1])]
        record["pixel_sample"] = sample
        record.update(_overwrite_history(previous.get(out_name), record))
        records.append(record)

    # An entry for the original image itself (offset 0, 0), so it is found too. Not for a
    # crop of a crop: the image cropped is not an original (its own record stays).
    height, width = img.shape[0], img.shape[1]
    if parent is None:
        records.insert(
            0,
            {
                "date": timestamp,
                "filename": base_name,
                "file_origin": base_name,
                "crop_x": 0,
                "crop_y": 0,
                "crop_width": width,
                "crop_height": height,
                "crop_mode": ORIGINAL_CROP_MODE,
            },
        )

    # Files saved again are overwritten: replace their old records too.
    new_names = {r["filename"] for r in records}
    records = [r for r in old_records if r["filename"] not in new_names] + records
    manifest_path.write_text(json.dumps(records, indent=2))

    return saved, manifest_path


# crop_mode of a manifest record for an image derived from a whole image (same pixel grid),
# eg a composite of a multi-channel image (make_composite_image).
COMPOSITE_CROP_MODE = "composite"


def _record_derived_image(
    out_path, source, width, height, crops_subdir, crop_mode, details, pixel_sample=None
):
    """Add a manifest record for an image derived from ``source`` on the same pixel grid.

    The record (in ``<source stem>_crops_metadata.json`` in ``crops_subdir``) gives the
    derived image the offset of its source (a crop's offset, or (0, 0) for an original), so
    :func:`find_crop_offset` finds it, and traces it back: ``file_origin`` (source file
    name), ``source_path``, ``crop_mode`` and ``details`` (stored under ``crop_mode``, eg the
    channels of a composite), and ``pixel_sample`` (see :func:`_pixel_sample`). A source not
    listed anywhere is taken as an original and gets the manifest's original entry, as the
    slicer gives it. ``source=None`` (an array): no source to trace, offset (0, 0).
    """
    folder = project_path(crops_subdir)
    folder.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    records_to_add = []
    if source is None:
        base_name, source_path, offset = None, None, (0, 0)
        stem = as_path(out_path).stem
    else:
        source = as_path(source)
        base_name, stem = source.name, source.stem
        try:
            source_path = str(source.relative_to(project_path("")))
        except ValueError:
            source_path = str(source)
        offset, how = find_crop_offset(base_name, crops_subdir)
        if offset is None:  # not listed and no offset in the name: an original image
            offset = (0, 0)
            records_to_add.append(
                {
                    "date": timestamp,
                    "filename": base_name,
                    "file_origin": base_name,
                    "crop_x": 0,
                    "crop_y": 0,
                    "crop_width": width,
                    "crop_height": height,
                    "crop_mode": ORIGINAL_CROP_MODE,
                }
            )
    manifest_path = folder / f"{stem}_crops_metadata.json"
    old_records = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    name = as_path(out_path).name
    previous = [r for r in old_records if r["filename"] == name]
    record = {
        "date": timestamp,
        "filename": name,
        "file_origin": base_name,
        "source_path": source_path,
        "crop_x": int(offset[0]),
        "crop_y": int(offset[1]),
        "crop_width": int(width),
        "crop_height": int(height),
        "crop_mode": crop_mode,
        crop_mode: details,
    }
    if pixel_sample is not None:
        record["pixel_sample"] = pixel_sample
    record.update(_overwrite_history(previous[-1] if previous else None, record))
    records_to_add.append(record)
    new_names = {r["filename"] for r in records_to_add}
    records = [r for r in old_records if r["filename"] not in new_names] + records_to_add
    manifest_path.write_text(json.dumps(records, indent=2))
    logger.info(
        "Recorded in %s: %s, from %s, offset %s.",
        manifest_path.name,
        name,
        base_name or "an array",
        tuple(record[k] for k in ("crop_x", "crop_y")),
    )
    return manifest_path


_CROP_TABLE_COLUMNS = [
    "filename", "crop_x", "crop_y", "crop_width", "crop_height", "crop_mode", "date",
]  # fmt: skip
_ORPHAN_TABLE_COLUMNS = [
    "filename", "parent", "crop_x", "crop_y", "crop_width", "crop_height", "reason", "date",
    "file_exists",
]  # fmt: skip
DELETE_MODES = ("both", "file", "record")
# Not crops: the manifest entry of an original, and composites (they cover a whole image)
_NOT_CROP_MODES = (ORIGINAL_CROP_MODE, COMPOSITE_CROP_MODE)


def _orphan_reason(record, derived_names):
    """Why a crop record is an orphan (its original is not known, so no original's crop table
    lists it), or None. ``derived_names``: names of images recorded as made from another
    image (crops, composites), ie not originals.

    * placed by the ``(<x> x <y>)`` offset in its parent's name (the parent was in no
      manifest; see :func:`_parent_record`);
    * its ``file_origin`` is itself a crop or composite (eg a crop of a composite of a crop:
      positions in the original, but recorded under the crop).
    """
    if record.get("parent_offset_from"):
        return f"placed by the offset in the name of {record.get('parent')}, in no manifest"
    if record.get("file_origin") in derived_names:
        return f"made from {record['file_origin']}, itself a crop or composite"
    return None


def _crop_records(crops_subdir):
    """The newest record of every crop in the manifests of ``crops_subdir`` (by file name,
    in manifest order; original entries and composites left out), and the names of the
    images recorded as made from another image."""
    records, derived = {}, set()
    for record in _manifest_records([project_path(crops_subdir)]):
        if record.get("crop_mode") != ORIGINAL_CROP_MODE:
            derived.add(record.get("filename"))
        if record.get("crop_mode") not in _NOT_CROP_MODES:
            records[(record.get("file_origin"), record["filename"])] = record
    return records, derived


def _crop_table(image_name, crops_subdir):
    """The crops made from ``image_name`` (crop manifests in ``crops_subdir``), numbered from
    1 in manifest order; the newest record of a file wins. Original entries, composites
    (which cover the whole image) and orphan crops (see :func:`list_orphan_crops`) are left
    out. Used by plot_crop_locations and delete_crops, so their numbers agree."""
    import pandas as pd

    records, derived = _crop_records(crops_subdir)
    rows = [
        {k: r.get(k) for k in _CROP_TABLE_COLUMNS}
        for (origin, _), r in records.items()
        if origin == image_name and _orphan_reason(r, derived) is None
    ]
    table = pd.DataFrame(rows, columns=_CROP_TABLE_COLUMNS)
    table.index = pd.RangeIndex(1, len(table) + 1, name="crop")
    table.attrs["file_origin"] = {name: image_name for name in table["filename"]}
    return table


def _orphan_table(crops_subdir):
    """The orphan crops in ``crops_subdir``, numbered from 1 in manifest order (see
    :func:`list_orphan_crops`)."""
    import pandas as pd

    records, derived = _crop_records(crops_subdir)
    folder = project_path(crops_subdir)
    rows, origins = [], {}
    for r in records.values():
        reason = _orphan_reason(r, derived)
        if reason is None:
            continue
        row = {k: r.get(k) for k in _ORPHAN_TABLE_COLUMNS}
        row.update(reason=reason, file_exists=(folder / r["filename"]).is_file())
        rows.append(row)
        origins[r["filename"]] = r.get("file_origin")
    table = pd.DataFrame(rows, columns=_ORPHAN_TABLE_COLUMNS)
    table.index = pd.RangeIndex(1, len(table) + 1, name="crop")
    table.attrs["file_origin"] = origins
    return table


def list_orphan_crops(*, crops_subdir: PathLike = CROPS_SUBDIR):
    """Crops whose original image is not known: listed by no original's crop table.

    :func:`plot_crop_locations` and :func:`delete_crops` show the crops of one original image.
    Some crops cannot be traced back to an original in the crop manifests, and are listed
    here instead, to look at or to delete with :func:`delete_orphan_crops`:

    * crops of a crop that is in no crop manifest: placed in the original by the
      ``(<x> x <y>)`` offset in that crop's name (with a warning when they were saved), but
      the original's name is not known;
    * crops of a composite made from a crop: placed correctly in the original, but recorded
      under the crop.

    Parameters
    ----------
    crops_subdir
        Folder of the crops and their manifests. Default ``"processed microscopy images"``.

    Returns
    -------
    pandas.DataFrame
        One row per orphan crop, numbered from 1 (the numbers :func:`delete_orphan_crops`
        takes): ``filename``, ``parent`` (the image it was cut from), ``crop_x``, ``crop_y``
        (its position in the original), ``crop_width``, ``crop_height``, ``reason``,
        ``date`` and ``file_exists``. Empty if there are none.
    """
    table = _orphan_table(crops_subdir)
    logger.info("%d orphan crop(s) in %s.", len(table), project_path(crops_subdir))
    return table


# crop_mode of a crop saved from code with save_crop (the slicer: "manual_box" or a grid mode)
BBOX_CROP_MODE = "bbox"


def save_crop(
    image: PathLike,
    bbox,
    *,
    crops_subdir: PathLike = CROPS_SUBDIR,
    crop_format: str = "tiff",
    jpeg_quality: int = 95,
    intensity_scaling: str = "global",
    intensity_percentiles=DEFAULT_INTENSITY_PERCENTILES,
):
    """Save one crop of an image, given by its box: the slicer's crop, without the widget.

    The crop is written and recorded in the crop manifest exactly as a box saved in
    :func:`launch_image_slicer` (same file name, file format, manifest record and checks), so
    :func:`to_original_coordinates`, :func:`draw_bboxes`, :func:`plot_crop_locations` and the
    other crop functions use it in the same way. Use it when the box is known in numbers (a
    crop that can be made again exactly, eg in a script or an example notebook); the slicer is
    for boxes chosen by eye.

    Parameters
    ----------
    image
        Path of the image to crop (relative: inside the project directory). A file, not an
        array: the crop is recorded under the image's file name. As in the slicer, the image
        may itself be a crop listed in a manifest: the new crop is then a crop of its original
        image (position and name in the original's pixels; see the slicer's "Crops of a crop"
        in OVERVIEW). Images stored channels first are refused, as by the slicer.
    bbox
        ``(xmin, ymin, xmax, ymax)`` in pixels of ``image``, whole numbers, ``xmax`` and
        ``ymax`` exclusive (as :func:`read_region`): the crop is ``img[ymin:ymax, xmin:xmax]``.
        The box must lie inside the image (an error otherwise: it is not cut to the image, so
        the crop is always the box asked for).
    crops_subdir
        Folder of the crops and their manifest, inside the project directory (default
        ``"processed microscopy images"``, as every crop function).
    crop_format
        ``"tiff"`` (default; lossless LZW, opens directly in ImageJ) or ``"jpeg"`` (about
        10x smaller, slightly lossy; ``jpeg_quality`` 1-100, default 95).
    intensity_scaling, intensity_percentiles
        For images that are not 8-bit only, as in the slicer: ``"global"`` (default) scales
        the crop with the whole image's range (read once), ``"local"`` with its own; the clip
        rule by default (``intensity_percentiles=None``) or two percentiles. 8-bit images
        (eg H&E) are saved as they are.

    Returns
    -------
    pathlib.Path
        The crop file, named ``<original>_cropped (<x> x <y>).tif`` (``.jpg``), where x, y is
        its position in the original image. Its manifest record has ``crop_mode: "bbox"``.

    Examples
    --------
    >>> crop = sst.save_crop("slide.tif", (100, 100, 900, 700))
    >>> sst.find_crop_offset(crop.name)
    ((100, 100), 'manifest')
    """
    if crop_format not in CROP_FORMATS:
        raise ValueError(f"crop_format must be one of {CROP_FORMATS}, not {crop_format!r}")
    path = project_path(image)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    img = open_image(path)
    if _is_channels_first(img.shape):
        raise NotImplementedError(
            f"Image has shape {img.shape} (channels first); save_crop, like the slicer, "
            "expects (height, width) or (height, width, channels)."
        )
    height, width = img.shape[:2]
    try:
        values = [float(v) for v in bbox]
    except TypeError as e:
        raise ValueError(f"bbox must be (xmin, ymin, xmax, ymax), not {bbox!r}") from e
    if len(values) != 4 or any(not math.isfinite(v) or v != int(v) for v in values):
        raise ValueError(
            f"bbox must be four whole numbers (xmin, ymin, xmax, ymax) in pixels, not {bbox!r}"
        )
    xmin, ymin, xmax, ymax = (int(v) for v in values)
    if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
        raise ValueError(
            f"bbox {tuple(bbox)} is not a box inside the image ({width} x {height} px): it "
            f"needs 0 <= xmin < xmax <= {width} and 0 <= ymin < ymax <= {height}."
        )
    saved, manifest = _save_crops(
        img,
        [(ymin, ymax, xmin, xmax)],
        crops_subdir,
        path.name,
        crop_mode=BBOX_CROP_MODE,
        file_format=crop_format,
        jpeg_quality=jpeg_quality,
        intensity_scaling=intensity_scaling,
        intensity_percentiles=intensity_percentiles,
        image_folder=path.parent,
    )
    logger.info(
        "Crop of %s saved: %s (%d x %d px), recorded in %s.",
        path.name, saved[0].name, xmax - xmin, ymax - ymin, manifest.name,
    )  # fmt: skip
    return saved[0]


def delete_crops(
    img,
    crops,
    *,
    delete: str = "both",
    crops_subdir: PathLike = CROPS_SUBDIR,
    dry_run: bool = False,
):
    """Delete crops of an image: their files, their manifest records, or both.

    Parameters
    ----------
    img
        The original image the crops were made from (path or file name; only the file name
        is used): the crops are those listed for it in the crop manifests.
    crops
        Which crops: a list of crop numbers as :func:`plot_crop_locations` shows and lists
        them (1, 2, ...), or of crop file names (eg ``"slide_cropped (100 x 200).tif"``), or
        both mixed; a single number or name also works.
    delete
        ``"both"`` (default): the file and its manifest record(s). ``"file"``: only the file
        (the record stays, eg as a note of where the crop was). ``"record"``: only the
        manifest record(s) (the file stays; its offset is then found only from the
        ``(<x> x <y>)`` in its name, with a warning).
    crops_subdir
        Folder of the crops and their manifests. Default ``"processed microscopy images"``.
    dry_run
        True: only report what would be deleted, delete nothing.

    Returns
    -------
    pandas.DataFrame
        One row per crop: its number, ``filename``, ``file_deleted`` and
        ``records_removed`` (number of manifest records removed; all records of the file,
        including older ones of a file saved again).

    Notes
    -----
    Numbers refer to the crop table at the time of the call: after deleting, the remaining
    crops are numbered anew (run :func:`plot_crop_locations` again before deleting more by
    number). Unknown numbers or names raise an error before anything is deleted. Crops whose
    original is not known are not among an image's crops: see :func:`list_orphan_crops` and
    :func:`delete_orphan_crops`.
    """
    image_name = as_path(img).name
    table = _crop_table(image_name, crops_subdir)
    return _delete_listed(table, crops, delete, crops_subdir, dry_run, f"crops of {image_name}")


def delete_orphan_crops(
    crops,
    *,
    delete: str = "both",
    crops_subdir: PathLike = CROPS_SUBDIR,
    dry_run: bool = False,
):
    """Delete orphan crops (see :func:`list_orphan_crops`): files, manifest records, or both.

    Parameters
    ----------
    crops
        Which crops: numbers as :func:`list_orphan_crops` lists them (1, 2, ...), file names,
        or both mixed; a single number or name also works.
    delete, crops_subdir, dry_run
        As in :func:`delete_crops`.

    Returns
    -------
    pandas.DataFrame
        As :func:`delete_crops`: ``filename``, ``file_deleted``, ``records_removed``.

    Notes
    -----
    Numbers refer to the table of :func:`list_orphan_crops` at the time of the call (run it
    again before deleting more by number). Unknown numbers or names raise an error before
    anything is deleted.
    """
    table = _orphan_table(crops_subdir)
    return _delete_listed(table, crops, delete, crops_subdir, dry_run, "orphan crops")


def _delete_listed(table, crops, delete, crops_subdir, dry_run, what):
    """Delete the ``crops`` (numbers or names) of a crop table: files, records, or both.
    Only records of the same image (``table.attrs["file_origin"]``) are removed."""
    import pandas as pd

    if delete not in DELETE_MODES:
        raise ValueError(f"delete must be one of {DELETE_MODES}, not {delete!r}")
    folder = project_path(crops_subdir)
    if isinstance(crops, (int, str)) or not hasattr(crops, "__iter__"):
        crops = [crops]
    chosen, unknown = [], []
    for crop in crops:
        if isinstance(crop, str):
            hits = table.index[table["filename"] == crop].tolist()
        elif int(crop) in table.index:
            hits = [int(crop)]
        else:
            hits = []
        if hits:
            chosen += [h for h in hits if h not in chosen]
        else:
            unknown.append(crop)
    if unknown:
        if table.empty:  # nothing to choose from: say so plainly (wrong folder?)
            raise ValueError(
                f"There are no {what} in {folder} (asked for {unknown}); nothing was deleted."
            )
        listed = ", ".join(f"{i}: {n}" for i, n in table["filename"].items())
        raise ValueError(f"Not {what} in {folder}: {unknown}. Crops (number: file): {listed}.")
    names = {table.loc[i, "filename"] for i in chosen}
    origins = table.attrs["file_origin"]
    rows = {name: {"file_deleted": False, "records_removed": 0} for name in names}

    if delete in ("both", "record"):
        for manifest in sorted(folder.glob(CROP_MANIFEST_GLOB)):
            records = json.loads(manifest.read_text())
            keep = []
            for record in records:
                name = record.get("filename")
                if (
                    name in names
                    and record.get("file_origin") == origins[name]
                    and record.get("crop_mode") not in _NOT_CROP_MODES
                ):
                    rows[name]["records_removed"] += 1
                else:
                    keep.append(record)
            if len(keep) != len(records) and not dry_run:
                manifest.write_text(json.dumps(keep, indent=2))
    if delete in ("both", "file"):
        for name in names:
            path = folder / name
            if path.is_file():
                if not dry_run:
                    path.unlink()
                rows[name]["file_deleted"] = True
            else:
                logger.warning("Crop file already missing: %s", path)

    result = pd.DataFrame(
        [{"filename": table.loc[i, "filename"], **rows[table.loc[i, "filename"]]} for i in chosen],
        index=pd.Index(chosen, name="crop"),
    )
    logger.info("%s", _deletion_message(delete, dry_run, len(result), what, result))
    return result


def _deletion_message(delete, dry_run, n, what, result):
    """What a deletion did, or would do (dry run), in words, eg "Function
    call would delete both files and manifest records for 1 of the orphan crops - 1 file(s),
    1 manifest record(s).", preceded by "Nothing was deleted (dry_run=True)." on a dry run."""
    files = f"{int(result['file_deleted'].sum())} file(s)"
    records = f"{int(result['records_removed'].sum())} manifest record(s)"
    deleted, kept = {
        "both": ("both files and manifest records", None),
        "file": ("the files", "the manifest records"),
        "record": ("the manifest records", "the files"),
    }[delete]
    counts = {"both": f"{files}, {records}", "file": files, "record": records}[delete]
    if kept is None:
        action = (f"would delete {deleted}", f"Deleted {deleted}")
    else:
        action = (f"would delete {deleted} but keep {kept}", f"Deleted {deleted} but kept {kept}")
    if dry_run:
        return (
            "Nothing was deleted (dry_run=True).\n"
            f"Function call {action[0]} for {n} of the {what} - {counts}."
        )
    return f"{action[1]} for {n} of the {what} - {counts}."


def remove_crops(
    records,
    manifest_name: PathLike,
    indices_to_remove,
    *,
    crops_subdir: PathLike = CROPS_SUBDIR,
):
    """Delete unwanted crops and remove them from the manifest.

    Parameters
    ----------
    records
        The manifest's list of records (as loaded from the JSON file); modified in place.
    manifest_name
        File name of the manifest, e.g. ``"slide_crops_metadata.json"``; rewritten with the
        remaining records.
    indices_to_remove
        Positions in ``records`` of the crops to delete.
    crops_subdir
        Folder of the crops and the manifest, inside the project directory. Default
        ``"processed microscopy images"`` (``CROPS_SUBDIR``).
    """
    folder = project_path(crops_subdir)
    for i in sorted(indices_to_remove, reverse=True):
        tiff_path = folder / records[i]["filename"]
        if tiff_path.exists():
            tiff_path.unlink()
            logger.info("Deleted TIFF: %s", tiff_path)
        else:
            logger.warning("TIFF already missing: %s", tiff_path)
        del records[i]

    (folder / manifest_name).write_text(json.dumps(records, indent=2))
    logger.info("Manifest now has %d record(s).", len(records))
