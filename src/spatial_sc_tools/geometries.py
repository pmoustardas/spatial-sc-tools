"""Polygons: ImageJ ROIs in and out, cleaning, coordinates, overlaps, GeoJSON files.

Typical order of use::

    polygons = load_polys_from_roi("RoiSet.zip")
    polygons = correct_polygons(polygons)
    polygons = resolve_overlaps(polygons)
    polygons, x_off, y_off = to_original_coordinates(polygons, "slide_cropped (1200 x 3400).tif")
    gdf = polygons_to_geodataframe(polygons)

``resolve_overlaps`` divides every overlap between the polygons of one ROI set along its
middle (an exact tiling); the alternative ``subdivide_overlaps`` cuts each overlapping pair
along its shared boundary. ``check_polygons`` lists remaining problems. Holes are optional
(``keep_holes``); polygons with holes are read, written (ImageJ composite ROIs, GeoJSON),
moved, simplified, divided and exported with their holes.
"""

from __future__ import annotations

import json
import logging
import math
import warnings
import zipfile
from collections import deque
from itertools import combinations, cycle
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import roifile
import shapely
from matplotlib.patches import PathPatch
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath
from read_roi import read_roi_file
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.affinity import translate
from shapely.geometry import (
    LineString,
    MultiPoint,
    MultiPolygon,
    Point,
    Polygon,
    box,
    mapping,
    shape,
)
from shapely.geometry.polygon import orient
from shapely.ops import split, substring
from shapely.validation import explain_validity

from ._utils import PathLike, as_path, list_files
from .config import CROPS_SUBDIR, POLYGONS_SUBDIR, ROIS_SUBDIR, _output_file, project_path
from .crops import _get_crop_offset, _recorded_size
from .images import _check_y_direction, _orient_y

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# ImageJ ROIs in, cleaning, coordinates
# ----------------------------------------------------------------------


# Default vertex limits of load_polys_from_roi (as check_polygons' max_vertices): ROIs, or
# outlines of composite ROIs, with more vertices are skipped with a warning naming them (only
# for efficiency: a hand-drawn shape of more vertices is read with a higher limit, or None).
MAX_POLYGON_VERTICES = 1000
MAX_COMPOSITE_PATH_VERTICES = 1000

# ROI types that describe no area, or that are not supported yet, and why.
_SKIPPED_ROI_TYPES = {
    "oval": "is an oval (not supported yet)",
    "line": "is a single line, not an area",
    "angle": "is an angle, not an area",
    "point": "is a point ROI, not an area (read points with load_points_from_roi)",
    "freehand": "is a freehand shape (not supported yet)",
    "traced": "is a traced (freehand) shape (not supported yet)",
}


def load_polys_from_roi(
    filename: PathLike,
    *,
    subdir: PathLike = ROIS_SUBDIR,
    max_vertices: int | None = MAX_POLYGON_VERTICES,
    max_composite_path_vertices: int | None = MAX_COMPOSITE_PATH_VERTICES,
    keep_holes: bool = False,
):
    """Read an ImageJ ROI .zip file into a list of ``(name, Polygon)`` tuples.

    Polygons, rectangles and composite ROIs are converted; other ROI types are skipped
    with a warning, and so are files in the zip that are not ROIs (eg another zip). A
    composite ROI (several outlines, or an outline with holes, made in ImageJ by combining
    shapes) is split into its parts, named ``<roi>_part1``, ``<roi>_part2``, ...; a composite
    ROI that gives a single polygon (eg an outline with holes) keeps its own name. By
    default its holes are discarded, and so are parts lying inside another part of the
    same ROI (eg drawn inside a hole); with ``keep_holes=True`` the parts keep their holes,
    and a part inside a hole is kept as a polygon of its own. With ``keep_holes=True`` a
    composite ROI that is a single polygon with holes (as :func:`polygons_to_imagej_rois`
    writes one) keeps its own name, so cells with holes read back as written.

    Parameters
    ----------
    filename
        Name of the ROI .zip file, e.g. ``"RoiSet.zip"``.
    subdir
        Folder of the file, inside the project directory (see :func:`set_project_dir`).
        Default ``"ROIs"``, where :func:`polygons_to_imagej_rois` saves too; ``""`` is the
        project directory itself. An absolute path is used as given.
    max_vertices
        Polygon ROIs with more vertices than this are treated as freehand shapes and
        skipped, with a warning. Default 1000. None: no limit.
    max_composite_path_vertices
        The same for each outline (path) of a composite ROI: longer paths are discarded.
        Default 1000. None: no limit.
    keep_holes
        Keep the holes of composite ROIs (default False: holes are discarded, by design, as
        polygons with holes are not used by default). With True each composite ROI is
        rebuilt as ImageJ fills it (its outlines combined by "exclusive or", the even-odd
        rule ImageJ uses when reading a composite ROI): parts with their holes, and parts
        lying inside a hole (eg a cell drawn in the hole) as separate polygons.

    Returns
    -------
    list of (str, shapely.geometry.Polygon)
    """
    rois = _read_roi_zip(filename, subdir)
    polygons = []
    n_skipped = 0
    too_long = []  # ROIs or composite outlines over the vertex limits: "name (n vertices)"

    for roi_name, roi_data in rois.items():
        roi_type = roi_data["type"]

        if roi_type == "polygon":
            # Single, simple polygon ROI.
            coords = list(zip(roi_data["x"], roi_data["y"], strict=True))

            # Very detailed shapes are skipped (efficiency only), with one warning naming them
            # all (eg a freehand shape combined with another, saved by ImageJ as a polygon).
            if max_vertices is not None and len(coords) > max_vertices:
                too_long.append(f"{roi_name} ({len(coords)} vertices)")
                n_skipped += 1
                continue

            coords = _remove_duplicate_vertices(coords)
            if coords[0] != coords[-1]:
                coords.append(coords[0])  # close the ring
            if not _is_ccw_on_screen(coords):
                coords = coords[::-1]
            polygons.append((roi_name, Polygon(coords)))

        elif roi_type == "composite" and keep_holes:
            parts = _composite_with_holes(
                roi_name, roi_data["paths"], max_composite_path_vertices, too_long
            )
            if not parts:
                logger.warning(
                    "ROI '%s' contained no geometry after filtering and was discarded.", roi_name
                )
                n_skipped += 1
            polygons.extend(parts)

        elif roi_type == "composite":
            # Several polygons in one ROI, or a polygon with holes.
            logger.debug("ROI '%s' contains multiple coordinate paths.", roi_name)

            exterior_coords = []
            has_holes = False
            for coords in roi_data["paths"]:
                if (
                    max_composite_path_vertices is not None
                    and len(coords) > max_composite_path_vertices
                ):
                    too_long.append(f"{roi_name}: an outline of {len(coords)} vertices")
                    continue

                coords = _remove_duplicate_vertices(coords)
                if coords[0] != coords[-1]:
                    coords.append(coords[0])  # close the ring
                # Exteriors and holes are told apart by their orientation.
                if _is_ccw_on_screen(coords):
                    exterior_coords.append(coords)
                else:
                    logger.warning("ROI '%s' contained a hole that was discarded.", roi_name)
                    has_holes = True

            # Can happen when all exteriors were freehand shapes (now polygons with many
            # vertices) and any holes had no polygon inside them.
            if not exterior_coords:
                logger.warning(
                    "ROI '%s' contained no geometry after filtering and was discarded.", roi_name
                )
                n_skipped += 1
                continue

            parts = [
                (f"{roi_name}_part{i + 1}", Polygon(coords))
                for i, coords in enumerate(exterior_coords)
            ]
            kept = parts
            if has_holes:
                # A part inside another part was probably drawn inside a (discarded) hole.
                kept = []
                for name, poly in parts:
                    container = next(
                        (
                            other_name
                            for other_name, other in parts
                            if poly != other and poly.within(other)
                        ),
                        None,
                    )
                    if container is None:
                        kept.append((name, poly))
                    else:
                        logger.warning(
                            "ROI '%s' was inside '%s' and was discarded.", name, container
                        )
            if len(kept) == 1:  # one polygon (eg an outline with holes): the ROI's own name,
                kept = [(roi_name, kept[0][1])]  # as with keep_holes
            polygons.extend(kept)

        elif roi_type == "rectangle":
            left, top = roi_data["left"], roi_data["top"]
            right, bottom = left + roi_data["width"], top + roi_data["height"]
            polygons.append((roi_name, box(left, top, right, bottom)))

        elif roi_type in _SKIPPED_ROI_TYPES:
            logger.warning("ROI '%s' %s. Skipping it.", roi_name, _SKIPPED_ROI_TYPES[roi_type])
            n_skipped += 1

        else:
            logger.warning("ROI '%s' has unknown type '%s'. Skipping it.", roi_name, roi_type)
            n_skipped += 1

    if too_long:
        warnings.warn(
            f"{len(too_long)} ROI(s) or composite outline(s) have more vertices than the limit "
            f"(max_vertices={max_vertices}, max_composite_path_vertices="
            f"{max_composite_path_vertices}) and were left out: {', '.join(too_long)}. To read "
            "them, raise the limit or pass None (no limit).",
            stacklevel=2,
        )
    logger.info("Read %d polygons from %s (%d ROIs skipped).", len(polygons), filename, n_skipped)
    return polygons


def load_points_from_roi(filename: PathLike, *, subdir: PathLike = ROIS_SUBDIR):
    """Read the point ROIs of an ImageJ ROI .zip file (eg nuclei marked with the point tool).

    Other ROI types in the file are ignored: read them with :func:`load_polys_from_roi`, eg the
    areas within which the points are expanded into cells with :func:`voronoi_cells`.

    Parameters
    ----------
    filename
        Name of the ROI .zip file.
    subdir
        Folder of the file, inside the project directory. Default ``"ROIs"``.

    Returns
    -------
    list of (str, shapely.geometry.Point)
        One entry per point: a single-point ROI keeps its name (so points written with
        :func:`points_to_imagej_rois` read back under their names); the points of a
        multi-point ROI are named ``<roi>_<k>`` (k = 1, 2, ...). Points at exactly the same
        position as an earlier point are left out, with a warning.
    """
    rois = _read_roi_zip(filename, subdir)
    points, seen, repeated = [], set(), []
    for roi_name, roi_data in rois.items():
        if roi_data["type"] != "point":
            continue
        n = len(roi_data["x"])
        for k, xy in enumerate(zip(roi_data["x"], roi_data["y"], strict=True), start=1):
            name = roi_name if n == 1 else f"{roi_name}_{k}"
            if xy in seen:
                repeated.append(name)
                continue
            seen.add(xy)
            points.append((name, Point(xy)))
    _warn_names(repeated, "point(s) lie exactly on an earlier point and were left out")
    logger.info("Read %d points from %s.", len(points), filename)
    return points


def correct_polygons(
    polygons,
    overlap_threshold: float = 0.6,
    *,
    keep_holes: bool = False,
    return_issues: bool = False,
):
    """Clean up polygons: holes, near-duplicates, invalid shapes (eg self-intersections),
    orientation.

    Four steps, in this order:

    0. **Holes are removed** (only the outline is kept), by default: polygons with holes are
       not used unless asked for (``keep_holes=True``). Reported as ``"holes_removed"``.
       ROIs from :func:`load_polys_from_roi` have none, unless read with ``keep_holes=True``.
    1. **Near-duplicates.** When two polygons overlap by more than ``overlap_threshold`` of
       the smaller one's area, only the larger one is kept (of two equal ones, the first in
       the list). Polygons are taken from the largest down, and each is kept unless it is a
       near-duplicate of a larger polygon already kept, so the result does not depend on
       the order of the list. Overlapping pairs are found with a spatial index.
    2. **Invalid polygons** (eg an outline crossing itself) are repaired with
       ``shapely.make_valid``: every area the outline encloses is kept, split into valid
       pieces (zero-width spikes and folds are left out). Of several pieces, the one with
       the largest area *not* covered by any other polygon of the list is kept. That is
       usually the largest piece; when it is not, this is reported (``"kept_not_largest"``)
       so the polygon can be checked, eg with :func:`edit_polygons`.
    3. **Orientation**: every polygon is made counterclockwise (shapely's ``is_ccw``; holes
       clockwise). Without ``keep_holes``, a hole that a repair produces is removed too.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon)`` tuples, e.g. from :func:`load_polys_from_roi`. Tuples
        with more fields after the polygon (e.g. from :func:`load_polys_from_geojson`) keep
        them. The list itself is not modified.
    overlap_threshold
        Fraction (0-1) of the smaller polygon's area above which two polygons count as
        near-duplicates. Default 0.6 (60 %). Note that a small polygon lying mostly inside
        a large one counts too.
    keep_holes
        Keep the polygons' holes (default False: they are removed, step 0). With True,
        areas exclude the holes, so a polygon drawn inside another one's hole is not a
        near-duplicate of it; :func:`resolve_overlaps` keeps holes too
        (:func:`subdivide_overlaps` does not support them).
    return_issues
        Also return a table of what was changed (see below), in the format of
        :func:`subdivide_overlaps` and :func:`check_polygons`, eg to combine with theirs
        (``pandas.concat``) or to pass to :func:`edit_polygons` as ``focus``.

    Returns
    -------
    polygons : list of (str, shapely.geometry.Polygon)
        The kept polygons, in their original order.
    issues : pandas.DataFrame
        Only with ``return_issues=True``. Columns ``polygon_1``, ``polygon_2``, ``issue``,
        ``description``. Issues:

        * ``"duplicate"``: polygon_1 was a near-duplicate of the larger polygon_2 and was
          removed;
        * ``"repaired"``: polygon_1 was invalid and was repaired (the reason, the number of
          pieces and the area left out);
        * ``"kept_not_largest"``: of polygon_1's pieces, one that is not the largest was
          kept, as more of it lies outside the other polygons (polygon_2: the polygon that
          covers the largest piece most);
        * ``"empty"``: polygon_1 had no area (or was missing) and was removed;
        * ``"holes_removed"``: polygon_1's holes were removed (their number and area);
        * ``"multipart"``: polygon_1 is made of several separate parts (a MultiPolygon, eg
          from a GeoJSON file of another program): kept as it is, its parts cleaned like
          polygons (holes, orientation); :func:`resolve_overlaps` keeps its largest part.
    """
    issues = []
    # 0. No holes: only the outline of each polygon is used
    entries = []
    for entry in polygons:
        geom = entry[1]
        if not keep_holes and _has_holes(geom):
            geom = _without_holes(entry[0], geom, issues)
        entries.append((entry[0], geom, *entry[2:]))

    # Valid stand-ins (every enclosed area) for comparing polygons; the originals for the rest
    valid = []
    for entry in entries:
        geom = entry[1]
        if geom is None or geom.is_empty:
            valid.append(Polygon())
        elif geom.is_valid:
            valid.append(geom)
        else:
            valid.append(
                _polygonal_part(shapely.make_valid(geom, method="structure", keep_collapsed=False))
            )
    valid = np.array(valid, dtype=object)
    areas = shapely.area(valid)
    names = [entry[0] for entry in entries]
    tree = STRtree(valid)

    # 1. Near-duplicates: all overlapping pairs at once (spatial index), then the largest first
    first, second = tree.query(valid, predicate="intersects")
    pair = first < second
    first, second = first[pair], second[pair]
    shared = shapely.area(shapely.intersection(valid[first], valid[second]))
    is_duplicate = shared > overlap_threshold * np.minimum(areas[first], areas[second])
    duplicates = {}
    for a, b, area in zip(
        first[is_duplicate], second[is_duplicate], shared[is_duplicate], strict=True
    ):
        duplicates.setdefault(int(a), []).append((int(b), float(area)))
        duplicates.setdefault(int(b), []).append((int(a), float(area)))
    kept = set()
    for k in sorted(range(len(entries)), key=lambda k: (-areas[k], k)):
        if areas[k] <= 0:
            issues.append((names[k], "", "empty", "missing or empty polygon; removed"))
            continue
        larger = [(m, area) for m, area in duplicates.get(k, []) if m in kept]
        if larger:
            m, area = max(larger, key=lambda pair: pair[1])
            share = 100 * area / min(areas[k], areas[m])
            issues.append(
                (
                    names[k],
                    names[m],
                    "duplicate",
                    f"{share:.0f} % of '{names[k]}' ({areas[k]:.0f} px²) overlaps the "
                    f"larger '{names[m]}' ({areas[m]:.0f} px²); removed",
                )
            )
        else:
            kept.add(k)

    # 2. Invalid polygons: the piece with most area outside the other kept polygons
    result = []
    for k, entry in enumerate(entries):
        if k not in kept:
            continue
        geom = entry[1]
        if not geom.is_valid:
            geom = _choose_piece(k, valid, kept, tree, names, entry[1], issues)
            if geom.interiors and not keep_holes:  # a repair can give a piece with a hole
                geom = _without_holes(entry[0], geom, issues)
        # 3. Orientation
        geom = orient(geom, sign=1.0)
        if isinstance(geom, MultiPolygon):  # kept as it is; resolve_overlaps keeps the largest
            issues.append(
                (entry[0], "", "multipart",
                 f"made of {len(geom.geoms)} separate parts; kept as it is (resolve_overlaps "
                 "keeps the largest part)")
            )  # fmt: skip
        result.append((entry[0], geom, *entry[2:]))

    counts = {
        kind: sum(1 for row in issues if row[2] == kind)
        for kind in (
            "duplicate", "repaired", "kept_not_largest", "empty", "holes_removed", "multipart"
        )
    }  # fmt: skip
    logger.info(
        "correct_polygons: %d -> %d polygons (%d near-duplicate(s) and %d empty removed; "
        "%d invalid repaired, %d of them keeping a piece that is not the largest; holes "
        "removed from %d; %d made of several parts).%s",
        len(entries),
        len(result),
        counts["duplicate"],
        counts["empty"],
        counts["repaired"],
        counts["kept_not_largest"],
        counts["holes_removed"],
        counts["multipart"],
        " Use return_issues=True to list them." if issues and not return_issues else "",
    )
    if return_issues:
        return result, pd.DataFrame(issues, columns=ISSUE_COLUMNS)
    return result


def _has_holes(geom):
    """True for a Polygon with holes, or a MultiPolygon with a part that has holes."""
    if isinstance(geom, MultiPolygon):
        return any(part.interiors for part in geom.geoms)
    return isinstance(geom, Polygon) and bool(geom.interiors)


def _without_holes(name, polygon, issues):
    """The polygon's outline only (of each part, for a MultiPolygon); the removed holes
    recorded in ``issues``."""
    parts = list(polygon.geoms) if isinstance(polygon, MultiPolygon) else [polygon]
    rings = [ring for part in parts for ring in part.interiors]
    area = sum(Polygon(ring).area for ring in rings)
    issues.append((name, "", "holes_removed", f"{len(rings)} hole(s), {area:.1f} px², removed"))
    outlines = [Polygon(part.exterior) for part in parts]
    return MultiPolygon(outlines) if isinstance(polygon, MultiPolygon) else outlines[0]


def _polygonal_part(geom):
    """The polygons of a geometry (eg a make_valid result), as one Polygon or MultiPolygon."""
    polys = [g for g in shapely.get_parts(geom) if isinstance(g, (Polygon, MultiPolygon))]
    parts = [p for g in polys for p in shapely.get_parts(g) if not p.is_empty]
    if not parts:
        return Polygon()
    return parts[0] if len(parts) == 1 else MultiPolygon(parts)


def _choose_piece(k, valid, kept, tree, names, original, issues):
    """The piece of the repaired polygon ``k`` with the largest area outside the other kept
    polygons (found with the spatial index); recorded in ``issues``."""
    pieces = list(shapely.get_parts(valid[k]))
    reason = explain_validity(original)
    if len(pieces) == 1:
        issues.append((names[k], "", "repaired", f"{reason}; one piece kept"))
        return pieces[0]
    near = [int(m) for m in tree.query(valid[k], predicate="intersects") if m != k and m in kept]
    others = shapely.union_all(valid[near]) if near else Polygon()
    free = [piece.difference(others).area for piece in pieces]
    chosen = int(np.argmax(free))
    largest = int(np.argmax([piece.area for piece in pieces]))
    left_out = sum(piece.area for piece in pieces) - pieces[chosen].area
    issues.append(
        (names[k], "", "repaired", f"{reason}; {len(pieces)} pieces, {left_out:.1f} px² left out")
    )
    if chosen != largest:
        cover = [shapely.area(shapely.intersection(pieces[largest], valid[m])) for m in near]
        by = names[near[int(np.argmax(cover))]] if near else ""
        issues.append(
            (
                names[k],
                by,
                "kept_not_largest",
                f"kept a piece of {pieces[chosen].area:.1f} px² with "
                f"{free[chosen]:.1f} px² outside other polygons, not the largest "
                f"({pieces[largest].area:.1f} px², {free[largest]:.1f} px² outside)",
            )
        )
    return pieces[chosen]


def simplify_polygons(
    polygons,
    tolerance_px: float = 1.0,
    *,
    simplify_outer_edges: bool = True,
    close_junctions_px2: float | None = None,
):
    """Fewer vertices, same shapes: neighbouring polygons keep identical shared borders.

    Every border between two polygons is simplified once, so both sides stay identical (no
    gaps, no overlaps), and the points where three or more polygons (or two polygons and the
    outside) meet stay in place. Uses GEOS coverage simplification (Visvalingam-Whyatt): the
    corners removed are those whose triangle has an area below about ``tolerance_px``².

    Meant for polygons that tile an area along shared borders, eg CosMx cells
    (:func:`read_cosmx_fov`), cells from :func:`voronoi_cells`, or ROIs after
    :func:`resolve_overlaps` (which uses it itself, ``simplify_px``). Polygons that do not
    share borders exactly are each simplified on their own, as with any simplification.

    Parameters
    ----------
    polygons
        ``(name, Polygon, ...)`` tuples (more fields after the polygon are kept) or a
        GeoDataFrame (a copy with new geometries is returned). Missing polygons are kept.
    tolerance_px
        Degree of simplification, in pixels (eg 0.5: little; 1: default; 3: strong).
    simplify_outer_edges
        Also simplify the borders that are not shared with another polygon (default True).
        False: only the shared borders.
    close_junctions_px2
        First close the small gaps where three or more polygons meet, up to this area (px²),
        eg 0.5 for cells traced from a pixel mask (CosMx): outlines traced along pixel edges
        leave a 0.25 px² triangle where three cells meet (0.5 px² diamond for four). Each
        gap becomes one point shared by all its polygons (its centroid, inserted into each
        polygon between its two corners of the gap), so the junction is a single shared
        point and the former gap corners can be simplified away. Gaps between only two
        polygons (eg a background pixel) are left as they are. None (default): no closing.

    Returns
    -------
    The same kind of object, with simplified polygons.
    """
    is_frame = hasattr(polygons, "geometry") and hasattr(polygons, "columns")
    geoms = np.array(
        list(polygons.geometry) if is_frame else [e[1] for e in polygons], dtype=object
    )
    present = np.array([g is not None and not g.is_empty for g in geoms], dtype=bool)
    if not present.any():  # nothing to simplify (missing polygons are kept)
        if len(geoms) == 0:
            _warn_empty("simplify_polygons")
        return polygons.copy() if is_frame else list(polygons)
    shapes = geoms[present]
    if close_junctions_px2:
        shapes = _close_junction_gaps(shapes, close_junctions_px2)
    if not shapely.coverage_is_valid(shapes):
        n_bad = int(sum(not e.is_empty for e in shapely.coverage_invalid_edges(shapes)))
        warnings.warn(
            f"{n_bad} polygon(s) have borders that do not match their neighbour exactly (or "
            "overlap it); there the shared borders may not stay identical. Resolve overlaps "
            "first (resolve_overlaps).",
            stacklevel=2,
        )
    simplified = shapely.coverage_simplify(
        shapes, tolerance_px, simplify_boundary=simplify_outer_edges
    )
    # A polygon that became invalid keeps its original shape.
    invalid = ~shapely.is_valid(simplified)
    if invalid.any():
        warnings.warn(
            f"{int(invalid.sum())} polygon(s) would become invalid and were left as they were.",
            stacklevel=2,
        )
        simplified[invalid] = shapes[invalid]
    result = geoms.copy()
    result[present] = simplified
    before = int(shapely.get_num_coordinates(shapes).sum())
    after = int(shapely.get_num_coordinates(simplified).sum())
    logger.info(
        "Simplified %d polygons: %d -> %d vertices (tolerance %g px).",
        int(present.sum()),
        before,
        after,
        tolerance_px,
    )
    if is_frame:
        return polygons.set_geometry(gpd.GeoSeries(result, index=polygons.index, crs=polygons.crs))
    return [(entry[0], geom, *entry[2:]) for entry, geom in zip(polygons, result, strict=True)]


def _close_junction_gaps(geoms, max_area):
    """Close gaps of at most ``max_area`` bordered by >= 3 polygons with one shared point."""
    union = shapely.unary_union(geoms)
    holes = [Polygon(h) for part in getattr(union, "geoms", [union]) for h in part.interiors]
    gaps = [h for h in holes if h.area <= max_area]
    if not gaps:
        return geoms
    # Every edge of every ring, by its two end points (either direction).
    rings = [[list(r.coords[:-1]) for r in [g.exterior, *g.interiors]] for g in geoms]
    edges = {}
    for k, poly_rings in enumerate(rings):
        for r, ring in enumerate(poly_rings):
            for i in range(len(ring)):
                edges.setdefault(frozenset((ring[i], ring[(i + 1) % len(ring)])), []).append(
                    (k, r, i)
                )
    inserts = {}  # (polygon, ring) -> [(position, point)]
    closed = skipped = 0
    for gap in gaps:
        corners = gap.exterior.coords[:-1]
        found = [edges.get(frozenset((corners[i], corners[(i + 1) % len(corners)])))
                 for i in range(len(corners))]  # fmt: skip
        owners = {k for f in found if f for k, _, _ in f}
        if any(not f or len(f) != 1 for f in found) or len(owners) < 3:
            skipped += len(owners) >= 3  # a junction whose edges do not match the polygons
            continue
        centre = (gap.centroid.x, gap.centroid.y)
        for f in found:
            k, r, i = f[0]
            inserts.setdefault((k, r), []).append((i, centre))
        closed += 1
    result = geoms.copy()
    changed = {k for k, _ in inserts}
    for k in changed:
        new_rings = []
        for r, ring in enumerate(rings[k]):
            ring = list(ring)
            for i, point in sorted(inserts.get((k, r), []), reverse=True):
                ring.insert(i + 1, point)  # between corners i and i + 1
            new_rings.append(ring)
        result[k] = Polygon(new_rings[0], new_rings[1:])
    logger.info(
        "Closed %d junction gap(s) (<= %g px²) with one shared point each.", closed, max_area
    )
    if skipped:
        warnings.warn(f"{skipped} junction gap(s) not closed: their edges do not match the "
                      "polygons' edges.", stacklevel=3)  # fmt: skip
    return result


def to_original_coordinates(polygons, image_name: PathLike, crops_subdir: PathLike = CROPS_SUBDIR):
    """Move polygons drawn on a crop to the coordinates of the original image.

    The crop's offset is looked up in this order: the crop manifest
    (``*_crops_metadata.json``) in ``crops_subdir``; the ``(<x> x <y>)`` part of
    ``image_name``; finally ``(0, 0)``, assuming the image was not cropped. A warning is
    shown when the manifest could not be used. The image file itself does not need to exist.
    With an offset you know (eg a crop made outside the slicer), use
    :func:`shift_polygons`; for the other direction, :func:`to_crop_coordinates`.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon, ...)`` tuples, or a GeoDataFrame, in the crop's pixels.
    image_name
        File name of the crop the ROIs were drawn on, e.g.
        ``"slide_cropped (1200 x 3400).tif"``. The ".tif" is optional.
    crops_subdir
        Folder of the crops and their manifest, inside the project directory. Default
        ``"processed microscopy images"``, where :func:`launch_image_slicer` saves them.

    Returns
    -------
    (polygons, x_offset, y_offset)
        The polygons moved (the same kind of object), and the crop's offset used.

    Notes
    -----
    Two checks, each a warning (the polygons are moved anyway):

    * Polygons lying outside the image's recorded size (its manifest record; by more than
      1 px) were probably drawn on another image, eg when the name of another crop was given.
      Not checked for images without a record.
    * If the image file is found, it is compared with its record, as in
      :func:`find_crop_offset` (size; pixel sample), in case another image has the name.
    """
    x_offset, y_offset = _get_crop_offset(image_name, crops_subdir)
    _warn_outside_image(polygons, _recorded_size(image_name, crops_subdir), image_name)
    logger.info("Shifted %d polygons by x=%d, y=%d.", len(polygons), x_offset, y_offset)
    return shift_polygons(polygons, x_offset, y_offset), x_offset, y_offset


def to_crop_coordinates(polygons, image_name: PathLike, crops_subdir: PathLike = CROPS_SUBDIR):
    """Move polygons in the original image's coordinates onto a crop: the reverse of
    :func:`to_original_coordinates`.

    Eg to look at polygons on a crop in ImageJ, or to share a crop with its polygons. The
    crop's offset is looked up as in :func:`to_original_coordinates` (manifest, then the
    ``(<x> x <y>)`` in the name, else (0, 0), with a warning when the manifest could not be
    used) and subtracted. Polygons outside the crop are kept (the crop shows part of the
    image); their number is logged. To write them straight to an ImageJ ROI set, use
    ``polygons_to_imagej_rois(..., offset_rois_to_crop=...)``, which does the same.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon, ...)`` tuples, or a GeoDataFrame, in original-image pixels.
    image_name
        File name of the crop, e.g. ``"slide_cropped (1200 x 3400).tif"``.
    crops_subdir
        Folder of the crops and their manifest. Default ``"processed microscopy images"``.

    Returns
    -------
    (polygons, x_offset, y_offset)
        The polygons moved (the same kind of object), and the crop's offset subtracted.
    """
    x_offset, y_offset = _get_crop_offset(image_name, crops_subdir)
    moved = shift_polygons(polygons, -x_offset, -y_offset)
    size = _recorded_size(image_name, crops_subdir)
    inside = ""
    if size is not None:
        crop = box(0, 0, *size)
        geoms = moved.geometry if hasattr(moved, "columns") else [e[1] for e in moved]
        n_in = sum(1 for g in geoms if g is not None and not g.is_empty and g.intersects(crop))
        inside = f"; {n_in} of them on the crop ({size[0]} x {size[1]} px)"
    logger.info("Shifted %d polygons by x=%d, y=%d%s.", len(polygons), -x_offset, -y_offset, inside)
    return moved, x_offset, y_offset


# How far (px) polygons may reach past the edges of the image they were drawn on.
_IMAGE_EDGE_TOLERANCE = 1.0


def _warn_outside_image(polygons, size, image_name):
    """Warn if polygons (drawn on an image of ``size`` (width, height)) reach outside it."""
    if size is None:
        return
    width, height = size
    tol = _IMAGE_EDGE_TOLERANCE
    is_frame = hasattr(polygons, "geometry") and hasattr(polygons, "columns")
    outside = []
    for geom in polygons.geometry if is_frame else (entry[1] for entry in polygons):
        if geom is None or geom.is_empty:
            continue
        x0, y0, x1, y1 = geom.bounds
        if x0 < -tol or y0 < -tol or x1 > width + tol or y1 > height + tol:
            outside.append(geom)
    if not outside:
        return
    x0, y0, x1, y1 = shapely.total_bounds(outside)
    warnings.warn(
        f"{len(outside)} of {len(polygons)} polygon(s) lie outside "
        f"'{as_path(image_name).name}' ({width} x {height} px; they reach x {x0:.0f} to "
        f"{x1:.0f}, y {y0:.0f} to {y1:.0f}): they were probably drawn on another image. "
        "Please check alignment with your data: image position data might be wrong.",
        stacklevel=3,
    )


def shift_polygons(polygons, x_offset: float, y_offset: float):
    """Shift every polygon by (x_offset, y_offset): a plain move by numbers you give.

    Eg polygons drawn on a crop whose offset you know (a crop made outside the slicer):
    ``shift_polygons(rois, x0, y0)`` to the original image; negative offsets go the other
    way, ``shift_polygons(gdf, -x0, -y0)`` onto that crop. For crops listed in the crop
    manifest, :func:`to_original_coordinates` and :func:`to_crop_coordinates` look the
    offset up (and check the crop).

    Parameters
    ----------
    polygons
        List of ``(name, Polygon, ...)`` tuples, or a GeoDataFrame.
    x_offset, y_offset
        The shift, in pixels.

    Returns
    -------
    The same kind of object, shifted (a new list, or a copy of the GeoDataFrame).
    """
    if hasattr(polygons, "geometry") and hasattr(polygons, "columns"):
        return polygons.set_geometry(polygons.geometry.translate(xoff=x_offset, yoff=y_offset))
    return [
        (entry[0], translate(entry[1], xoff=x_offset, yoff=y_offset), *entry[2:])
        for entry in polygons
    ]


def polygons_to_geodataframe(polygons, *, field_names=None, tissue_name=None, source_image=None):
    """Convert ``(name, Polygon)`` tuples to a GeoDataFrame with sequential ids.

    Parameters
    ----------
    polygons
        List of ``(name, shapely Polygon)`` tuples, e.g. from ``to_original_coordinates``.
        Entries whose polygon is None are skipped. Tuples with more fields after the
        polygon (e.g. from :func:`load_polys_from_geojson`) give one column per field.
    field_names
        Column names of those extra fields, in order (as in :func:`save_polys_to_geojson`).
        Default: ``field_1``, ``field_2``, ...
    tissue_name
        Name of the tissue (slide, sample or area) the polygons belong to, eg ``"sample1"``.
        The ids become ``"<tissue_name>_Cell_1"``, ``"<tissue_name>_Cell_2"``, ... and a
        column ``tissue_name`` is added. The ids are the names of the cells
        (``cells.obs_names``), so with a different tissue name for each tissue, cells of
        several tissues keep distinct names when their AnnData objects are joined later
        (eg ``anndata.concat``), and each cell records its tissue. None (default): ids
        ``"Cell_1"``, ``"Cell_2"``, ..., no column.
    source_image
        The image the polygons' coordinates refer to (the original image: the full slide,
        or a CosMx FOV image), path or file name. Only the file name is recorded, in a
        column ``source_image`` (a full path would reveal the folders of whoever made the
        data, eg in a repository package). None (default): no column.

    Returns
    -------
    GeoDataFrame
        Columns ``'geometry'``, ``'id'`` (``"Cell_1"``, ... or ``"<tissue_name>_Cell_1"``, ...),
        ``'name'`` (the polygon names, eg the ImageJ ROI names), any extra fields, and
        ``'tissue_name'`` / ``'source_image'`` if given. All columns except ``geometry`` and
        ``id`` travel with the bins and cells (:func:`assign_bins_to_polygons`,
        :func:`aggregate_counts_by_polygon`, :func:`aggregate_transcripts_by_polygon`):
        every cell carries its tissue and image in ``cells.obs``.
    """
    if tissue_name is not None and not (isinstance(tissue_name, str) and tissue_name.strip()):
        raise ValueError(f"tissue_name must be a non-empty text, not {tissue_name!r}")
    kept = [entry for entry in polygons if entry[1] is not None]
    n_missing = len(polygons) - len(kept)
    if n_missing:
        logger.warning("%d polygon(s) were None and were excluded.", n_missing)

    gdf = gpd.GeoDataFrame(geometry=[entry[1] for entry in kept])
    prefix = "Cell_" if tissue_name is None else f"{tissue_name}_Cell_"
    gdf["id"] = [f"{prefix}{i + 1}" for i in range(len(gdf))]
    gdf["name"] = [entry[0] for entry in kept]
    n_extra = max((len(entry) - 2 for entry in kept), default=0)
    if field_names is None:
        field_names = [f"field_{k + 1}" for k in range(n_extra)]
    elif len(field_names) != n_extra:
        raise ValueError(
            f"{len(field_names)} field_names given, but the tuples have {n_extra} "
            "field(s) after the polygon."
        )
    reserved = {"geometry", "id", "name"}
    reserved |= {"tissue_name"} if tissue_name is not None else set()
    reserved |= {"source_image"} if source_image is not None else set()
    if clash := reserved & set(field_names):
        raise ValueError(f"field_names {sorted(clash)} are reserved; choose other names.")
    for k, field in enumerate(field_names):
        gdf[field] = [entry[2 + k] if len(entry) > 2 + k else None for entry in kept]
    if tissue_name is not None:
        gdf["tissue_name"] = tissue_name
    if source_image is not None:
        gdf["source_image"] = as_path(source_image).name
    return gdf


# ----------------------------------------------------------------------
# ImageJ ROIs out
# ----------------------------------------------------------------------


# How many names to list in a warning before "...".
_MAX_NAMES_IN_WARNING = 10


def polygons_to_imagej_rois(
    polygons,
    output_name: PathLike,
    *,
    subdir: PathLike = ROIS_SUBDIR,
    name_column: str = "id",
    offset_rois_to_crop: PathLike | None = None,
    crops_subdir: PathLike = CROPS_SUBDIR,
    points=None,
) -> Path:
    """Save polygons as an ImageJ ROI .zip file (one polygon ROI per polygon).

    The file can be opened in ImageJ/Fiji (ROI Manager > More > Open) on top of the image
    the polygons belong to, or read back with :func:`load_polys_from_roi`.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon)`` tuples (e.g. from :func:`load_polys_from_roi`,
        :func:`correct_polygons` or :func:`resolve_overlaps`), or a GeoDataFrame (e.g. from
        ``polygons_to_geodataframe``; ROI names are taken from ``name_column``).
    output_name
        Name of the file to write, e.g. ``"rois.zip"`` (``.zip`` is added if missing).
    subdir
        Folder to save in, inside the project directory (created if missing). Default
        ``"ROIs"``, where :func:`load_polys_from_roi` looks too.
    name_column
        Only for a GeoDataFrame: the column holding the ROI names. Default ``"id"``.
    offset_rois_to_crop
        Crop the ROIs should line up with, e.g. ``"slide_cropped (1200 x 3400).tif"``.
        Use this for polygons in original-image coordinates (after
        :func:`to_original_coordinates`): the crop's offset is subtracted, looked up as in
        :func:`to_original_coordinates`. None (default) writes the coordinates unchanged.
    crops_subdir
        Folder of the crop manifest, used with ``offset_rois_to_crop``. Default
        ``"processed microscopy images"``.
    points
        Optional ``(name, Point)`` tuples written to the same file as point ROIs, eg nuclei
        with the areas they fill (as :func:`points_to_imagej_rois` writes them; shifted with
        ``offset_rois_to_crop`` too). Read back with :func:`load_points_from_roi`.

    Returns
    -------
    pathlib.Path
        The file that was written.

    Notes
    -----
    * Coordinates are rounded to whole pixels (an info message says so on every export), so
      the file reads back exactly with :func:`load_polys_from_roi`. (Sub-pixel ROIs written
      with ``roifile`` are not read correctly by the ``read_roi`` package that function
      uses.) A polygon whose rounded outline would be invalid (eg touching itself where two
      vertices half a pixel apart round to the same pixel, as with cells traced along pixel
      edges), or that was invalid already, is repaired first: the rounded polygon made valid
      (the largest piece; a loop pinched off becomes a hole), its few new vertices rounded
      too, so it still meets its neighbours where it did. A polygon smaller than about a
      pixel is left out. Both are counted and named in the info message.
    * :func:`load_polys_from_roi` skips polygon ROIs with more than 1000 vertices by default
      (treated as freehand shapes; ``max_vertices``). Cells traced from a pixel mask
      (eg CosMx) usually read back with the default; for more, raise it or use
      ``max_vertices=None``.
    * A polygon made of several parts (MultiPolygon) is written as one ROI per part, named
      ``<name>_part1``, ``<name>_part2``, ... (as :func:`load_polys_from_roi` names the
      parts of composite ROIs).
    * A polygon with holes is written as a composite ROI (its outline and each hole as a
      closed path, in the directions ImageJ uses): ImageJ opens it with its holes, and
      ``load_polys_from_roi(..., keep_holes=True)`` reads it back as written.
    * Missing or empty polygons are skipped, with a warning.
    * Repeated names get a suffix (``-2``, ``-3``, ...); ``/`` and ``\\`` in names are
      replaced by ``_``.
    """
    pairs = _named_polygons(polygons, name_column)
    if offset_rois_to_crop is not None:
        x_offset, y_offset = _get_crop_offset(offset_rois_to_crop, crops_subdir)
        pairs = [
            (name, None if poly is None else translate(poly, xoff=-x_offset, yoff=-y_offset))
            for name, poly in pairs
        ]
        logger.info(
            "Shifted polygons by x=%d, y=%d to match %s.", -x_offset, -y_offset, offset_rois_to_crop
        )

    name = as_path(output_name)
    if name.suffix.lower() != ".zip":
        name = name.with_name(name.name + ".zip")
    path = _output_file(name, subdir)

    skipped, adjusted, too_small, with_holes, renamed = [], [], [], [], []
    used_names: set[str] = set()
    n_written = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, poly in pairs:
            name = str(name).replace("/", "_").replace("\\", "_")
            if poly is None or poly.is_empty:
                skipped.append(name)
                continue
            parts = list(poly.geoms) if isinstance(poly, MultiPolygon) else [poly]
            for i, part in enumerate(parts, start=1):
                part_name = f"{name}_part{i}" if len(parts) > 1 else name
                part, changed = _whole_pixel_polygon(part)
                if part is None:
                    too_small.append(part_name)
                    continue
                if changed:
                    adjusted.append(part_name)
                if part.interiors:
                    with_holes.append(part_name)  # written as a composite ROI
                unique_name = _unique_name(part_name, used_names)
                if unique_name != part_name:
                    renamed.append(part_name)
                zf.writestr(f"{unique_name}.roi", _polygon_roi_bytes(part, unique_name))
                n_written += 1
        if points is not None:
            n_written += _write_point_rois(
                zf, points, offset_rois_to_crop, crops_subdir, used_names
            )

    _warn_names(skipped, "polygon(s) were missing or empty and were skipped")
    _log_rounding(adjusted, too_small)
    if with_holes:
        logger.info(
            "%d polygon(s) with holes written as composite ROIs (outline and holes).",
            len(with_holes),
        )
    _warn_names(renamed, "ROI name(s) were repeated and got a suffix (-2, -3, ...)")
    logger.info("Saved %d ROIs to %s", n_written, path)
    return path


def points_to_imagej_rois(
    points,
    output_name: PathLike,
    *,
    subdir: PathLike = ROIS_SUBDIR,
    offset_rois_to_crop: PathLike | None = None,
    crops_subdir: PathLike = CROPS_SUBDIR,
) -> Path:
    """Save points (eg nuclei) as an ImageJ ROI .zip file: one point ROI per point.

    The file opens in ImageJ/Fiji (ROI Manager > More > Open) and reads back with
    :func:`load_points_from_roi`, under the same names. To write points and polygons (eg the
    areas they fill) into one file, use ``polygons_to_imagej_rois(areas, ..., points=points)``.

    Parameters
    ----------
    points
        ``(name, Point)`` tuples (more fields are ignored).
    output_name, subdir, offset_rois_to_crop, crops_subdir
        As in :func:`polygons_to_imagej_rois`.

    Returns
    -------
    pathlib.Path
        The file that was written.

    Notes
    -----
    Positions are rounded to whole pixels, as ImageJ ROIs are read back (an info message
    says so).
    """
    name = as_path(output_name)
    if name.suffix.lower() != ".zip":
        name = name.with_name(name.name + ".zip")
    path = _output_file(name, subdir)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        n = _write_point_rois(zf, points, offset_rois_to_crop, crops_subdir, set())
    logger.info("Saved %d point ROIs to %s", n, path)
    return path


def _write_point_rois(zf, points, offset_rois_to_crop, crops_subdir, used_names):
    """Write ``points`` into the open zip ``zf`` as point ROIs (whole pixels); their count."""
    x_offset = y_offset = 0
    if offset_rois_to_crop is not None:
        x_offset, y_offset = _get_crop_offset(offset_rois_to_crop, crops_subdir)
    renamed, n = [], 0
    for entry in points:
        name, point = str(entry[0]).replace("/", "_").replace("\\", "_"), entry[1]
        if point is None or point.is_empty:
            continue
        roi = roifile.ImagejRoi.frompoints(
            [[int(round(point.x - x_offset)), int(round(point.y - y_offset))]]
        )
        roi.roitype = roifile.ROI_TYPE.POINT
        unique = _unique_name(name, used_names)
        if unique != name:
            renamed.append(name)
        roi.name = unique
        zf.writestr(f"{unique}.roi", roi.tobytes())
        n += 1
    _warn_names(renamed, "point name(s) were repeated and got a suffix (-2, -3, ...)")
    if n:
        logger.info("%d point ROI(s) written, positions rounded to whole pixels.", n)
    return n


def _whole_pixel_polygon(polygon):
    """``polygon`` with whole-pixel coordinates, as written to an ImageJ ROI, and valid.

    Each vertex is rounded to the nearest whole pixel. Where that leaves the polygon invalid
    (eg its outline touching or crossing itself where two vertices half a pixel apart round to
    the same pixel; or the polygon was invalid already), the rounded polygon is repaired
    (``shapely.make_valid``; of several pieces the largest is kept, a loop pinched off by the
    outline becomes a hole), and the few new vertices the repair adds (where the outline
    crosses itself) are snapped to whole pixels too. The rounded vertices are kept, so the
    polygon still meets its neighbours where it did (snapping the whole polygon instead would
    round some vertices the other way and make it overlap them).

    Returns
    -------
    (polygon, adjusted)
        ``adjusted``: True when the rounded polygon had to be repaired. ``polygon`` is None
        when nothing is left (a polygon smaller than about a pixel).
    """

    def rounded(ring):
        return [(int(round(x)), int(round(y))) for x, y in ring.coords]

    def largest(geom):
        pieces = [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and g.area > 0]
        return max(pieces, key=lambda g: g.area) if pieces else None

    plain = Polygon(rounded(polygon.exterior), [rounded(r) for r in polygon.interiors])
    if plain.is_valid and plain.area > 0:
        return plain, False
    fixed = largest(shapely.make_valid(plain, method="structure"))
    for _ in range(3):  # new crossing vertices to whole pixels (once is nearly always enough)
        if fixed is None:
            return None, True
        coords = shapely.get_coordinates(fixed)
        if fixed.is_valid and np.array_equal(coords, np.round(coords)):
            return fixed, True
        fixed = largest(shapely.set_precision(fixed, 1.0))
    return (fixed, True) if fixed is not None and fixed.is_valid else (None, True)


def _log_rounding(adjusted, too_small):
    """The note given with every ImageJ ROI export: coordinates rounded to whole pixels."""
    notes = []
    if adjusted:
        notes.append(
            f"{len(adjusted)} polygon(s) snapped to the pixel grid so that they stay valid "
            f"({_names_text(adjusted)})"
        )
    if too_small:
        notes.append(
            f"{len(too_small)} polygon(s) smaller than a pixel left out ({_names_text(too_small)})"
        )
    logger.info(
        "ImageJ ROIs: coordinates rounded to whole (integer) pixel values%s.",
        "; " + "; ".join(notes) if notes else "",
    )


def _names_text(names):
    shown = ", ".join(str(n) for n in names[:_MAX_NAMES_IN_WARNING])
    return shown + (", ..." if len(names) > _MAX_NAMES_IN_WARNING else "")


# ----------------------------------------------------------------------
# Polygon files (GeoJSON)
# ----------------------------------------------------------------------


_GEOJSON_SUFFIXES = (".geojson", ".json")


def save_polys_to_geojson(
    polygons, output_name: PathLike, *, subdir: PathLike = POLYGONS_SUBDIR, field_names=None
) -> Path:
    """Save polygons to a GeoJSON file, with exact coordinates and any extra fields.

    Use it to keep polygons between sessions (e.g. after :func:`resolve_overlaps` or
    manual fixes with :func:`edit_polygons`) and read them back with
    :func:`load_polys_from_geojson`. Unlike an ImageJ ROI file, coordinates are stored exactly.
    GeoJSON also opens in QGIS and QuPath.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon)`` tuples, or tuples with more fields after the polygon,
        e.g. ``(name, Polygon, region, cell_type)``. Points can be included too (eg nuclei
        with the areas they fill): :func:`load_points_from_geojson` reads them back, and
        :func:`load_polys_from_geojson` sets them aside. A GeoDataFrame also works: the
        ``name`` column (else ``id``) gives the names and the other columns except ``id``
        are saved as fields.
    output_name
        Name of the file to write, e.g. ``"rois.geojson"``. ``.geojson`` is added unless
        the name ends in .geojson or .json.
    subdir
        Folder to save in, inside the project directory (created if missing). Default
        ``"Polygon files"``, where :func:`load_polys_from_geojson` looks too.
    field_names
        Names of the extra tuple fields, in order, e.g. ``["region", "cell_type"]``.
        Default: ``field_1``, ``field_2``, ... To save polygons read with
        :func:`load_polys_from_geojson` under their original names, read them with
        ``return_field_names=True`` and pass those names here.

    Returns
    -------
    pathlib.Path
        The file that was written.
    """
    if hasattr(polygons, "geometry") and hasattr(polygons, "columns"):
        name_column = "name" if "name" in polygons.columns else "id"
        if name_column not in polygons.columns:
            raise KeyError("A GeoDataFrame needs a 'name' or 'id' column with the polygon names.")
        extra = [c for c in polygons.columns if c not in ("id", "name", polygons.geometry.name)]
        rows = [
            (name, geom, *values)
            for name, geom, *values in zip(
                polygons[name_column],
                polygons.geometry,
                *(polygons[c] for c in extra),
                strict=True,
            )
        ]
        field_names = extra
    else:
        rows = [tuple(entry) for entry in polygons]
        n_extra = max((len(r) - 2 for r in rows), default=0)
        if field_names is None:
            field_names = [f"field_{k + 1}" for k in range(n_extra)]
        elif len(field_names) != n_extra:
            raise ValueError(
                f"{len(field_names)} field_names given, but the tuples have {n_extra} "
                "field(s) after the polygon."
            )
    if "name" in field_names:
        raise ValueError("'name' is reserved for the polygon name; rename that field.")

    features = []
    for name, geom, *values in rows:
        properties = {"name": _json_value(name)}
        properties.update(
            (field, _json_value(v)) for field, v in zip(field_names, values, strict=False)
        )
        features.append(
            {
                "type": "Feature",
                "properties": properties,
                "geometry": None if geom is None or geom.is_empty else mapping(geom),
            }
        )

    name = as_path(output_name)
    if name.suffix.lower() not in _GEOJSON_SUFFIXES:
        name = name.with_name(name.name + ".geojson")
    path = _output_file(name, subdir)
    with open(path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)
    n_points = sum(1 for f in features if f["geometry"] and f["geometry"]["type"] in _POINT_TYPES)
    logger.info(
        "Saved %d polygons%s to %s",
        len(features) - n_points,
        f" and {n_points} points" if n_points else "",
        path,
    )
    return path


def load_polys_from_geojson(
    file_name: PathLike,
    *,
    subdir: PathLike = POLYGONS_SUBDIR,
    return_field_names: bool = False,
):
    """Read polygons saved with :func:`save_polys_to_geojson` (or any GeoJSON polygon file).

    Also reads a plain JSON list of polygon records, ``{"name", "geometry", ...}``: the
    other keys of each record become extra fields, eg ``(name, Polygon, region)``.

    Parameters
    ----------
    file_name
        Name of the file, e.g. ``"rois.geojson"``.
    subdir
        Folder of the file, inside the project directory. Default ``"Polygon files"``,
        where :func:`save_polys_to_geojson` saves.
    return_field_names
        Also return the names of the extra fields, in tuple order, to save the polygons
        again under the same names: ``save_polys_to_geojson(polygons, ..., field_names=names)``.

    Returns
    -------
    list of tuples
        ``(name, Polygon)``, or ``(name, Polygon, field_1, field_2, ...)`` when the file
        has extra fields (in the order they were saved; missing values are None).
        Features without a "name" are named by their position: "1", "2", ...
        With ``return_field_names``: ``(polygons, field_names)``.
    """
    path = project_path(subdir, file_name)
    if not path.is_file():
        raise FileNotFoundError(f"Polygon file not found: {path}")
    with open(path) as f:
        data = json.load(f)
    records = _geojson_records(data, path)

    fields = []
    for props, _ in records:
        for key in props:
            if key != "name" and key not in fields:
                fields.append(key)

    polygons, n_points = [], 0
    for k, (props, geometry) in enumerate(records, start=1):
        if geometry and geometry.get("type") in _POINT_TYPES:
            n_points += 1  # read with load_points_from_geojson
            continue
        geom = shape(geometry) if geometry else None
        name = props.get("name", str(k))
        polygons.append((name, geom, *(props.get(field) for field in fields)))
    logger.info("Read %d polygons from %s", len(polygons), path)
    if n_points:
        logger.info(
            "%d point feature(s) left out: read them with load_points_from_geojson.", n_points
        )
    return (polygons, fields) if return_field_names else polygons


_POINT_TYPES = ("Point", "MultiPoint")


def load_points_from_geojson(
    file_name: PathLike,
    *,
    subdir: PathLike = POLYGONS_SUBDIR,
    return_field_names: bool = False,
):
    """Read the points of a GeoJSON file (eg nuclei), as :func:`load_polys_from_geojson`
    reads its polygons.

    Point features become ``(name, Point)`` tuples, with extra fields as there; a MultiPoint
    feature gives one point per position, named ``<name>_<k>``. Other features (eg the areas
    the points fill, saved in the same file by the editor) are left out: read them with
    :func:`load_polys_from_geojson`. Write points with :func:`save_polys_to_geojson` (it takes
    points too).

    Parameters
    ----------
    file_name, subdir, return_field_names
        As in :func:`load_polys_from_geojson` (default folder ``"Polygon files"``).

    Returns
    -------
    list of tuples
        ``(name, Point)``, or ``(name, Point, field_1, ...)`` when the file has extra fields.
        With ``return_field_names``: ``(points, field_names)``.
    """
    path = project_path(subdir, file_name)
    if not path.is_file():
        raise FileNotFoundError(f"Point file not found: {path}")
    with open(path) as f:
        data = json.load(f)
    records = [
        (props, geometry)
        for props, geometry in _geojson_records(data, path)
        if geometry and geometry.get("type") in _POINT_TYPES
    ]
    fields = []
    for props, _ in records:
        for key in props:
            if key != "name" and key not in fields:
                fields.append(key)
    points = []
    for k, (props, geometry) in enumerate(records, start=1):
        name = props.get("name", str(k))
        extra = tuple(props.get(field) for field in fields)
        geom = shape(geometry)
        if isinstance(geom, Point):
            points.append((name, geom, *extra))
        else:
            parts = list(geom.geoms)
            points += [(f"{name}_{i}", p, *extra) for i, p in enumerate(parts, start=1)]
    logger.info("Read %d points from %s", len(points), path)
    return (points, fields) if return_field_names else points


def points_from_table(table, *, x: str = "x", y: str = "y", name: str | None = None,
                      prefix: str = "point_"):  # fmt: skip
    """Points from a table of positions, eg nucleus centroids exported by another tool
    (Cellpose, StarDist, QuPath detections as CSV).

    Parameters
    ----------
    table
        A pandas DataFrame (eg ``pd.read_csv(...)``), or a dict of columns.
    x, y
        Columns of the positions, in the pixel coordinates of the image they belong to.
        Default ``"x"``, ``"y"``.
    name
        Column of the point names. None (default): ``prefix`` and a number, ``point_001``, ...
    prefix
        Name prefix without a name column. Default ``"point_"``.

    Returns
    -------
    list of (name, Point)
        One per row; rows without a position (missing or not a number) are left out, with a
        warning naming how many.
    """
    import pandas as pd

    df = pd.DataFrame(table)
    for column in (x, y) + ((name,) if name is not None else ()):
        if column not in df.columns:
            raise KeyError(f"Column '{column}' not found (columns: {list(df.columns)}).")
    xs = pd.to_numeric(df[x], errors="coerce").to_numpy(dtype=float)
    ys = pd.to_numeric(df[y], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    width = max(3, len(str(len(df))))
    names = (
        [str(v) for v in df[name]]
        if name is not None
        else [f"{prefix}{k:0{width}d}" for k in range(1, len(df) + 1)]
    )
    if not ok.all():
        warnings.warn(f"{int((~ok).sum())} row(s) without a position were left out.", stacklevel=2)
    points = [(names[i], Point(xs[i], ys[i])) for i in np.flatnonzero(ok)]
    logger.info("%d points from the table.", len(points))
    return points


def points_from_polygons(polygons, *, method: str = "centroid", name_column: str = "id"):
    """One point per polygon, named as the polygon: eg seeds to tile an area again with
    :func:`voronoi_cells` from cells segmented elsewhere (an instrument's segmentation, or
    traced cells).

    Parameters
    ----------
    polygons
        ``(name, Polygon)`` tuples (more fields are ignored), or a GeoDataFrame (names from
        ``name_column``, default ``"id"``).
    method
        ``"centroid"`` (default): the centre of mass, or, where it lies outside the polygon
        (a concave shape, eg a crescent), a point inside it (shapely's
        ``representative_point``), with a message counting them. ``"inside"``: always
        ``representative_point`` (inside, not necessarily central).

    Returns
    -------
    list of (name, Point)
        Missing or empty polygons are left out, with a warning naming them.
    """
    if method not in ("centroid", "inside"):
        raise ValueError(f"method must be 'centroid' or 'inside', not {method!r}")
    points, moved, missing = [], [], []
    for entry in _named_polygons(polygons, name_column):
        name, geom = entry[0], entry[1]
        if geom is None or geom.is_empty:
            missing.append(str(name))
            continue
        point = geom.centroid if method == "centroid" else geom.representative_point()
        if method == "centroid" and not geom.covers(point):
            point = geom.representative_point()
            moved.append(str(name))
        points.append((name, point))
    _warn_names(missing, "polygon(s) are missing or empty and gave no point")
    if moved:
        logger.info(
            "%d polygon(s) have their centre outside (concave shapes): a point inside used.",
            len(moved),
        )
    return points


def _geojson_records(data, path):
    """``[(properties, geometry)]`` from GeoJSON, or from a list of polygon records."""
    if isinstance(data, list):  # a plain list of polygon records: [{"name", "geometry", ...}, ...]
        if not all(isinstance(r, dict) and "geometry" in r for r in data):
            raise ValueError(f"{path}: a list, but not of records with a 'geometry'.")
        return [({k: v for k, v in r.items() if k != "geometry"}, r["geometry"]) for r in data]
    if data.get("type") == "FeatureCollection":
        features = data["features"]
    elif data.get("type") == "Feature":
        features = [data]
    else:
        raise ValueError(f"{path}: not a GeoJSON Feature or FeatureCollection.")
    return [(f.get("properties") or {}, f.get("geometry")) for f in features]


# ----------------------------------------------------------------------
# Cells from points (Voronoi)
# ----------------------------------------------------------------------


def voronoi_cells(
    points,
    areas,
    *,
    clean_areas: bool = False,
    overlap_method: str = "resolve_overlaps",
    overlap_options: dict | None = None,
    name_column: str = "id",
):
    """Cells from points: each area is divided among the points inside it (Voronoi).

    Within each area, every location goes to the nearest point inside that area, and the
    cell of each point is clipped to the area. Typical use: ImageJ point ROIs marking nuclei,
    and polygon ROIs outlining the tissue regions (eg a tissue layer) the cells fill::

        points = load_points_from_roi("RoiSet.zip")
        areas = load_polys_from_roi("RoiSet.zip", max_vertices=None)
        cells = voronoi_cells(points, areas, clean_areas=True)

    The result is a ``(name, Polygon)`` list like the one from :func:`load_polys_from_roi`, so
    :func:`to_original_coordinates`, :func:`check_polygons`, :func:`edit_polygons`,
    :func:`polygons_to_imagej_rois` etc. work on it unchanged.

    Parameters
    ----------
    points
        ``(name, Point)`` tuples, eg from :func:`load_points_from_roi`.
    areas
        ``(name, Polygon)`` tuples (more fields after the polygon are ignored), or a
        GeoDataFrame (names from ``name_column``). Areas should not overlap: cells of
        overlapping areas overlap too (a warning says so); see ``clean_areas``.
    clean_areas
        Clean the areas first, as ROI polygons are cleaned: holes removed (with a message
        naming the areas), :func:`correct_polygons` (orientation, self-intersections,
        near-duplicates), then their overlaps removed with ``overlap_method`` (without its
        plot). The points are then assigned to the cleaned areas. Default False: the areas
        are used as given.
    overlap_method
        With ``clean_areas``: ``"resolve_overlaps"`` (default: a fair split along the
        middle, an exact tiling) or ``"subdivide_overlaps"`` (each overlapping pair cut along
        its shared boundary).
    overlap_options
        Options for the ``overlap_method`` function, eg ``{"simplify_px": None}``
        (:func:`resolve_overlaps`), ``{"snap_tolerance": 0.1}`` or ``{"cut_points":
        "shared_point"}`` (:func:`subdivide_overlaps`).
    name_column
        Only for a GeoDataFrame of areas: the column with the area names. Default ``"id"``.

    Returns
    -------
    list of (str, shapely.geometry.Polygon)
        One cell per point inside an area, named ``<area>_<point>``, area by area. The cells of
        an area cover it exactly, without overlaps.

    Notes
    -----
    * Each point belongs to the first area that contains it (points on an area's border
      count as inside). Points outside every area get no cell, and areas without points
      give no cells; both are reported in a warning.
    * An area with a single point becomes one cell.
    * In a concave area (eg a U shape), the part of the area nearest to a point can be cut
      off from the point by the area's border, so its cell would be in two pieces. A cut-off
      piece is removed from that cell and shared among the neighbouring cells it touches,
      each part going to the nearest of their points, so every cell is one polygon around
      its point. A part that touches no cell is left out (a warning gives its area).
    """
    if overlap_method not in _OVERLAP_METHODS:
        raise ValueError(f"overlap_method must be one of {sorted(_OVERLAP_METHODS)}")
    areas = [(entry[0], entry[1]) for entry in _named_polygons(areas, name_column)]
    if not areas:
        _warn_empty("voronoi_cells", "list of areas")
        return []
    if clean_areas:
        areas = _clean_areas(areas, overlap_options, overlap_method)
    _warn_overlapping_areas(areas)

    found = _points_in_areas(points, areas)
    unique_points, members = found["unique"], found["members"]
    _warn_names(
        [str(n) for n, _ in found["repeated"]],
        "point(s) lie exactly on an earlier point and were left out",
    )
    _warn_names(found["outside"], "point(s) lie outside every area and got no cell")
    _warn_names(
        [str(n) for n, _ in found["in_several"]],
        "point(s) lie in more than one area; each went to the first one",
    )

    cells, empty, uncovered = [], [], []
    for i, (area_name, area) in enumerate(areas):
        if not members[i]:
            empty.append(str(area_name))
            continue
        area_cells, lost = _voronoi_in_area(members[i], area)
        cells += [(f"{area_name}_{point_name}", cell) for point_name, cell in area_cells]
        if lost > _AREA_OVERLAP_TOLERANCE:
            uncovered.append(f"{area_name} ({lost:.1f} px²)")
    _warn_names(empty, "area(s) contain no points and gave no cells")
    _warn_names(uncovered, "area(s) have parts that reach no cell; these parts were left out")
    logger.info("%d cells from %d points in %d areas.", len(cells), len(unique_points), len(areas))
    return cells


def _points_in_areas(points, areas):
    """Which area each point belongs to, as :func:`voronoi_cells` assigns them: a point at
    exactly the position of an earlier one is left out; each other point goes to the first
    area that covers it (its border counts as inside).

    ``points``: ``(name, Point, ...)`` entries; ``areas``: ``(name, Polygon)`` pairs. Returns
    a dict: ``unique`` (the points kept, as (name, Point)), ``repeated`` ((name, name of the
    earlier point)), ``members`` ({area index: [(name, Point)]}), ``outside`` (names) and
    ``in_several`` ((name, name of the area it went to)).
    """
    seen, repeated, unique_points = {}, [], []
    for entry in points:
        name, point = entry[0], entry[1]
        key = (point.x, point.y)
        if key in seen:
            repeated.append((name, seen[key]))
            continue
        seen[key] = name
        unique_points.append((name, point))
    members = {i: [] for i in range(len(areas))}
    outside, in_several = [], []
    if unique_points and areas:
        geoms = np.array([a if a is not None else Polygon() for _, a in areas], dtype=object)
        tree = shapely.STRtree(geoms)
        pts = np.array([p for _, p in unique_points], dtype=object)
        point_idx, area_idx = tree.query(pts, predicate="covered_by")
        hits = {}
        for k, i in zip(point_idx.tolist(), area_idx.tolist(), strict=True):
            hits.setdefault(k, []).append(i)
    else:
        hits = {}
    for k, (name, point) in enumerate(unique_points):
        found = sorted(hits.get(k, []))
        if not found:
            outside.append(str(name))
            continue
        if len(found) > 1:
            in_several.append((name, areas[found[0]][0]))
        members[found[0]].append((name, point))
    return {
        "unique": unique_points,
        "repeated": repeated,
        "members": members,
        "outside": outside,
        "in_several": in_several,
    }


def check_points(points, areas, *, name_column: str = "id"):
    """Problems of points (eg nuclei) and the areas they are to fill with Voronoi cells.

    What :func:`voronoi_cells` would report, as a table, eg to review them in
    :func:`edit_polygons` (``focus=``, with ``points=``): points outside every area (they
    get no cell), points at the same position as another (left out), points in more than
    one area (they go to the first), areas without points (no cells) and areas with a single
    point (the whole area becomes one cell).

    Parameters
    ----------
    points
        ``(name, Point)`` tuples, eg from :func:`load_points_from_roi`.
    areas
        ``(name, Polygon)`` tuples (more fields are ignored), or a GeoDataFrame (names from
        ``name_column``, default ``"id"``).

    Returns
    -------
    pandas.DataFrame
        One row per problem: ``polygon_1`` (the point or area), ``polygon_2`` (a second
        point, or the area a point went to), ``issue``, ``description``; the columns of
        :func:`check_polygons`. Empty if there is nothing to report.
    """
    import pandas as pd

    areas = [(entry[0], entry[1]) for entry in _named_polygons(areas, name_column)]
    found = _points_in_areas(points, areas)
    rows = []
    for name, earlier in found["repeated"]:
        rows.append((name, earlier, "duplicate_points",
                     f"at the same position as '{earlier}'; left out"))  # fmt: skip
    for name in found["outside"]:
        rows.append((name, "", "point_outside", "outside every area: gets no cell"))
    for name, area in found["in_several"]:
        rows.append((name, area, "point_in_several_areas",
                     f"in more than one area: goes to the first, '{area}'"))  # fmt: skip
    for i, (area, _) in enumerate(areas):
        n = len(found["members"][i])
        if n == 0:
            rows.append((area, "", "area_without_points", "no point inside: gives no cell"))
        elif n == 1:
            rows.append((area, found["members"][i][0][0], "area_one_point",
                         "one point: the whole area becomes one cell"))  # fmt: skip
    return pd.DataFrame(rows, columns=ISSUE_COLUMNS)


def _voronoi_in_area(members, area):
    """``(point name, cell)`` for the points in one area, and the area (px²) left uncovered.

    A cell clipped to a concave area can fall apart: its point's piece, and pieces cut off
    from the point by the area's border. A cut-off piece is removed from that cell and shared
    among the neighbouring cells it touches (each part to the nearest of their points); a
    part that touches no cell is dropped.
    """
    points = [pt for _, pt in members]
    if len(points) == 1:
        return [(members[0][0], area)], 0.0
    diagram = shapely.voronoi_polygons(MultiPoint(points), extend_to=area, ordered=True)
    main, cut_off = [], []
    for cell, point in zip(diagram.geoms, points, strict=True):
        pieces = _polygon_parts(cell.intersection(area))
        own = next(g for g in pieces if g.covers(point))
        main.append(own)
        cut_off += [g for g in pieces if g is not own]
    while cut_off:
        remaining = []
        for piece in cut_off:
            for part, k in _share_among_neighbours(piece, main, points):
                if k is None:
                    remaining.append(part)
                else:
                    main[k] = _merged(main[k], part)
        if len(remaining) == len(cut_off) and all(
            r.equals(c) for r, c in zip(remaining, cut_off, strict=True)
        ):
            break  # no piece touches any cell: give up on these
        cut_off = remaining
    lost = sum(p.area for p in cut_off)
    return [(name, cell) for (name, _), cell in zip(members, main, strict=True)], lost


def _polygon_parts(geom):
    parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
    return [g for g in parts if isinstance(g, Polygon) and not g.is_empty]


def _shared_border(a, b):
    return a.boundary.intersection(b.boundary).length


def _share_among_neighbours(piece, cells, points):
    """Split a cut-off ``piece`` among the cells it borders: ``[(part, cell index or None)]``.

    Each part goes to the nearest point among the bordering cells (a Voronoi split of the
    piece); a part that does not border its nearest point's cell goes to the bordering cell
    it shares the longest border with. None: the part borders no cell (yet).
    """
    neighbours = [k for k, cell in enumerate(cells) if _shared_border(piece, cell) > 0]
    if not neighbours:
        return [(piece, None)]
    if len(neighbours) == 1:
        return [(piece, neighbours[0])]
    split = shapely.voronoi_polygons(
        MultiPoint([points[k] for k in neighbours]), extend_to=piece, ordered=True
    )
    out = []
    for region, k in zip(split.geoms, neighbours, strict=True):
        for part in _polygon_parts(region.intersection(piece)):
            if _shared_border(part, cells[k]) > 0:
                out.append((part, k))
                continue
            length, best = max((_shared_border(part, cells[n]), n) for n in neighbours)
            out.append((part, best if length > 0 else None))
    return out


def _merged(cell, part):
    """``cell`` with ``part`` added; one polygon (parts that only touch at a point are left out)."""
    union = cell.union(part)
    if isinstance(union, Polygon):
        return union
    return max(_polygon_parts(union), key=lambda g: g.area)


# voronoi_cells(clean_areas=True): the options each overlap method takes there
_OVERLAP_METHODS = {
    "subdivide_overlaps": {"cut_points", "snap_tolerance"},
    "resolve_overlaps": {"close_gaps_px", "sample_spacing", "max_line_vertices", "simplify_px"},
}


def _clean_areas(areas, overlap_options, method="resolve_overlaps"):
    """Areas without holes, corrected, and without overlaps (for voronoi_cells)."""
    options = dict(overlap_options or {})
    unknown = set(options) - _OVERLAP_METHODS[method]
    if unknown:
        raise TypeError(f"overlap_options: unknown option(s) {sorted(unknown)}")
    with_holes = [str(n) for n, a in areas if isinstance(a, Polygon) and a.interiors]
    areas = [(n, Polygon(a.exterior) if isinstance(a, Polygon) else a) for n, a in areas]
    _warn_names(with_holes, "area(s) had holes, which were removed (only the outline is used)")
    areas = correct_polygons(areas)
    if method == "resolve_overlaps":
        return resolve_overlaps(areas, plot=False, **options)
    return subdivide_overlaps(areas, plot=False, **options)


# Overlaps of areas below this (px²) are rounding noise (as in check_polygons).
_AREA_OVERLAP_TOLERANCE = 1e-6


def _warn_overlapping_areas(areas):
    geoms = [a for _, a in areas]
    tree = STRtree(geoms)
    pairs, total = 0, 0.0
    for i, j in zip(*tree.query(geoms, predicate="intersects"), strict=True):
        if i < j:
            overlap = geoms[i].intersection(geoms[j]).area
            if overlap > _AREA_OVERLAP_TOLERANCE:
                pairs += 1
                total += overlap
    if pairs:
        warnings.warn(
            f"{pairs} pair(s) of areas overlap ({total:.1f} px² in total), so their cells will "
            "overlap too. Resolve the overlaps of the areas first, eg with clean_areas=True.",
            stacklevel=3,
        )


# ----------------------------------------------------------------------
# Helpers: files and ROI geometry
# ----------------------------------------------------------------------


def _composite_with_holes(roi_name, paths, max_path_vertices, too_long):
    """A composite ROI as ImageJ fills it (paths combined by exclusive or): its parts, with
    their holes, named ``<roi>_partN`` after the outer path (as without holes). Paths over
    ``max_path_vertices`` are left out and listed in ``too_long``."""
    rings, outer_index = [], {}
    for coords in paths:
        if max_path_vertices is not None and len(coords) > max_path_vertices:
            too_long.append(f"{roi_name}: an outline of {len(coords)} vertices")
            continue
        coords = _remove_duplicate_vertices([tuple(c) for c in coords])
        if len(coords) < 3:
            continue
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        if _is_ccw_on_screen(coords):  # an outer path: numbered as without keep_holes
            outer_index[len(rings)] = len(outer_index) + 1
        rings.append(coords)
    region = Polygon()
    for coords in rings:
        ring = Polygon(coords)
        if not ring.is_valid:
            ring = _polygonal_part(shapely.make_valid(ring, method="structure"))
        region = region.symmetric_difference(ring)
    parts = [p for p in shapely.get_parts(region) if isinstance(p, Polygon) and not p.is_empty]
    named, used = [], set()
    for part in parts:
        outline = Polygon(part.exterior)
        # the outer path this part's outline comes from (same shape)
        matches = (
            n
            for k, n in outer_index.items()
            if n not in used and Polygon(rings[k]).symmetric_difference(outline).area < 1e-6
        )
        number = next(matches, None)
        if number is None:
            number = max([*outer_index.values(), *used, 0]) + 1
        used.add(number)
        named.append((f"{roi_name}_part{number}", part))
    if len(named) == 1:  # one polygon with holes: its own name (as written)
        return [(roi_name, named[0][1])]
    return sorted(named, key=lambda entry: int(entry[0].rsplit("_part", 1)[1]))


def _read_roi_zip(filename, subdir):
    fullpath = project_path(subdir, filename)
    if not fullpath.is_file():
        folder = fullpath.parent
        if folder.is_dir():
            zips = [p.name for p in list_files(folder, (".zip",))]
            hint = f"Zip files in that folder: {zips}" if zips else "No .zip files in that folder."
        else:
            hint = f"The folder itself does not exist: {folder.resolve()}"
        raise FileNotFoundError(f"ROI file not found: {fullpath.resolve()}\n{hint}")
    # As read_roi.read_roi_zip, entry by entry, skipping files that are not ROIs (eg a zip
    # inside the zip, which read_roi cannot read).
    rois = {}
    with zipfile.ZipFile(fullpath) as archive:
        for entry in archive.namelist():
            if not entry.lower().endswith(".roi"):
                logger.warning(
                    "'%s' in %s is not an ImageJ ROI and was not read%s.",
                    entry,
                    fullpath.name,
                    " (a zip inside the zip: unzip it and read it separately)"
                    if entry.lower().endswith(".zip")
                    else "",
                )
                continue
            with archive.open(entry) as roi_file:
                rois.update(read_roi_file(roi_file))
    return rois


def _json_value(value):
    """Plain Python value for JSON (numpy scalars, NaN → None)."""
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:  # NaN
        return None
    return value


def _named_polygons(polygons, name_column):
    """``(name, geometry)`` pairs from a list of tuples or a GeoDataFrame."""
    if hasattr(polygons, "geometry") and hasattr(polygons, "columns"):
        if name_column not in polygons.columns:
            raise KeyError(
                f"Column '{name_column}' not found; choose the ROI-name column with "
                f"name_column=... (columns: {list(polygons.columns)})"
            )
        return list(zip(polygons[name_column], polygons.geometry, strict=True))
    return [(entry[0], entry[1]) for entry in polygons]  # extra fields are not used


def _unique_name(name: str, used: set[str]) -> str:
    unique, n = name, 1
    while unique in used:
        n += 1
        unique = f"{name}-{n}"
    used.add(unique)
    return unique


def _polygon_roi_bytes(polygon: Polygon, name: str) -> bytes:
    """One ImageJ ROI (whole-pixel coordinates), as bytes: a polygon ROI, or for a polygon
    with holes a composite ROI (the outline and each hole as a closed path, as ImageJ
    stores shapes combined with "subtract")."""
    coords = [(int(round(x)), int(round(y))) for x, y in polygon.exterior.coords[:-1]]
    roi = roifile.ImagejRoi.frompoints(coords)
    roi.roitype = roifile.ROI_TYPE.POLYGON
    roi.name = name
    if polygon.interiors:
        # ImageJ's shape path: 0 x y = move to, 1 x y = line to, 4 = close
        path = []
        for r, ring in enumerate([polygon.exterior, *polygon.interiors]):
            ring_coords = [(round(x), round(y)) for x, y in ring.coords]
            # the direction ImageJ stores: outline one way, holes the other (as read by
            # load_polys_from_roi, which tells them apart by it)
            if _is_ccw_on_screen(ring_coords) != (r == 0):
                ring_coords = ring_coords[::-1]
            ring_coords = ring_coords[:-1]
            path += [0, *ring_coords[0]]
            for x, y in ring_coords[1:]:
                path += [1, x, y]
            path.append(4)
        roi.roitype = roifile.ROI_TYPE.RECT  # how ImageJ stores composite (shape) ROIs
        roi.multi_coordinates = np.asarray(path, dtype=np.float32)
        roi.shape_roi_size = len(path)
        roi.n_coordinates = 0
    return roi.tobytes()


def _without_missing(polygons):
    """The entries with a polygon, and issue rows (``"empty"``) for those without one
    (None or empty), which are left out with a warning naming them."""
    kept, missing = [], []
    for entry in polygons:
        if entry[1] is None or entry[1].is_empty:
            missing.append((entry[0], "", "empty", "missing or empty polygon; left out"))
        else:
            kept.append(entry)
    _warn_names(
        [str(row[0]) for row in missing], "polygon(s) are missing or empty and were left out"
    )
    return kept, missing


def _warn_empty(function, what="polygon list"):
    """Warn that a function was given nothing to work on (it then returns at once)."""
    warnings.warn(f"{function}: the {what} is empty; nothing to do.", stacklevel=3)


def _warn_names(names, message):
    if not names:
        return
    shown = ", ".join(names[:_MAX_NAMES_IN_WARNING])
    more = ", ..." if len(names) > _MAX_NAMES_IN_WARNING else ""
    warnings.warn(f"{len(names)} {message}: {shown}{more}", stacklevel=3)


def _is_ccw_on_screen(coords) -> bool:
    """Whether a closed ring of (x, y) coordinates runs counterclockwise **as seen on the
    image** (y pointing down, as in ImageJ).

    Used when reading and writing ImageJ ROIs: to orient simple polygons and to tell
    outlines from holes in composite ROIs (ImageJ stores them in opposite directions).

    Shapely's ``is_ccw`` measures the same thing with y pointing up, so a ring that is
    counterclockwise here is clockwise to shapely, and the other way round. Both are
    consistent on their own side: the ROI reader and writer use this one,
    :func:`correct_polygons` and the rest use shapely's (it reverses each polygon read from
    ImageJ once, which does not change its shape). Kept as it is on purpose: changing the
    reader's direction would change what ``load_polys_from_roi`` returns.
    """
    area = 0.0
    for (x1, y1), (x2, y2) in zip(coords[:-1], coords[1:], strict=True):
        area += (x2 - x1) * (y2 + y1)
    return area > 0


def _remove_duplicate_vertices(coords):
    """Remove consecutive repeated vertices from a list of (x, y) coordinates."""
    if not coords:
        return []
    result = [coords[0]]
    for coord in coords[1:]:
        if coord != result[-1]:
            result.append(coord)
    return result


# ----------------------------------------------------------------------
# Overlaps between polygons
# ----------------------------------------------------------------------


def _find_intersections(poly1, poly2):
    """Find intersection areas and their intersection points between two Shapely Polygons.

    Return a list of dictionaries, with a Shapely polygon as 'overlap_polygon' and a list
    of Point objects as 'intersection_points'.
    """

    def handle_line(line, polygon):
        if line.within(polygon.boundary):
            return line.interpolate(line.length / 2)

        for endpoint in line.boundary.geoms:
            if endpoint.coords[0] in polygon.exterior.coords:
                return endpoint

        return None

    intersection = poly1.intersection(poly2)
    intersection_results = []

    if intersection.is_empty:
        return []

    if isinstance(intersection, Polygon):
        intersection_polygons = [intersection]
    elif isinstance(intersection, MultiPolygon):
        intersection_polygons = list(intersection.geoms)
    else:
        return []

    boundary_intersection = poly1.boundary.intersection(poly2.boundary)

    for inter_poly in intersection_polygons:
        raw_points = []

        if boundary_intersection.is_empty:
            intersection_points = []
        else:
            if boundary_intersection.geom_type == "MultiPoint":
                for pt in boundary_intersection.geoms:
                    if pt.within(inter_poly) or pt.touches(inter_poly):
                        raw_points.append(pt)

            elif boundary_intersection.geom_type == "Point":
                return []

            elif boundary_intersection.geom_type == "LineString":
                point_to_add = handle_line(boundary_intersection, inter_poly)
                if point_to_add:
                    raw_points.append(point_to_add)

            elif boundary_intersection.geom_type == "MultiLineString":
                for line in boundary_intersection.geoms:
                    point_to_add = handle_line(line, inter_poly)
                    if point_to_add:
                        raw_points.append(point_to_add)

            elif boundary_intersection.geom_type == "GeometryCollection":
                for geom in boundary_intersection.geoms:
                    if geom.geom_type == "Point":
                        if geom.within(inter_poly) or geom.touches(inter_poly):
                            raw_points.append(geom)
                    elif geom.geom_type == "MultiPoint":
                        for pt in geom.geoms:
                            if pt.within(inter_poly) or pt.touches(inter_poly):
                                raw_points.append(pt)
                    elif geom.geom_type == "LineString":
                        point_to_add = handle_line(geom, inter_poly)
                        if point_to_add:
                            raw_points.append(point_to_add)
                    elif geom.geom_type == "MultiLineString":
                        for line in geom.geoms:
                            point_to_add = handle_line(line, inter_poly)
                            if point_to_add:
                                raw_points.append(point_to_add)

            else:
                raw_points = []

        intersection_points = []
        for pt in raw_points:
            if not any(pt == unique for unique in intersection_points):
                intersection_points.append(pt)

        intersection_results.append(
            {"overlap_polygon": inter_poly, "intersection_points": intersection_points}
        )

    return intersection_results


def _split_and_filter_polygon(polygon: Polygon, splitter: LineString, reference: Polygon):
    """
    Splits a polygon with a LineString and retains only the largest resulting Polygon
    that is not fully contained within a given reference polygon.

    :param polygon: The input polygon (assumed valid, no holes).
    :param splitter: A LineString whose endpoints are on the polygon's boundary.
    :param reference: A reference polygon to compare containment.
    :return: The largest polygon not fully contained in `reference`, or None if all are contained.
    """
    result = split(polygon, splitter)

    split_polygons = [geom for geom in result.geoms if isinstance(geom, Polygon)]

    if not split_polygons:
        return None

    split_polygons.sort(key=lambda p: p.area, reverse=True)

    if split_polygons:
        return split_polygons[0]

    return None


ISSUE_COLUMNS = ["polygon_1", "polygon_2", "issue", "description"]

# Trimmed overlaps and dropped pieces smaller than this (px²) are geometric rounding noise
# and are not reported by subdivide_overlaps.
MIN_REPORTED_AREA = 1.0
CUT_POINT_METHODS = ("farthest", "shared_point")


def subdivide_overlaps(
    polygons,
    plot=True,
    *,
    return_issues=False,
    cut_points="farthest",
    snap_tolerance=None,
    figsize=(30, 30),
    y_direction="down",
):
    """Resolve overlaps between the polygons of one list.

    Each overlapping pair is cut along its shared boundary (a path through the overlap).
    If any overlap is left after that, which can happen with complex or jagged shapes,
    it is trimmed directly, so no pair stays overlapping. A polygon lying completely
    inside another is removed.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon)`` tuples, e.g. from :func:`correct_polygons`. Tuples
        with more fields after the polygon (e.g. from :func:`load_polys_from_geojson`)
        keep them. The list itself is not modified.
    plot
        Plot the resulting polygons at the end.
    return_issues
        Also return a table of the pairs where the boundary cut did not work as intended
        (see below). Pass it to :func:`edit_polygons` to inspect and fix them.
    cut_points
        How the two end points of the cut are chosen when the outlines of an overlap
        cross in more than two points:

        * ``"farthest"`` (default): the two crossing points farthest apart; such an
          overlap is always cut.
        * ``"shared_point"``: from the one crossing point that lies on both polygons
          (a shared vertex), and the crossing point outside both polygons
          farthest from it. If there is no such single point, no boundary cut is made
          (the overlap is then trimmed, see ``"trimmed"`` below).

        In both cases, pairs where no single shared point exists are reported as
        ``"complex_intersection"``.
    snap_tolerance
        Distance in pixels (e.g. ``0.01``). If given, each pair is cleaned up right after
        its overlap is resolved, before it is compared with further polygons: vertices of
        the two polygons closer together than this get exactly the same coordinates (an
        existing vertex, the first polygon's if it has one), and consecutive vertices that
        coincide are merged into one. This removes the nearly coinciding vertices and
        pinched outlines that cutting can leave. A polygon's clean-up is kept only if it
        stays valid and does not add overlap with the other polygon; slivers it pushes into
        earlier neighbours are trimmed at the end. None (default): no clean-up.
    figsize
        Size in inches of the plot made with ``plot=True``. Default (30, 30).
    y_direction
        Direction of y in that plot: ``"down"`` (default) as in ImageJ and image viewers,
        ``"up"`` upside down. Only the plot is turned, not the polygons.

    Returns
    -------
    polygons : list of (name, Polygon)
        The new list.
    issues : pandas.DataFrame
        Only with ``return_issues=True``. One row per pair and problem, with columns
        ``polygon_1``, ``polygon_2``, ``issue`` and ``description``. Issues:

        * ``"contained"``: polygon_1 lay completely inside polygon_2 and was removed;
        * ``"pieces_dropped"``: polygon_2 split polygon_1 into several pieces; only the
          largest piece was kept;
        * ``"complex_intersection"``: the outlines cross in more than two points and no
          single shared point was found (the description says why and
          how the pair was cut, depending on ``cut_points``);
        * ``"intersection_failed"``: the overlap could not be analysed (irregular shapes);
        * ``"no_cut_points"``: the outlines did not cross in exactly two usable points,
          so no boundary cut was made;
        * ``"straight_cut"``: no path through the overlap was found; a straight cut was
          used instead;
        * ``"cut_rejected"``: the cut did not give two polygons and was not applied;
        * ``"trimmed"``: overlap left after cutting was removed from one polygon directly;
        * ``"empty"``: polygon_1 was missing (None) or empty and was left out;
        * ``"invalid"``, ``"overlap"``: final check of the result (should not occur).

        A summary is logged in any case, and each complex intersection and straight cut
        is also reported as it happens.
    """
    if snap_tolerance is not None and not snap_tolerance > 0:
        raise ValueError("snap_tolerance must be a positive distance in pixels, or None")
    if cut_points not in CUT_POINT_METHODS:
        raise ValueError(f"cut_points must be one of {CUT_POINT_METHODS}, not {cut_points!r}")
    _check_y_direction(y_direction)
    with_holes = [str(e[0]) for e in polygons if isinstance(e[1], Polygon) and e[1].interiors]
    _warn_names(
        with_holes,
        "polygon(s) have holes, which subdivide_overlaps does not handle (use resolve_overlaps, "
        "or correct_polygons without keep_holes)",
    )
    polygons, missing = _without_missing(polygons)
    if len(polygons) == 0:
        if not missing:  # (only missing polygons: already said so)
            _warn_empty("subdivide_overlaps")
        issues_df = pd.DataFrame(missing, columns=ISSUE_COLUMNS)
        return ([], issues_df) if return_issues else []
    # One working copy, made once: every cut below is written back into it in place, so
    # each pair is compared with the results of all earlier pairs. Only the caller's own
    # list is left unchanged.
    result = list(polygons)
    overlap_results = []
    issues = list(missing)
    snap_stats = {"pairs": 0, "vertices": 0}

    def report(name_a, name_b, issue, description):
        issues.append((name_a, name_b, issue, description))

    i = 0
    while i < len(result):
        name1, poly1 = result[i][:2]
        j = i + 1
        while j < len(result):
            name2, poly2 = result[j][:2]

            if not poly1.intersects(poly2):
                j += 1
                continue

            poly1_minus_poly2 = poly1.difference(poly2)
            poly2_minus_poly1 = poly2.difference(poly1)

            if poly1_minus_poly2.is_empty:
                logger.info(
                    "Polygon '%s' is fully contained in '%s', removing '%s'.", name1, name2, name1
                )
                report(name1, name2, "contained", f"'{name1}' lay inside '{name2}' and was removed")
                del result[i]
                i -= 1  # the next polygon moved into position i
                break

            if poly2_minus_poly1.is_empty:
                logger.info(
                    "Polygon '%s' is fully contained in '%s', removing '%s'.", name2, name1, name2
                )
                report(name2, name1, "contained", f"'{name2}' lay inside '{name1}' and was removed")
                del result[j]
                continue

            overlap_area = poly1.intersection(poly2)
            if isinstance(poly1_minus_poly2, MultiPolygon):
                pieces = sorted(poly1_minus_poly2.geoms, key=lambda p: p.area)
                dropped = sum(p.area for p in pieces[:-1])
                if dropped >= MIN_REPORTED_AREA:
                    report(
                        name1,
                        name2,
                        "pieces_dropped",
                        f"'{name2}' split '{name1}' into {len(pieces)} pieces; "
                        f"{dropped:.1f} px² outside the largest piece were dropped",
                    )
                poly1_minus_poly2 = pieces[-1]
                poly1 = poly1_minus_poly2.union(overlap_area).buffer(0)
                result[i] = (name1, poly1, *result[i][2:])

            if isinstance(poly2_minus_poly1, MultiPolygon):
                pieces = sorted(poly2_minus_poly1.geoms, key=lambda p: p.area)
                dropped = sum(p.area for p in pieces[:-1])
                if dropped >= MIN_REPORTED_AREA:
                    report(
                        name2,
                        name1,
                        "pieces_dropped",
                        f"'{name1}' split '{name2}' into {len(pieces)} pieces; "
                        f"{dropped:.1f} px² outside the largest piece were dropped",
                    )
                poly2_minus_poly1 = pieces[-1]
                poly2 = poly2_minus_poly1.union(overlap_area).buffer(0)
                result[j] = (name2, poly2, *result[j][2:])

            try:
                overlaps = _find_intersections(poly1, poly2)
            except Exception:
                logger.warning(
                    "Could not compute the overlap of '%s' and '%s' (irregular polygons?).",
                    name1,
                    name2,
                )
                report(name1, name2, "intersection_failed", "the overlap could not be analysed")
                overlaps = []

            for overlap in overlaps:
                intersection_points = overlap["intersection_points"]
                overlap_poly = overlap["overlap_polygon"]
                have2points = True

                complex_reported = False

                if len(intersection_points) == 2:
                    Apoint, Bpoint = intersection_points
                elif len(intersection_points) > 2:
                    # The shared-point method is tried in both modes, so that the pairs it
                    # cannot handle are always reported.
                    try:
                        shared = _refine_intersection_points_shared_point(
                            intersection_points, poly1_minus_poly2, poly2_minus_poly1
                        )
                        reason = None
                    except Exception as err:  # any failure: reported, the pair cut otherwise
                        shared, reason = None, str(err) or type(err).__name__

                    if cut_points == "shared_point":
                        # Cut from the shared point; without one, no boundary cut (the
                        # overlap is trimmed directly below).
                        if shared is not None:
                            Apoint, Bpoint = shared
                        else:
                            have2points = False
                        handled = "no boundary cut was made"
                    else:
                        # The two crossing points farthest apart: always available.
                        Apoint, Bpoint = _refine_intersection_points(intersection_points)
                        handled = "cut between the two farthest crossing points instead"

                    if reason is not None:
                        logger.info(
                            "Complex intersection geometry for polygons '%s' and '%s' "
                            "(%d crossing points): %s; %s.",
                            name1,
                            name2,
                            len(intersection_points),
                            reason,
                            handled,
                        )
                        report(
                            name1,
                            name2,
                            "complex_intersection",
                            f"{len(intersection_points)} crossing points; {reason}; {handled}",
                        )
                        complex_reported = True
                else:
                    have2points = False

                if not have2points and not complex_reported:
                    report(
                        name1,
                        name2,
                        "no_cut_points",
                        f"the outlines cross in {len(intersection_points)} point(s); "
                        "no boundary cut was made",
                    )

                if have2points:
                    sectioning_curve = _find_path_in_polygon_bfs_with_subdivision(
                        overlap_poly, Apoint, Bpoint, max_subdivisions=5
                    )
                    if sectioning_curve is None:
                        report(
                            name1,
                            name2,
                            "straight_cut",
                            "no path through the overlap was found; cut along a straight line",
                        )
                        sectioning_curve = LineString([Apoint, Bpoint])
                        logger.info(
                            "Failed to find any path within 5 subdivisions for polygons "
                            "'%s' and '%s'; cut along a straight line.",
                            name1,
                            name2,
                        )

                    name1, poly1 = result[i][:2]
                    name2, poly2 = result[j][:2]

                    sectioning_curve = _extend_line_keep_vertices(sectioning_curve)

                    newpoly1 = _split_and_filter_polygon(poly1, sectioning_curve, overlap_poly)
                    newpoly2 = _split_and_filter_polygon(poly2, sectioning_curve, overlap_poly)

                    # only accept the cut if both sides produced a real polygon
                    if newpoly1 is not None and newpoly2 is not None:
                        result[i] = (name1, newpoly1, *result[i][2:])
                        result[j] = (name2, newpoly2, *result[j][2:])
                    else:
                        report(
                            name1,
                            name2,
                            "cut_rejected",
                            "the cut did not give two polygons and was not applied",
                        )

                    _update_or_append_result(
                        overlap_results,
                        name1,
                        name2,
                        poly1,
                        poly2,
                        newpoly1,
                        newpoly2,
                        overlap,
                        sectioning_curve,
                    )

            # Guaranteed fallback: if any overlap is left for this pair,
            # remove it directly.
            name1, poly1 = result[i][:2]
            name2, poly2 = result[j][:2]
            left_over = poly1.intersection(poly2).area
            if left_over > 1e-9:
                new1, new2 = _resolve_overlap_directly(poly1, poly2)
                if left_over >= MIN_REPORTED_AREA:
                    trimmed = name1 if not new1.equals(poly1) else name2
                    report(
                        name1,
                        name2,
                        "trimmed",
                        f"{left_over:.1f} px² of overlap left after cutting was removed from "
                        f"'{trimmed}'",
                    )
                poly1, poly2 = new1, new2  # later pairs continue from the trimmed poly1
                result[i] = (name1, poly1, *result[i][2:])
                result[j] = (name2, poly2, *result[j][2:])

            if snap_tolerance is not None:
                new1, new2, n_removed = _snap_pair(poly1, poly2, snap_tolerance)
                if new1 is not poly1 or new2 is not poly2:
                    poly1, poly2 = new1, new2
                    result[i] = (name1, poly1, *result[i][2:])
                    result[j] = (name2, poly2, *result[j][2:])
                    snap_stats["pairs"] += 1
                    snap_stats["vertices"] += n_removed

            j += 1
        i += 1

    if snap_tolerance is not None:
        # Snapping a pair can push a sliver (hundredths of a pixel) into a neighbour that
        # was processed earlier: trim what is left, as for any pair.
        names = [entry[0] for entry in result]
        left = check_polygons(result, max_vertices=None)
        for row in left[left["issue"] == "overlap"].itertuples(index=False):
            a, b = names.index(row.polygon_1), names.index(row.polygon_2)
            new_a, new_b = _resolve_overlap_directly(result[a][1], result[b][1])
            new_a, new_b, _ = _snap_pair(new_a, new_b, snap_tolerance)  # tidy the trim's cut
            result[a] = (row.polygon_1, new_a, *result[a][2:])
            result[b] = (row.polygon_2, new_b, *result[b][2:])
        logger.info(
            "subdivide_overlaps: snapping merged %d vertices in %d pairs; %d sliver(s) "
            "between earlier neighbours trimmed.",
            snap_stats["vertices"],
            snap_stats["pairs"],
            int((left["issue"] == "overlap").sum()),
        )

    # Final check of the result (the steps above should leave nothing to report).
    final = check_polygons(result, max_vertices=None)
    final = final[final["issue"].isin(["invalid", "overlap", "multipart", "empty"])]
    issues_df = pd.concat([pd.DataFrame(issues, columns=ISSUE_COLUMNS), final], ignore_index=True)
    if issues_df.empty:
        logger.info("subdivide_overlaps: all overlaps were cut along their shared boundary.")
    else:
        counts = ", ".join(f"{n} {k}" for k, n in issues_df["issue"].value_counts().items())
        n_pairs = len(issues_df[["polygon_1", "polygon_2"]].drop_duplicates())
        logger.info(
            "subdivide_overlaps: %d pair(s) needed a fallback or removal (%s). "
            "Use return_issues=True to list them.",
            n_pairs,
            counts,
        )

    if plot:
        _plot_polygons(result, figsize=figsize, y_direction=y_direction)
    if return_issues:
        return result, issues_df
    return result


def resolve_overlaps(
    polygons,
    plot=True,
    *,
    close_gaps_px: float | None = 0.5,
    sample_spacing: float = 0.5,
    max_line_vertices: int | None = 8,
    simplify_px: float | None = 0.5,
    return_issues: bool = False,
    figsize=(30, 30),
    y_direction="down",
):
    """Divide every overlap between the polygons that share it, all at once, as one would by hand.

    The default way of dividing overlaps (the alternative, :func:`subdivide_overlaps`, cuts
    each overlapping pair along its shared boundary, one pair after another). The
    area each polygon covers alone is never changed; only overlaps are divided. All
    polygons are handled together, so the result does not depend on their order, and
    neighbours share their borders exactly (a tiling). Gaps between polygons are kept (they
    may be true empty space); only enclosed gaps narrower than ``close_gaps_px`` are closed. Holes
    are kept (see ``keep_holes`` of :func:`load_polys_from_roi` and
    :func:`correct_polygons`), and a polygon inside another one's hole is left as it is.

    How an overlap of two polygons is divided:

    * Its outline has two sides: the stretch along polygon A's drawn outline and the stretch
      along B's (where the two outlines run together, that stretch is split at its middle).
      Normally each side is one stretch, between the two points where the outlines cross;
      the overlap is then divided along the **middle line between the two sides**, from one
      crossing point to the other, as one would by hand. The line is simplified to at most
      ``max_line_vertices`` vertices, staying inside the overlap.
    * When one polygon passes through the other (its side touches the overlap in two
      separate places, eg a cell drawn right across another, or up to its far edge),
      dividing would cut a polygon in two: the overlap goes whole to the polygon that would
      otherwise be cut. If both would be (a cross), to the one that keeps more; the other
      then loses its smaller cut-off part (reported as ``"pieces_dropped"``).

    Where three or more polygons overlap (a junction), each point goes to the polygon whose
    own area is nearest, so they meet in one point.

    Steps: (1) all outlines together
    cut the plane into pieces, each covered by one polygon (its own area), several (an
    overlap) or none (a gap); (2) narrow gaps are found; (3) each overlap piece, and each
    narrow gap between polygons, is divided as above (middle lines from
    a Voronoi diagram of points every ``sample_spacing`` px along the sides); (4) each
    polygon is put together from its pieces.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon)`` tuples (more fields after the polygon are kept), eg
        from :func:`correct_polygons`. The list itself is not modified.
    plot
        Plot the result.
    close_gaps_px
        Gaps between polygons up to this width (px; the largest circle that fits inside) are
        closed, if enclosed by the polygons (two or more around it): divided between them
        like an overlap, so no polygon loses any area. Gaps that open to the outside, wider
        gaps and holes (a gap inside one polygon) are kept. Default 0.5 (outlines traced a
        few tenths of a pixel apart). 0 or None: no gaps closed.
    sample_spacing
        Spacing (px) of the points along the polygons' own areas that decide where an
        overlap is divided. Smaller: a more exact middle line, slower. Default 0.5.
    max_line_vertices
        Most vertices of each dividing line (default 8): it is simplified as far as needed
        (Douglas-Peucker, a growing tolerance) while it stays inside the overlap; a line that
        cannot get that simple keeps the simplest form that stays inside. None: the line as
        found (many short pieces).
    simplify_px
        Afterwards, simplify all borders between cells with :func:`simplify_polygons` to this
        tolerance (px), neighbours' borders kept identical, outlines facing the outside or a
        gap kept as drawn. Default 0.5: the dividing lines are already simple, but where
        they meet the drawn outlines (junctions, outlines drawn almost on top of each other)
        many short pieces remain, which this removes. None: off.
    return_issues
        Also return a table of what needs a look (same columns as :func:`subdivide_overlaps`).
    figsize, y_direction
        Of the plot, as in :func:`subdivide_overlaps`.

    Returns
    -------
    polygons : list of (str, shapely.geometry.Polygon)
        In the original order; polygons that kept no area are left out.
    issues : pandas.DataFrame
        Only with ``return_issues=True``. Issues:

        * ``"contained"``: polygon_1 lay entirely inside other polygons (polygon_2: the one
          covering most of it), so it had no area of its own, and was removed;
        * ``"pieces_dropped"``: polygon_1 was cut in two (eg another polygon drawn right
          across it): its smaller part, area it covered alone, was left empty (parts under
          1 px² are only counted in the log);
        * ``"pieces_moved"``: a separate bit of overlap ended up with polygon_1 and was given
          to the neighbour next to it, polygon_2, one that kept a polygon (none left: the bit
          is left empty, polygon_2 blank; bits under 1 px², mostly at junctions, are only
          counted in the log);
        * ``"repaired_input"``: polygon_1 was invalid and was repaired first (use
          :func:`correct_polygons` beforehand);
        * ``"empty"``: polygon_1 was missing (None) or empty and was left out (with a
          warning);
        * ``"multipart_input"``: polygon_1 was made of several separate parts (a
          MultiPolygon, eg from a GeoJSON file of another program): only its largest part
          is kept, the others are left out (with a warning);
        * from the final check: ``"invalid"``, ``"overlap"``, ``"multipart"``, ``"empty"``.
    """
    if close_gaps_px is not None and close_gaps_px < 0:
        raise ValueError("close_gaps_px must be a width in pixels (0 or None: no gaps closed)")
    if not sample_spacing > 0:
        raise ValueError("sample_spacing must be a positive distance in pixels")
    _check_y_direction(y_direction)
    polygons, missing = _without_missing(polygons)
    if len(polygons) == 0:
        if not missing:  # (only missing polygons: already said so)
            _warn_empty("resolve_overlaps")
        issues_df = pd.DataFrame(missing, columns=ISSUE_COLUMNS)
        return ([], issues_df) if return_issues else []
    # Worked on in name order, so that ties are always broken the same way, whatever the
    # order of the list; returned in the original order.
    _warn_names(
        [str(e[0]) for e in polygons if isinstance(e[1], MultiPolygon)],
        "polygon(s) are made of several separate parts (MultiPolygon, eg from a GeoJSON file "
        "of another program); only the largest part of each is kept (issue "
        "'multipart_input')",
    )
    original = list(polygons)
    order = sorted(range(len(original)), key=lambda k: (str(original[k][0]), k))
    entries = [original[k] for k in order]
    names = [entry[0] for entry in entries]
    issues = list(missing)
    geoms = []
    for name, geom, *_ in entries:
        if geom is not None and not geom.is_empty and not geom.is_valid:
            geom = _polygonal_part(
                shapely.make_valid(geom, method="structure", keep_collapsed=False)
            )
            if isinstance(geom, MultiPolygon):
                geom = max(geom.geoms, key=lambda p: p.area)
            issues.append((name, "", "repaired_input", "invalid; repaired (largest piece kept)"))
        geoms.append(geom if geom is not None else Polygon())
    geoms = np.array(geoms, dtype=object)

    # 1. The pieces the outlines cut the plane into, and the polygons covering each
    tree = STRtree(geoms)
    linework = shapely.union_all(shapely.boundary(geoms[~shapely.is_empty(geoms)]))
    pieces, owners = _covered_pieces(linework, tree)
    own = _own_areas(pieces, owners, len(geoms))
    outlines = shapely.boundary(geoms)

    # 2. Narrow enclosed gaps: divided between the polygons around them, like overlaps
    gaps = _narrow_gaps(pieces, owners, tree, close_gaps_px) if close_gaps_px else {}

    # 3. How each overlap (or narrow gap) piece is divided, and the dividing lines
    rules, split_lines = {}, []
    for i, (piece, covering) in enumerate(zip(pieces, owners, strict=True)):
        if len(covering) > 1 or i in gaps:
            sharing = covering if len(covering) > 1 else gaps[i]
            rule, lines = _divide_piece(
                piece, sharing, own, outlines, sample_spacing, max_line_vertices,
                gap=i in gaps,
            )  # fmt: skip
            rules[i] = (rule, sharing)
            split_lines.extend(lines)
    first_pieces = pieces
    if split_lines:
        linework = shapely.union_all([linework, *split_lines])
        pieces, owners = _covered_pieces(linework, tree)

    # 4. Each piece to one polygon (by the rule of the overlap piece it lies in); each
    # polygon put together from its pieces
    reps = shapely.point_on_surface(pieces)
    parent = np.full(len(pieces), -1)
    face_idx, piece_idx = STRtree(first_pieces).query(reps, predicate="within")
    parent[face_idx] = piece_idx  # the overlap piece each final piece lies in
    assigned = np.full(len(pieces), -1)
    for i, covering in enumerate(owners):
        if len(covering) == 1:
            assigned[i] = covering[0]
            continue
        rule, sharing = rules.get(int(parent[i]), (None, covering))
        if len(covering) > 1:
            assigned[i] = _owner_by_rule(rule, reps[i], covering, own)
        elif rule is not None:  # in a narrow gap that is closed
            assigned[i] = _owner_by_rule(rule, reps[i], sharing, own)
    result_geoms, moved, dropped = _assemble(
        pieces, reps, owners, assigned, own, names, issues, len(geoms), inputs=geoms
    )

    result = []
    for k, entry in sorted(enumerate(entries), key=lambda pair: order[pair[0]]):
        geom = result_geoms[k]
        if geom is None or geom.is_empty:
            cover = [
                (shapely.area(shapely.intersection(geoms[k], geoms[m])), m)
                for m in tree.query(geoms[k], predicate="intersects")
                if m != k
            ]
            by = names[max(cover)[1]] if cover else ""
            issues.append(
                (entry[0], by, "contained", "no area of its own (inside other polygons); removed")
            )
            continue
        result.append((entry[0], orient(geom, sign=1.0), *entry[2:]))
    if simplify_px and result:
        result = simplify_polygons(result, tolerance_px=simplify_px, simplify_outer_edges=False)

    final = check_polygons(result, max_vertices=None)
    final = final[final["issue"].isin(["invalid", "overlap", "multipart", "empty"])]
    issues_df = pd.concat([pd.DataFrame(issues, columns=ISSUE_COLUMNS), final], ignore_index=True)
    crumbs = [part.area for _, _, part in moved]
    logger.info(
        "resolve_overlaps: %d -> %d polygons; %d overlap piece(s) divided; %d narrow enclosed "
        "gap(s) closed (close_gaps_px %s); %d separate bit(s) of overlap moved to a "
        "neighbour (%.1f px²) and %d cut-off part(s) left empty (%.1f px²; those of 1 px² or "
        "more are listed); %s.",
        len(entries),
        len(result),
        sum(1 for covering in owners if len(covering) > 1),
        len(gaps),
        close_gaps_px,
        len(crumbs),
        sum(crumbs),
        len(dropped),
        sum(dropped),
        ", ".join(f"{n} {k}" for k, n in issues_df["issue"].value_counts().items())
        or "nothing to report",
    )
    if plot:
        _plot_polygons(result, figsize=figsize, y_direction=y_direction)
    if return_issues:
        return result, issues_df
    return result


# Precision (px) of the fixed grid used to merge Voronoi cells.
_UNION_GRID = 1e-6


def _narrow_gaps(pieces, owners, tree, width):
    """{piece index: polygons around it} of the gaps (pieces covered by no polygon) at most
    ``width`` wide (the largest circle inside fits) and bordered by two or more polygons. A
    gap bordered by one polygon only (a hole) is left as it is."""
    candidates = [i for i, covering in enumerate(owners) if not covering]
    if not candidates:
        return {}
    radii = shapely.length(
        shapely.maximum_inscribed_circle(pieces[candidates], tolerance=width / 20)
    )
    gaps = {}
    for i, radius in zip(candidates, radii, strict=True):
        if 2 * radius > width:
            continue
        around = sorted(int(m) for m in tree.query(pieces[i], predicate="intersects"))
        if len(around) >= 2:
            gaps[i] = around
    return gaps


def _covered_pieces(linework, tree):
    """The faces of the noded linework, and for each the polygons covering it (indices)."""
    faces = np.array(shapely.get_parts(shapely.polygonize(shapely.get_parts(linework))))
    reps = shapely.point_on_surface(faces)
    face_index, geom_index = tree.query(reps, predicate="within")
    owners = [[] for _ in faces]
    for f, g in zip(face_index, geom_index, strict=True):
        owners[f].append(int(g))
    return faces, [sorted(o) for o in owners]


def _own_areas(pieces, owners, n):
    """For each polygon, the area it covers alone (union of its single-owner pieces)."""
    parts = [[] for _ in range(n)]
    for piece, covering in zip(pieces, owners, strict=True):
        if len(covering) == 1:
            parts[covering[0]].append(piece)
    return [shapely.coverage_union_all(p) if p else Polygon() for p in parts]


def _divide_piece(piece, covering, own, outlines, spacing, max_vertices, gap=False):
    """How an overlap piece is divided: (rule, dividing lines). Rules: ("sides", {owner:
    sides}) for the middle line between the two sides of a 2-polygon overlap, ("whole",
    owner) when it goes to one polygon, ("nearest", None) for the nearest own area."""
    if len(covering) == 2:
        a, b = covering
        sides = _piece_sides(piece, a, b, outlines, gap=gap)
        n_a, n_b = _significant(sides[a]), _significant(sides[b])
        if n_a == 1 and n_b == 1:
            lines = _middle_lines(piece, sides, spacing, max_vertices)
            if lines:
                return ("sides", sides), lines
        elif n_a >= 2 or n_b >= 2:
            return ("whole", _through_winner(a, b, n_a, n_b, own)), []
    lines = _division_lines(piece, covering, own, spacing)
    return ("nearest", None), [_simplify_inside(line, piece, max_vertices) for line in lines]


# A side's stretch counts as a separate contact (for "one polygon passes through the
# other") only if at least this long (px) and this fraction of the side's longest stretch:
# outlines often cross a few extra times right at an end of an overlap, leaving tiny bits.
_THROUGH_MIN_LENGTH = 2.0
_THROUGH_MIN_FRACTION = 1 / 3


def _significant(stretches):
    """Number of stretches of a side that are more than tiny bits."""
    if not stretches:
        return 0
    longest = max(line.length for line in stretches)
    limit = max(_THROUGH_MIN_LENGTH, _THROUGH_MIN_FRACTION * longest)
    return sum(1 for line in stretches if line.length >= limit) or 1


def _piece_sides(piece, a, b, outlines, gap=False, tolerance=1e-6):
    """The outline of a 2-polygon overlap piece as sides: ``{a: [lines], b: [lines]}``, the
    stretches next to each polygon's own area (a stretch on b's outline is a's side, and vice
    versa). Stretches on both outlines (the outlines run together) are split at their middle
    between the neighbouring sides; stretches on neither (another polygon's outline) are left
    out. Each side's stretches are counted separately when not connected."""
    sides = {a: [], b: []}
    for ring in [piece.exterior, *piece.interiors]:
        coords = np.asarray(ring.coords)
        segments = list(zip(coords[:-1], coords[1:], strict=True))
        if not segments:
            continue
        mids = shapely.points([(p + q) / 2 for p, q in segments])
        on_a = shapely.distance(mids, outlines[a]) < tolerance
        on_b = shapely.distance(mids, outlines[b]) < tolerance
        if gap:  # a gap: a stretch on a's outline is a's side
            on_a, on_b = on_b, on_a
        labels = [
            "both" if x and y else b if x else a if y else None
            for x, y in zip(on_a, on_b, strict=True)
        ]
        # runs of equal labels, around the ring
        runs = []
        for seg, lab in zip(segments, labels, strict=True):
            if runs and runs[-1][0] == lab:
                runs[-1][1].append(seg)
            else:
                runs.append([lab, [seg]])
        if len(runs) > 1 and runs[0][0] == runs[-1][0]:
            runs[0][1] = runs[-1][1] + runs[0][1]
            runs.pop()
        # stretches on both outlines: each half to the side next to it
        resolved = []
        for k, (lab, segs) in enumerate(runs):
            if lab != "both":
                resolved.append([lab, LineString([segs[0][0], *[q for _, q in segs]])])
                continue
            line = LineString([segs[0][0], *[q for _, q in segs]])
            half = line.length / 2
            first = substring(line, 0, half)
            second = substring(line, half, line.length)
            before, after = runs[k - 1][0], runs[(k + 1) % len(runs)][0]
            if before == after or None in (before, after) or "both" in (before, after):
                # between two stretches of the same side (eg a polygon drawn up to the other's
                # far edge): a separator, so the two stretches stay apart
                resolved.append(["separator", line])
                continue
            resolved.append([before, first])  # an end of the overlap: split at its middle
            resolved.append([after, second])
        # join neighbouring stretches of the same side; another polygon's outline (None) does
        # not separate them (eg at a junction), only the other side or a separator does
        resolved = [r for r in resolved if r[0] is not None] or resolved
        merged = []
        for lab, line in resolved:
            if merged and merged[-1][0] == lab:
                merged[-1][1] = shapely.line_merge(shapely.union(merged[-1][1], line))
            else:
                merged.append([lab, line])
        if len(merged) > 1 and merged[0][0] == merged[-1][0]:
            merged[0][1] = shapely.line_merge(shapely.union(merged[-1][1], merged[0][1]))
            merged.pop()
        for lab, line in merged:
            if lab in sides and not line.is_empty and line.length > tolerance:
                sides[lab].append(line)
    return sides


def _middle_lines(piece, sides, spacing, max_vertices):
    """The middle line between the two sides of a 2-polygon overlap (Voronoi edges between
    points along the two sides), clipped to the piece and simplified."""
    labels, points = [], []
    for owner, lines in sides.items():
        for line in lines:
            coords = shapely.get_coordinates(shapely.segmentize(line, spacing))
            points.append(coords)
            labels.extend([owner] * len(coords))
    coords = np.vstack(points)
    labels = np.asarray(labels)
    # points on both sides (where a shared stretch was split) belong to neither: left out,
    # so the middle line ends exactly there
    keys = [tuple(c) for c in coords.round(9)]
    seen = {}
    for key, lab in zip(keys, labels, strict=True):
        seen.setdefault(key, set()).add(lab)
    keep = np.array([len(seen[key]) == 1 for key in keys])
    coords, labels = coords[keep], labels[keep]
    coords, first = np.unique(coords, axis=0, return_index=True)
    labels = labels[first]
    x0, y0, x1, y1 = piece.bounds
    segments = _voronoi_borders(coords, labels, reach=4 * max(x1 - x0, y1 - y0, spacing))
    if not segments:
        return []
    middle = shapely.intersection(shapely.multilinestrings(segments), piece)
    middle = shapely.line_merge(middle) if not middle.is_empty else middle
    return [
        _simplify_inside(line, piece, max_vertices)
        for line in shapely.get_parts(middle)
        if isinstance(line, LineString) and line.length > 0
    ]


# How far (px) a simplified dividing line may leave its overlap piece.
_SIMPLIFY_SLACK = 0.1


def _simplify_inside(line, piece, max_vertices):
    """``line`` simplified (Douglas-Peucker, growing tolerance) while it stays inside
    ``piece`` (within 0.1 px): always up to a tolerance of a quarter of the piece's width,
    further (up to a third of it) until it has at most ``max_vertices`` vertices."""
    if max_vertices is None or line.is_empty:
        return line
    parts = list(shapely.get_parts(line))
    if len(parts) > 1:
        return shapely.multilinestrings(
            [_simplify_inside(p, piece, max_vertices) for p in parts if not p.is_empty]
        )
    width = 2 * piece.area / piece.length if piece.length else 0  # of a thin overlap
    easy = width / 4  # always simplified this far
    limit = width / 3  # never further: a larger tolerance can fold the line onto an edge
    if limit <= 0:
        return line
    # "inside" with a little slack: a hairline overlap (outlines drawn almost on top of each
    # other) could otherwise not be simplified at all
    inside = piece.buffer(_SIMPLIFY_SLACK)
    best = line
    tolerance = min(0.05, easy)
    while tolerance <= limit:
        simpler = shapely.simplify(line, tolerance, preserve_topology=False)
        if simpler.is_empty or not inside.covers(simpler):
            break
        best = simpler
        if tolerance >= easy and len(shapely.get_coordinates(best)) <= max_vertices:
            break
        tolerance = min(tolerance * 2, limit) if tolerance < limit else limit * 2
    return best


def _through_winner(a, b, n_a, n_b, own):
    """The polygon an overlap goes to whole when one polygon passes through the other: the
    one that would otherwise be cut in two (touches the overlap in several places); if both,
    the one that keeps more (the other loses less of its own area)."""
    if n_a >= 2 > n_b:
        return a
    if n_b >= 2 > n_a:
        return b

    def lost_if_loser(k):  # own area outside the largest part of k's own area
        parts = list(shapely.get_parts(own[k]))
        return sum(p.area for p in parts) - max((p.area for p in parts), default=0)

    return a if lost_if_loser(b) <= lost_if_loser(a) else b


def _owner_by_rule(rule, point, covering, own):
    """The polygon a piece of an overlap goes to, by its overlap piece's rule."""
    if rule is not None and rule[0] == "whole" and rule[1] in covering:
        return rule[1]
    if rule is not None and rule[0] == "sides":
        sides = rule[1]
        distances = {
            owner: min(shapely.distance(point, line) for line in lines)
            for owner, lines in sides.items()
            if lines and owner in covering
        }
        if distances:
            return min(distances, key=distances.get)
    return _nearest_own(point, covering, own)


def _division_lines(piece, covering, own, spacing):
    """Lines dividing an overlap piece among the polygons covering it, by the nearest own
    area: the edges of a Voronoi diagram of points along the own areas near the piece that
    separate points of different polygons, clipped to the piece."""
    # The own areas around the piece: within a rectangle around it, as large again on each
    # side (clipping to a rectangle is fast)
    x0, y0, x1, y1 = piece.bounds
    margin = max(x1 - x0, y1 - y0, spacing * 4)
    rect = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    points, labels = [], []
    for k in covering:
        if own[k].is_empty:
            continue
        edge = shapely.clip_by_rect(own[k].boundary, *rect)
        if edge.is_empty:
            continue
        coords = shapely.get_coordinates(shapely.segmentize(edge, spacing))
        points.append(coords)
        labels.extend([k] * len(coords))
    if len({*labels}) < 2:
        return []
    coords = np.vstack(points)
    coords, first = np.unique(coords, axis=0, return_index=True)
    labels = np.asarray(labels)[first]
    segments = _voronoi_borders(coords, labels, reach=4 * margin)
    if segments is None:  # too few points for scipy's Voronoi (rare): shapely's
        return _division_lines_shapely(piece, coords, labels, rect)
    if not segments:
        return []
    border = shapely.intersection(shapely.multilinestrings(segments), piece)
    return [] if border.is_empty else [border]


def _voronoi_borders(coords, labels, reach):
    """Segments of the Voronoi diagram of ``coords`` between points with different labels
    (infinite edges cut at distance ``reach``). None if the diagram cannot be computed."""
    from scipy.spatial import QhullError, Voronoi

    if len(coords) < 4:
        return None
    try:
        vor = Voronoi(coords)
    except QhullError:
        return None
    center = coords.mean(axis=0)
    segments = []
    for (p, q), ridge in zip(vor.ridge_points, vor.ridge_vertices, strict=True):
        if labels[p] == labels[q]:
            continue
        ridge = np.asarray(ridge)
        if (ridge >= 0).all():
            segments.append(vor.vertices[ridge])
            continue
        # An infinite edge: from its finite end, away from the points, perpendicular to p-q
        start = vor.vertices[ridge[ridge >= 0][0]]
        tangent = coords[q] - coords[p]
        tangent = tangent / np.linalg.norm(tangent)
        normal = np.array([-tangent[1], tangent[0]])
        middle = coords[[p, q]].mean(axis=0)
        direction = np.sign(np.dot(middle - center, normal)) * normal
        segments.append(np.array([start, start + direction * reach]))
    return segments


def _division_lines_shapely(piece, coords, labels, rect):
    """As _division_lines, with shapely's Voronoi cells merged per polygon (slower)."""
    cells = shapely.get_parts(
        shapely.voronoi_polygons(
            shapely.multipoints(coords), extend_to=shapely.box(*rect), ordered=True
        )
    )
    invalid = ~shapely.is_valid(cells)  # rare (nearly collinear points): repaired
    if invalid.any():
        cells[invalid] = [_polygonal_part(shapely.make_valid(c)) for c in cells[invalid]]
    lines = []
    for k in np.unique(labels):
        group = shapely.union_all(cells[labels == k], grid_size=_UNION_GRID)
        border = shapely.intersection(group.boundary, piece)
        if not border.is_empty:
            lines.append(border)
    return lines


def _nearest_own(point, covering, own):
    """The covering polygon whose own area is nearest to ``point`` (ties: the first)."""
    candidates = [k for k in covering if not own[k].is_empty]
    if not candidates:
        return covering[0]
    distances = [shapely.distance(point, own[k]) for k in candidates]
    return candidates[int(np.argmin(distances))]


def _other_input_part(inputs, k, part, kept):
    """True if ``part`` lies in another part of the multi-part input polygon ``k`` than the
    part ``kept`` (not a part cut off by an overlap)."""
    if inputs is None or not isinstance(inputs[k], MultiPolygon):
        return False
    point = part.representative_point()
    for input_part in inputs[k].geoms:
        if input_part.buffer(1e-9).covers(point):
            return not input_part.intersects(kept)
    return False


def _assemble(pieces, reps, owners, assigned, own, names, issues, n, inputs=None):
    """Each polygon from its pieces. Of several separate parts the largest is kept; another
    part that is only overlap goes to a neighbour covering it, one with area the polygon
    covered alone is left empty (``pieces_dropped``; ``multipart_input`` when it is another
    part of a multi-part input polygon, ``inputs``). Returns (polygons, moved parts, dropped
    areas)."""
    groups = [[] for _ in range(n)]
    for i, k in enumerate(assigned):
        if k >= 0:
            groups[k].append(i)
    result = [None] * n
    moved, dropped = [], []
    for k in range(n):
        if not groups[k]:
            continue
        geom = shapely.coverage_union_all(pieces[groups[k]])
        if isinstance(geom, MultiPolygon):
            parts = sorted(geom.geoms, key=lambda p: p.area, reverse=True)
            geom = parts[0]
            for part in parts[1:]:
                inside = [i for i in groups[k] if pieces[i].within(part.buffer(1e-9))]
                own_area = sum(pieces[i].area for i in inside if len(owners[i]) == 1)
                if own_area > 1e-9:
                    dropped.append(part.area)
                    if part.area < MIN_REPORTED_AREA:
                        continue  # crumbs: counted in the log only
                    if _other_input_part(inputs, k, part, geom):
                        issues.append(
                            (names[k], "", "multipart_input",
                             f"a separate part of {part.area:.1f} px² of the input was left "
                             "out (of a polygon in several parts, the largest is kept)")
                        )  # fmt: skip
                        continue
                    issues.append(
                        (names[k], "", "pieces_dropped",
                         f"cut off by another polygon: a part of {part.area:.1f} px² was "
                         "left empty")
                    )  # fmt: skip
                    continue
                others = sorted({m for i in inside for m in owners[i] if m != k})
                moved.append((k, others, part))
        result[k] = geom
    for k, others, part in moved:
        # to the nearest neighbour that kept a polygon
        alive = [m for m in others if result[m] is not None]
        target = _nearest_own(part.representative_point(), alive, own) if alive else -1
        if target >= 0:
            result[target] = shapely.union_all([result[target], part])
            if isinstance(result[target], MultiPolygon):
                result[target] = max(result[target].geoms, key=lambda p: p.area)
        if part.area < MIN_REPORTED_AREA:
            continue  # crumbs (mostly at junctions): counted in the log only
        issues.append(
            (
                names[k],
                names[target] if target >= 0 else "",
                "pieces_moved",
                f"a separate piece of {part.area:.1f} px² "
                + (f"given to '{names[target]}'" if target >= 0 else "left empty"),
            )
        )
    return result, moved, dropped


def check_polygons(polygons, *, max_vertices=MAX_POLYGON_VERTICES, overlap_tolerance=1e-6):
    """List problems in a polygon list: invalid shapes, overlaps, too many vertices, ...

    Use it to check polygons before continuing with the pipeline, e.g. after editing them
    with :func:`edit_polygons`. The result can be passed to :func:`edit_polygons` as
    ``focus`` to inspect each problem.

    Parameters
    ----------
    polygons
        List of ``(name, Polygon, ...)`` tuples, or a GeoDataFrame with an ``id`` column.
    max_vertices
        Report polygons with more vertices than this: :func:`load_polys_from_roi` skips
        them by default (after :func:`polygons_to_imagej_rois`). Default 1000, the loader's
        default. None: do not check.
    overlap_tolerance
        Overlaps smaller than this area (px²) are ignored (rounding noise).

    Returns
    -------
    pandas.DataFrame
        One row per problem, with columns ``polygon_1``, ``polygon_2`` (only for
        overlaps, else empty), ``issue`` and ``description``. Issues: ``"duplicate_name"``,
        ``"empty"``, ``"invalid"``, ``"multipart"``, ``"too_many_vertices"``,
        ``"overlap"``. An empty table means no problems were found.
    """
    if hasattr(polygons, "geometry") and hasattr(polygons, "columns"):
        pairs = list(zip(polygons["id"], polygons.geometry, strict=True))
    else:
        pairs = [(entry[0], entry[1]) for entry in polygons]
    if not pairs:
        _warn_empty("check_polygons")
        return pd.DataFrame(columns=ISSUE_COLUMNS)

    rows = []
    names = pd.Series([str(n) for n, _ in pairs])
    for name in names[names.duplicated()].unique():
        rows.append((name, "", "duplicate_name", f"the name '{name}' is used more than once"))

    geoms, geom_names = [], []
    for name, poly in pairs:
        if poly is None or poly.is_empty:
            rows.append((name, "", "empty", "missing or empty polygon"))
            continue
        if not poly.is_valid:
            rows.append((name, "", "invalid", explain_validity(poly)))
        if isinstance(poly, MultiPolygon):
            rows.append((name, "", "multipart", f"made of {len(poly.geoms)} separate parts"))
        elif max_vertices is not None and isinstance(poly, Polygon):
            n = len(poly.exterior.coords) - 1
            if n > max_vertices:
                rows.append(
                    (name, "", "too_many_vertices", f"{n} vertices (more than {max_vertices})")
                )
        geoms.append(poly)
        geom_names.append(name)

    if not geoms:  # every polygon missing or empty (reported above): no overlaps to look for
        return pd.DataFrame(rows, columns=ISSUE_COLUMNS)
    tree = STRtree(geoms)
    for a, b in zip(*tree.query(geoms, predicate="intersects"), strict=True):
        if a >= b:
            continue
        try:
            area = geoms[a].intersection(geoms[b]).area
        except Exception:  # invalid geometries: already reported as "invalid"
            continue
        if area > overlap_tolerance:
            rows.append((geom_names[a], geom_names[b], "overlap", f"overlap of {area:.1f} px²"))
    return pd.DataFrame(rows, columns=ISSUE_COLUMNS)


def _snap_pair(poly1, poly2, tolerance):
    """Snap nearly coinciding vertices of two polygons together; merge repeated vertices.

    Returns (new_poly1, new_poly2, number of vertices removed); unchanged polygons are
    returned as the same objects. A polygon keeps its old
    shape if snapping would make it invalid, leave it with fewer than 3 vertices, or add
    overlap between the two.
    """
    if not (isinstance(poly1, Polygon) and isinstance(poly2, Polygon)):
        return poly1, poly2, 0
    ring1 = np.asarray(poly1.exterior.coords)[:-1]
    ring2 = np.asarray(poly2.exterior.coords)[:-1]
    points = np.vstack([ring1, ring2])

    # Each vertex moves to the first vertex (poly1's before poly2's) within the tolerance.
    target = np.arange(len(points))
    for k, neighbours in enumerate(cKDTree(points).query_ball_point(points, tolerance)):
        target[k] = target[min(neighbours)] if min(neighbours) < k else k
    snapped = points[target]

    def rebuild(original, coords):
        keep = [0] + [
            k for k in range(1, len(coords)) if not np.array_equal(coords[k], coords[k - 1])
        ]
        coords = coords[keep]
        if len(coords) > 1 and np.array_equal(coords[0], coords[-1]):
            coords = coords[:-1]
        coords = _drop_flat_vertices(coords, tolerance)
        if len(coords) < 3:
            return original, 0
        new = Polygon(coords, holes=[r.coords for r in original.interiors])
        if not new.is_valid:
            return original, 0
        if np.array_equal(coords, np.asarray(original.exterior.coords)[:-1]):
            return original, 0  # nothing moved
        return new, len(original.exterior.coords) - 1 - len(coords)

    new1, removed1 = rebuild(poly1, snapped[: len(ring1)])
    new2, removed2 = rebuild(poly2, snapped[len(ring1) :])
    if new1 is poly1 and new2 is poly2:
        return poly1, poly2, 0
    if new1.intersection(new2).area > poly1.intersection(poly2).area + 1e-9:
        return poly1, poly2, 0  # snapping would create overlap: keep the old shapes
    return new1, new2, removed1 + removed2


def _drop_flat_vertices(coords, tolerance):
    """Remove vertices that lie within ``tolerance`` of the line through their two
    neighbours: needless points on a straight edge, and the tips of zero-width spikes
    (where the outline goes out and comes back along the same line)."""
    coords = np.asarray(coords, dtype=float)
    changed = True
    while changed and len(coords) > 3:
        changed = False
        for k in range(len(coords)):
            prev, v, nxt = coords[k - 1], coords[k], coords[(k + 1) % len(coords)]
            sides = [np.hypot(*(v - prev)), np.hypot(*(nxt - v)), np.hypot(*(nxt - prev))]
            longest = max(sides)
            if longest == 0:
                continue
            # height of the triangle (prev, v, nxt) over its longest side
            cross = (v[0] - prev[0]) * (nxt[1] - prev[1]) - (v[1] - prev[1]) * (nxt[0] - prev[0])
            if abs(cross) / longest < tolerance:
                coords = np.delete(coords, k, axis=0)
                changed = True
                break
    return coords


def _update_or_append_result(
    overlap_results, name1, name2, poly1, poly2, newpoly1, newpoly2, overlap_data, sectioning_curve
):
    """
    Update an existing entry in overlap_results if polygon_names=(name1, name2)
    is found. Otherwise, append a new entry.
    """
    existing_entry = None
    for entry in overlap_results:
        if entry["polygon_names"] == (name1, name2):
            existing_entry = entry
            break

    if existing_entry is None:
        overlap_results.append(
            {
                "polygon_names": (name1, name2),
                "polygons": (poly1, poly2),
                "new_polygons": (newpoly1, newpoly2),
                "overlap_polygon": [overlap_data["overlap_polygon"]],
                "intersection_points": [overlap_data["intersection_points"]],
                "curve": [sectioning_curve],
            }
        )
    else:
        existing_entry["new_polygons"] = (newpoly1, newpoly2)

        if not isinstance(existing_entry["overlap_polygon"], list):
            existing_entry["overlap_polygon"] = [existing_entry["overlap_polygon"]]
        existing_entry["overlap_polygon"].append(overlap_data["overlap_polygon"])

        if not isinstance(existing_entry["intersection_points"], list):
            existing_entry["intersection_points"] = [existing_entry["intersection_points"]]
        existing_entry["intersection_points"].append(overlap_data["intersection_points"])

        if not isinstance(existing_entry["curve"], list):
            existing_entry["curve"] = [existing_entry["curve"]]
        existing_entry["curve"].append(sectioning_curve)


# ----------------------------------------------------------------------
# Overlaps: cutting paths (graph search)
# ----------------------------------------------------------------------


def _get_all_vertices(geom):
    if geom.geom_type == "Polygon":
        return set(geom.exterior.coords)
    elif geom.geom_type == "MultiPolygon":
        verts = set()
        for part in geom.geoms:
            verts.update(part.exterior.coords)
        return verts
    return set()


def _resolve_overlap_directly(geom_a, geom_b):
    """
    Directly removes overlap between two polygons by trimming it from
    whichever side loses the SMALLER fraction of its own area. Both
    polygons always survive -- neither is ever deleted.
    """
    overlap = geom_a.intersection(geom_b)
    if overlap.is_empty or overlap.area < 1e-9:
        return geom_a, geom_b

    loss_frac_a = overlap.area / geom_a.area
    loss_frac_b = overlap.area / geom_b.area

    if loss_frac_a <= loss_frac_b:
        new_a, new_b = geom_a.difference(geom_b), geom_b
    else:
        new_a, new_b = geom_a, geom_b.difference(geom_a)

    if isinstance(new_a, MultiPolygon):
        new_a = max(new_a.geoms, key=lambda p: p.area)
    if isinstance(new_b, MultiPolygon):
        new_b = max(new_b.geoms, key=lambda p: p.area)

    return new_a, new_b


# Two ways to choose the end points of a cut when the outlines of an overlap cross in
# more than two points (option `cut_points` of subdivide_overlaps):
#   _refine_intersection_points_shared_point: from the one shared crossing point;
#   _refine_intersection_points:              the two farthest crossing points (default).


def _refine_intersection_points_shared_point(points, poly1, poly2):
    """The ``"shared_point"`` method: (shared point, farthest point outside both).

    ``poly1`` and ``poly2`` are the parts of the two polygons outside each other.

    1. The one point that lies on both polygons: first among their exact vertices, then
       on both boundaries. Raises ValueError if there is none or more than one.
    2. Among the other points, those lying outside both polygons; returns the one
       farthest from the shared point. Raises ValueError if there are none.

    Each failure raises ValueError with the reason, which subdivide_overlaps logs and
    reports.
    """
    # --- 1) Find unique boundary point ---
    poly1_vertices = set(map(tuple, poly1.exterior.coords))
    poly2_vertices = set(map(tuple, poly2.exterior.coords))
    candidate_by_vertices = [
        p for p in points if (p.x, p.y) in poly1_vertices and (p.x, p.y) in poly2_vertices
    ]
    if len(candidate_by_vertices) == 1:
        shared_point = candidate_by_vertices[0]
    elif len(candidate_by_vertices) > 1:
        raise ValueError(
            f"more than one common point in the polygons' vertices ({len(candidate_by_vertices)})"
        )
    else:
        # Fallback: boundary containment check
        boundary_candidates = [
            p for p in points if poly1.boundary.contains(p) and poly2.boundary.contains(p)
        ]
        if len(boundary_candidates) == 1:
            shared_point = boundary_candidates[0]
        elif len(boundary_candidates) > 1:
            raise ValueError(
                "more than one approximate common point on the polygons' boundaries "
                f"({len(boundary_candidates)})"
            )
        else:
            raise ValueError("no common point found on both polygons' boundaries")

    # --- 2) Points strictly outside both polygons (not covered by either) ---
    outside_points = [
        p for p in points if p != shared_point and not poly1.covers(p) and not poly2.covers(p)
    ]
    if not outside_points:
        raise ValueError("no crossing points lie outside both polygons")
    farthest_off_point = max(outside_points, key=lambda pt: shared_point.distance(pt))
    return shared_point, farthest_off_point


def _refine_intersection_points(points):
    """
    Given several raw intersection points between two overlapping polygons,
    picks the two that are farthest apart from each other to serve as the
    sectioning curve's endpoints. Works regardless of overlap complexity.
    """
    return max(combinations(points, 2), key=lambda pair: pair[0].distance(pair[1]))


def _polygon_edge_count(polygon):
    exterior_coords = list(polygon.exterior.coords)
    return len(exterior_coords) - 1


def _midpoint(p1, p2):
    return Point((p1.x + p2.x) / 2.0, (p1.y + p2.y) / 2.0)


def _subdivide_edges_if_needed(polygon):
    exterior_coords = list(polygon.exterior.coords)[:-1]
    edge_count = _polygon_edge_count(polygon)
    if edge_count <= 4:
        new_vertices = []
        n = len(exterior_coords)
        for i in range(n):
            p_current = Point(exterior_coords[i])
            p_next = Point(exterior_coords[(i + 1) % n])
            new_vertices.append(p_current)
            mid = _midpoint(p_current, p_next)
            new_vertices.append(mid)
        return new_vertices
    else:
        return [Point(c) for c in exterior_coords]


def _build_candidate_points(polygon, A, B):
    new_vertices = _subdivide_edges_if_needed(polygon)
    n = len(new_vertices)

    candidate_points = []
    for i in range(n):
        for j in range(i + 1, n):
            if (j == (i + 1) % n) or (i == (j + 1) % n):
                continue
            mp = _midpoint(new_vertices[i], new_vertices[j])
            if polygon.contains(mp):
                candidate_points.append(mp)

    candidate_points.append(A)
    candidate_points.append(B)

    unique = {}
    for pt in candidate_points:
        key = (round(pt.x, 8), round(pt.y, 8))
        if key not in unique:
            unique[key] = pt

    return list(unique.values())


def _line_interior_ok_with_endpoints_on_boundary(line, polygon):
    if not polygon.covers(line):
        return False

    boundary_inter = line.intersection(polygon.boundary)

    if boundary_inter.is_empty:
        return True

    if boundary_inter.geom_type == "Point":
        if boundary_inter.equals(Point(line.coords[0])) or boundary_inter.equals(
            Point(line.coords[-1])
        ):
            return True
        return False

    if boundary_inter.geom_type == "MultiPoint":
        intersection_pts = list(boundary_inter.geoms)
        ep1 = Point(line.coords[0])
        ep2 = Point(line.coords[-1])

        for p in intersection_pts:
            if not (p.equals(ep1) or p.equals(ep2)):
                return False
        return True

    return False


def _is_segment_allowed(p1, p2, polygon, A, B):
    line = LineString([p1, p2])

    if (not p1.equals(A) and not p1.equals(B)) and (not p2.equals(A) and not p2.equals(B)):
        return polygon.contains(line)

    return _line_interior_ok_with_endpoints_on_boundary(line, polygon)


def _build_unweighted_graph(polygon, candidate_points, A, B):
    G = nx.Graph()
    for idx, pt in enumerate(candidate_points):
        G.add_node(idx, geometry=pt)

    for i in range(len(candidate_points)):
        for j in range(i + 1, len(candidate_points)):
            p1 = candidate_points[i]
            p2 = candidate_points[j]

            if (p1.equals(A) and p2.equals(B)) or (p1.equals(B) and p2.equals(A)):
                continue

            if _is_segment_allowed(p1, p2, polygon, A, B):
                G.add_edge(i, j)

    return G


def _bfs_path_unweighted(G, start_idx, end_idx):
    visited = {start_idx}
    queue = deque([start_idx])
    parent = {start_idx: None}

    while queue:
        current = queue.popleft()
        if current == end_idx:
            path_indices = []
            node = current
            while node is not None:
                path_indices.append(node)
                node = parent[node]
            path_indices.reverse()
            return path_indices

        for nbr in G.neighbors(current):
            if nbr not in visited:
                visited.add(nbr)
                parent[nbr] = current
                queue.append(nbr)

    return None


def _find_path_in_polygon_bfs_once(polygon, A, B):
    candidates = _build_candidate_points(polygon, A, B)
    G = _build_unweighted_graph(polygon, candidates, A, B)

    idx_A = None
    idx_B = None
    for idx, data in G.nodes(data=True):
        pt = data["geometry"]
        if pt.equals(A):
            idx_A = idx
        elif pt.equals(B):
            idx_B = idx

    if idx_A is None or idx_B is None:
        return None

    path_indices = _bfs_path_unweighted(G, idx_A, idx_B)
    if path_indices is None:
        return None

    path_points = [G.nodes[i]["geometry"] for i in path_indices]
    return LineString(path_points)


def _find_path_in_polygon_bfs_with_subdivision(polygon, A, B, max_subdivisions=5):
    attempt = 0
    current_poly = polygon

    while attempt <= max_subdivisions:
        path = _find_path_in_polygon_bfs_once(current_poly, A, B)
        if path is not None:
            return path
        else:
            if attempt == max_subdivisions:
                logger.debug("No path found after %d subdivision attempts.", max_subdivisions)
                return None
            current_poly = _subdivide_two_longest_edges(current_poly)
            attempt += 1

    return None


def _subdivide_two_longest_edges(polygon):
    ex_coords = list(polygon.exterior.coords)
    ex_coords = ex_coords[:-1]
    n = len(ex_coords)
    if n < 2:
        return polygon

    edges = []
    for i in range(n):
        j = (i + 1) % n
        p1 = Point(ex_coords[i])
        p2 = Point(ex_coords[j])
        dist = p1.distance(p2)
        edges.append((i, dist))

    edges_sorted = sorted(edges, key=lambda x: x[1], reverse=True)
    top_two = edges_sorted[:2]

    top_two_indices = [edge[0] for edge in top_two]
    top_two_indices.sort(reverse=True)

    for idx in top_two_indices:
        i = idx
        j = (i + 1) % len(ex_coords)
        p1 = Point(ex_coords[i])
        p2 = Point(ex_coords[j])
        mid = _midpoint(p1, p2)
        ex_coords.insert(j, (mid.x, mid.y))

    ex_coords.append(ex_coords[0])
    new_poly = Polygon(ex_coords)
    return new_poly


def _extend_line_keep_vertices(line: LineString, fraction: float = 0.15) -> LineString:
    """
    Extend a multi-vertex LineString at both ends while retaining
    all intermediate vertices.
    """
    coords = list(line.coords)
    if len(coords) < 2:
        return line

    total_length = line.length
    if total_length == 0:
        return line

    extend_dist = fraction * total_length

    (x1, y1) = coords[0]
    (x2, y2) = coords[1]
    dx_start = x2 - x1
    dy_start = y2 - y1
    seg_len_start = math.hypot(dx_start, dy_start)

    if seg_len_start > 0:
        ux_start = dx_start / seg_len_start
        uy_start = dy_start / seg_len_start
        new_start = (x1 - extend_dist * ux_start, y1 - extend_dist * uy_start)
    else:
        new_start = (x1, y1)

    (xn_1, yn_1) = coords[-2]
    (xn, yn) = coords[-1]
    dx_end = xn - xn_1
    dy_end = yn - yn_1
    seg_len_end = math.hypot(dx_end, dy_end)

    if seg_len_end > 0:
        ux_end = dx_end / seg_len_end
        uy_end = dy_end / seg_len_end
        new_end = (xn + extend_dist * ux_end, yn + extend_dist * uy_end)
    else:
        new_end = (xn, yn)

    new_coords = [new_start] + coords[1:-1] + [new_end]

    return LineString(new_coords)


# ----------------------------------------------------------------------
# Overlaps: plots for checking
# ----------------------------------------------------------------------


def _visualize_overlap_results(overlap_results):
    """
    Visualizes overlap results from a list of dictionaries.
    """
    fig, ax = plt.subplots(figsize=(25, 25))

    polygon_color_map = {}
    polygon_color_cycle = cycle(plt.get_cmap("Set2").colors)
    overlap_color_cycle = cycle(plt.get_cmap("Dark2").colors)

    label_polygon = True
    label_overlap = True
    label_curve = True

    for result in overlap_results:
        for poly in result.get("new_polygons", []):
            poly_wkt = poly.wkt
            if poly_wkt not in polygon_color_map:
                polygon_color_map[poly_wkt] = next(polygon_color_cycle)

            x, y = poly.exterior.xy
            ax.fill(
                x,
                y,
                facecolor=polygon_color_map[poly_wkt],
                edgecolor="black",
                alpha=0.5,
                label="Polygon" if label_polygon else None,
            )
            label_polygon = False

        overlap_polys = result.get("overlap_polygon", [])
        for overlap_poly in overlap_polys:
            if overlap_poly is not None and hasattr(overlap_poly, "exterior"):
                color = next(overlap_color_cycle)
                x, y = overlap_poly.exterior.xy
                ax.fill(
                    x,
                    y,
                    facecolor=color,
                    edgecolor="grey",
                    linestyle="--",
                    alpha=0.5,
                    label="Overlap Region" if label_overlap else None,
                )
                label_overlap = False

        curves = result.get("curve", [])
        for c in curves:
            if c is not None:
                x, y = c.xy
                ax.plot(
                    x,
                    y,
                    color="magenta",
                    linewidth=2,
                    linestyle=":",
                    label="Sectioning Curve" if label_curve else None,
                )
                label_curve = False

    ax.set_aspect("equal", "box")
    ax.set_title("Geometry Overlap Visualization")
    ax.legend(loc="best")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()


def _polygon_path(polygon):
    """A matplotlib path of a polygon with holes: the holes run against the outline, as
    matplotlib fills by winding number."""
    polygon = orient(polygon, 1.0)  # outline counterclockwise, holes clockwise
    vertices, codes = [], []
    for ring in [polygon.exterior, *polygon.interiors]:
        coords = np.asarray(ring.coords)
        vertices.append(coords)
        codes += [MplPath.MOVETO] + [MplPath.LINETO] * (len(coords) - 2) + [MplPath.CLOSEPOLY]
    return MplPath(np.concatenate(vertices), codes)


def _polygon_patch(polygon, **kwargs):
    """A patch drawing a polygon: its outline, and its holes left open if it has any."""
    if polygon.interiors:
        return PathPatch(_polygon_path(polygon), **kwargs)
    return MplPolygon(np.asarray(polygon.exterior.coords), closed=True, **kwargs)


def _plot_polygons(
    polygons, xlim=None, ylim=None, plot_vertices=False, figsize=(30, 30), y_direction="up"
):
    """
    Plots a list of (label, shapely Polygon) pairs with transparency using matplotlib,
    allowing control over axis boundaries. Optionally plots polygon vertices with the
    same tint as the polygon.
    If vertices coincide, they are plotted with a slight horizontal offset.

    Parameters
    ----------
    polygons : list of tuples
        Each tuple contains a label (string) and a shapely Polygon object.
    xlim : tuple, optional
        Tuple (xmin, xmax) specifying the limit for the x-axis.
    ylim : tuple, optional
        Tuple (ymin, ymax) specifying the limit for the y-axis.
    plot_vertices : bool, optional
        If True, plots the vertices of each polygon as points with the same tint as the
        polygon (default: False).
    """

    fig, ax = plt.subplots(figsize=figsize)
    vertex_counts = {}

    for label, poly, *_ in polygons:
        if isinstance(poly, MultiPolygon):
            parts = list(poly.geoms)  # every part, in the polygon's colour
        elif isinstance(poly, Polygon) and not poly.is_empty:
            parts = [poly]
        else:
            logger.warning("Polygon '%s' is missing or empty and is not plotted.", label)
            continue
        color = None
        for part in parts:
            x, y = part.exterior.xy
            if color is None:  # the next colour of the cycle
                filled = ax.fill(x, y, alpha=0.5, label=label)[0]
                color = filled.get_facecolor()
            else:
                filled = ax.fill(x, y, color=color)[0]
            if part.interiors:  # drawn with its holes open, in the same colour
                filled.remove()
                ax.add_patch(_polygon_patch(part, facecolor=color, label=label))

            if plot_vertices:
                for vx, vy in zip(x, y, strict=True):
                    key = (vx, vy)
                    if key in vertex_counts:
                        vertex_counts[key] += 1
                        offset = 0.1 * vertex_counts[key]  # Small horizontal offset
                        ax.scatter(vx + offset, vy, color=color, s=20)
                    else:
                        vertex_counts[key] = 0
                        ax.scatter(vx, vy, color=color, s=10)

    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    ax.set_aspect("equal")
    _orient_y(ax, y_direction)
    plt.show()
