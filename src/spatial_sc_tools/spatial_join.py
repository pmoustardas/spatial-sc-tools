"""Assign spatial measurements to polygons, and sum them into one row per polygon ("cell").

10x Visium HD bins, and CosMx (one field of view at a time: transcripts with their positions,
CosMx's own cell segmentation, the FOV images). Both give the same cells AnnData, matched to
the polygon GeoDataFrame by ``id``.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import anndata
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import scanpy as sc
import shapely
from scipy import sparse
from shapely.geometry import Polygon

from ._utils import PathLike, as_path, require_geodataframe
from .config import (
    BIN_OVERLAYS_SUBDIR,
    CLUSTER_OVERLAYS_SUBDIR,
    CROPS_SUBDIR,
    EXPORTS_SUBDIR,
    GENE_OVERLAYS_SUBDIR,
    OVERLAY_PLOTS_SUBDIR,
    POLYGONS_SUBDIR,
    ROIS_SUBDIR,
    TRANSCRIPT_PLOTS_SUBDIR,
    VISIUM_SUBDIR,
    project_path,
)

logger = logging.getLogger(__name__)
H5_FILENAME = "filtered_feature_bc_matrix.h5"
POSITIONS_FILENAME = "tissue_positions.parquet"


def _find_visium_file(subdir: PathLike | None, filename: PathLike | None, default: str) -> Path:
    """Locate one Space Ranger output file and log where it was found.

    Looks for ``filename`` (default: ``default``) in ``subdir`` of the project directory
    (None: the project directory itself) and then in its ``spatial/`` subfolder. A
    ``filename`` that includes a folder part is not searched for: it is used as given,
    relative to ``subdir``.
    """
    base = project_path("" if subdir is None else subdir)
    name = Path(default) if filename is None else as_path(filename)
    candidates = [base / name]
    if name.parent == Path("."):  # bare file name: also try the spatial/ subfolder
        candidates.append(base / "spatial" / name)
    for candidate in candidates:
        if candidate.is_file():
            logger.info("Found %s in %s", name.name, candidate.parent.resolve())
            return candidate
    looked_in = "\n".join(f"  {c.resolve()}" for c in candidates)
    raise FileNotFoundError(f"'{name}' not found. Looked for:\n{looked_in}")


def assign_bins_to_polygons(
    gdf,
    visium_subdir: PathLike = VISIUM_SUBDIR,
    remove_overlaps: bool = True,
    keep_one_overlap: bool = True,
    h5_filename: PathLike = H5_FILENAME,
    positions_filename: PathLike = POSITIONS_FILENAME,
    *,
    bins=None,
    y_direction: str = "down",
    image_height_px: float | None = None,
    probe_set_genes_only: bool = True,
):
    """Find which polygon each Visium HD bin lies in, and keep the bins that are in one.

    Loads the bin-level expression data and bin positions, spatially joins each bin centre
    to the polygon (if any) it falls within, and returns the expression data of the bins
    that fall inside a polygon.

    Parameters
    ----------
    gdf
        GeoDataFrame of polygons (e.g. from ``polygons_to_geodataframe``) with an ``'id'``
        column, in original (full-resolution) image pixel coordinates.
    visium_subdir
        Folder with the Space Ranger output files inside the project directory (see
        :func:`set_project_dir`), e.g. ``"binned_outputs/square_002um"``. Default ``""``:
        the project directory itself. An absolute path is used as given.
    remove_overlaps
        What to do with a bin that lies inside more than one polygon:

        * True (default): assign it to at most one polygon, see ``keep_one_overlap``;
        * False: assign it to every polygon it lies in. Its row is repeated once per
          polygon (``obs_names`` get a ``-1``, ``-2``, ... suffix), so its counts are
          added to each of these polygons by :func:`aggregate_counts_by_polygon`.
    keep_one_overlap
        Only used when ``remove_overlaps`` is True. True (default): keep the bin in the
        first polygon it was matched to. False: discard the bin entirely.
    h5_filename
        Name of the expression matrix file. Default ``"filtered_feature_bc_matrix.h5"``: the
        bins Space Ranger counts as tissue (``in_tissue = 1``) only. ``"raw_feature_bc_matrix.h5"``
        (in the same Space Ranger output folder) has every bin with counts, also those marked
        outside the tissue, eg cells at a faint tissue edge (see Notes).
    positions_filename
        Name of the bin positions file. Default ``"tissue_positions.parquet"``.
    bins
        Bins of another platform instead of the Visium HD files, eg from
        :func:`bin_transcripts` (CosMx): an AnnData of bins x genes with the bin centres in
        ``.obs["pxl_col_in_fullres"]`` (x) and ``.obs["pxl_row_in_fullres"]`` (y), in the
        image's pixel coordinates. The file arguments are then not used.
    y_direction
        Direction of y of the Visium HD bin positions. ``"down"`` (default): as Space Ranger
        gives them, image rows counted downwards from the top of the full-resolution image
        (as ImageJ, the polygons and every other function of the package): nothing is
        converted. ``"up"``: y counted upwards from the bottom of the image,
        ``y = image_height_px - pxl_row_in_fullres`` (in ``.obs`` and in the join). Only
        the bins are converted: polygons drawn on the image (y down) then no longer line up
        with them unless they are converted too. Not for ``bins`` (CosMx coordinates are
        set by ``read_cosmx_fov(..., y_direction=...)``).
    image_height_px
        Height of the full-resolution image in pixels; needed with ``y_direction="up"``
        (eg ``sst.open_image("slide.tif").shape[0]``).
    probe_set_genes_only
        Keep only the genes of the probe set recorded in the matrix file (default True). A
        filtered matrix holds only these genes, so nothing changes for it; a raw matrix lists
        every gene of the reference (many more than the probe set),
        the others almost without counts, so with this the genes are the same as with the
        filtered matrix. A file that records no probe set keeps all its genes. Not for
        ``bins``.

    Returns
    -------
    filtered_adata : AnnData
        Bins inside a polygon. ``.obs`` gains ``'id'`` (polygon), ``'is_within_polygon'``
        and ``'gene_counts'`` (total counts of the bin),
        and every other column of ``gdf`` (eg ``'name'``, extra polygon fields, ``'area'``),
        the polygon's value for each of its bins; a name already used in ``.obs`` gets the
        prefix ``polygon_``. Their names are listed in ``.uns["polygon_columns"]``, so that
        :func:`aggregate_counts_by_polygon` carries them on to the cells.
        ``.obsm["spatial"]``: the bin centres (x, y in full-resolution pixels, as the
        polygons), plain numbers, so the AnnData can be saved with ``write_h5ad``.
    result_spatial_join : GeoDataFrame
        All bins with their position, the matched polygon (``'id'``, ``'index_right'``;
        NaN if none) and ``'gene_counts'`` (NaN for bins not in ``filtered_adata``).
    barcodes_in_overlapping_polygons : numpy.ndarray
        Barcodes of the bins that lay inside more than one polygon.

    Notes
    -----
    Each of the two files is looked for in ``visium_subdir`` (default: the project
    directory) and then in its ``spatial/`` subfolder, under the given or default file
    name. The folder where each file was found is logged. If a file is in neither place,
    ``FileNotFoundError`` lists the paths that were tried; there is no fallback to other
    folders. A file name with a folder part (e.g. ``"run1/matrix.h5"``) is used as given,
    relative to ``visium_subdir``; an absolute path is used as is.

    Bins inside a polygon that are not in the matrix because Space Ranger marked them as
    outside the tissue (``in_tissue = 0``; the filtered matrix leaves them out) are reported
    in a warning, with the number of polygons that get no counts at all because of it, and
    pointing to the raw matrix. With a raw matrix such bins are included (info message; they
    keep ``in_tissue = 0`` in ``.obs``). Polygons that get no bins, for any reason, are
    listed in a warning: they are not among the cells of :func:`aggregate_counts_by_polygon`.

    Examples
    --------
    >>> assign_bins_to_polygons(gdf)  # both files in the project directory (or spatial/)
    >>> assign_bins_to_polygons(gdf, "data/square_002um")
    >>> assign_bins_to_polygons(gdf, h5_filename="sample_matrix.h5")
    >>> assign_bins_to_polygons(
    ...     gdf, "data", h5_filename="matrix.h5", positions_filename="positions.parquet"
    ... )
    """
    if y_direction not in ("down", "up"):
        raise ValueError(f"y_direction must be 'down' or 'up', not {y_direction!r}")
    _check_unique_ids(gdf)
    if bins is None:
        adata, positions = _read_visium_bins(
            visium_subdir, h5_filename, positions_filename, probe_set_genes_only
        )
        if y_direction == "up":
            adata, positions = _visium_y_up(adata, positions, image_height_px)
    elif y_direction == "up":
        raise ValueError(
            "y_direction='up' converts Visium HD bin positions; for bins from "
            "bin_transcripts (CosMx), set the direction in read_cosmx_fov(y_direction=...)."
        )
    else:  # bins of another platform, eg from bin_transcripts (CosMx)
        adata = bins.copy()
        adata.obs["index"] = adata.obs_names  # bin name as a column, used to check the join
        positions = adata.obs
    return _join_bins(adata, positions, gdf, remove_overlaps, keep_one_overlap)


def _check_unique_ids(gdf):
    """Raise if polygon ids repeat: bins or transcripts of two polygons would be summed into
    one cell (or the polygon columns could not be matched)."""
    require_geodataframe(gdf)
    if "id" not in gdf.columns:
        raise KeyError("The polygons need an 'id' column (see polygons_to_geodataframe).")
    repeated = gdf["id"][gdf["id"].duplicated()].unique()
    if len(repeated):
        shown = ", ".join(str(i) for i in repeated[:_MAX_NAMES_IN_WARNING])
        more = ", ..." if len(repeated) > _MAX_NAMES_IN_WARNING else ""
        raise ValueError(
            f"{len(repeated)} polygon id(s) are used more than once: {shown}{more}. Each "
            "polygon needs its own id (the cells are named by it). Polygon tables joined "
            "together (eg with pandas.concat) repeat ids: make the table once from all the "
            "polygons with polygons_to_geodataframe, or make each with its own tissue_name."
        )


def _visium_y_up(adata, positions, image_height_px):
    """Bin rows counted upwards from the bottom of the image: y = height - row."""
    if image_height_px is None:
        raise ValueError(
            "y_direction='up' needs image_height_px (the height of the full-resolution image, "
            'eg sst.open_image("slide.tif").shape[0]).'
        )
    row = "pxl_row_in_fullres"
    positions = positions.copy()
    positions[row] = image_height_px - positions[row]
    adata.obs[row] = image_height_px - adata.obs[row]
    logger.info(
        "Visium HD bin positions with y upwards: y = %g - pxl_row_in_fullres "
        "(y_direction='up'); polygons drawn on the image (y down) do not line up with them.",
        image_height_px,
    )
    return adata, positions


def _read_visium_bins(visium_subdir, h5_filename, positions_filename, probe_set_genes_only=True):
    """Visium HD bins: expression (AnnData) and positions (DataFrame, index = barcode)."""
    h5_path = _find_visium_file(visium_subdir, h5_filename, H5_FILENAME)
    positions_path = _find_visium_file(visium_subdir, positions_filename, POSITIONS_FILENAME)
    adata = sc.read_10x_h5(h5_path)
    if probe_set_genes_only:
        # before the names are made unique, so that repeated gene names get the same suffixes
        # as in the filtered matrix
        adata = _probe_set_genes(adata, h5_path)
    adata.var_names_make_unique()
    positions = pd.read_parquet(positions_path).set_index("barcode")
    positions["index"] = positions.index  # barcode as a column, used to check the join
    adata.obs = adata.obs.join(positions, how="left")
    return adata, positions


def _probe_set_genes(adata, h5_path):
    """Only the genes of the probe set recorded in the matrix file (``features/target_sets``).

    A filtered matrix holds only these genes (nothing is removed); a raw matrix lists every
    gene of the reference, most of them without a probe and almost without counts. A file
    without a probe set (eg Visium HD 3', which captures all RNA) is kept as it is.
    """
    import h5py

    with h5py.File(h5_path, "r") as f:
        target_sets = f.get("matrix/features/target_sets")
        if not isinstance(target_sets, h5py.Group) or len(target_sets) == 0:
            logger.info("%s records no probe set: all %d genes kept.", h5_path.name, adata.n_vars)
            return adata
        set_names = list(target_sets)
        # gene positions, stored as numbers (raw matrix) or as text (filtered matrix)
        positions = np.unique(
            np.concatenate([target_sets[k][:].astype(str).astype(np.int64) for k in set_names])
        )
        probe_ids = f["matrix/features/id"][:].astype(str)[positions]
    if "gene_ids" not in adata.var:
        return adata
    keep = adata.var["gene_ids"].isin(probe_ids).to_numpy()
    if keep.all():
        return adata
    total = float(adata.X.sum())
    removed = float(adata[:, ~keep].X.sum())
    logger.info(
        "%s: kept the %d genes of the probe set (%s); %d genes outside it removed (%.2f %% of "
        "the counts). probe_set_genes_only=False keeps them.",
        h5_path.name,
        int(keep.sum()),
        ", ".join(set_names),
        int((~keep).sum()),
        100 * removed / total if total else 0.0,
    )
    return adata[:, keep].copy()


def _join_bins(adata, positions, gdf, remove_overlaps, keep_one_overlap):
    """Join bin centres (``pxl_col_in_fullres``, ``pxl_row_in_fullres``) to the polygons."""
    # One point per bin centre (x = column, y = row in full-resolution pixels).
    bins = gpd.GeoDataFrame(
        positions,
        geometry=gpd.points_from_xy(
            positions["pxl_col_in_fullres"], positions["pxl_row_in_fullres"]
        ),
    )

    # Spatial join: a bin inside several polygons gets one row per polygon. A polygon column
    # named "index" (eg from gdf.reset_index()) is joined as "polygon_index": "index" is the
    # bins' barcode column, and geopandas would rename both.
    joined = gpd.sjoin(
        bins, gdf.rename(columns={"index": "polygon_index"}), how="left", predicate="within"
    )
    joined["is_within_polygon"] = joined["index_right"].notna()

    overlapping = pd.unique(joined.loc[joined.duplicated(subset=["index"]), "index"])
    logger.info("Found %d bins inside more than one polygon.", len(overlapping))

    if remove_overlaps:
        if keep_one_overlap:
            joined = joined.drop_duplicates(subset=["index"], keep="first")
        else:
            joined = joined[~joined["index"].isin(overlapping)]

    # Rows of adata for the bins inside a polygon (tissue_positions also lists bins that
    # are not in the filtered matrix; those are skipped). Keep adata's bin order.
    in_polygon = joined[joined["is_within_polygon"]]
    rows = adata.obs_names.get_indexer(in_polygon["index"])
    keep = rows >= 0
    _report_off_tissue_bins(adata, in_polygon, keep)
    in_polygon, rows = in_polygon[keep], rows[keep]
    order = np.argsort(rows, kind="stable")
    in_polygon, rows = in_polygon.iloc[order], rows[order]

    with warnings.catch_warnings():
        # Repeated bins (remove_overlaps=False) are made unique right below.
        warnings.filterwarnings("ignore", message="Observation names are not unique")
        filtered_adata = adata[rows].copy()
    for column in ("id", "is_within_polygon"):
        filtered_adata.obs[column] = in_polygon[column].to_numpy()
    # Bin centres as plain numbers in .obsm["spatial"] (x, y in full-resolution pixels, as
    # the polygons; y as set by y_direction), where scanpy / squidpy look for positions.
    # Plain numbers, so this AnnData can be saved with write_h5ad.
    filtered_adata.obsm["spatial"] = np.column_stack(
        [in_polygon.geometry.x.to_numpy(), in_polygon.geometry.y.to_numpy()]
    )
    _add_polygon_columns(filtered_adata, gdf, in_polygon["id"])
    if not filtered_adata.obs_names.is_unique:  # remove_overlaps=False repeats bins
        filtered_adata.obs_names_make_unique()

    gene_counts = np.asarray(filtered_adata.X.sum(axis=1)).ravel()
    filtered_adata.obs["gene_counts"] = gene_counts

    # Total counts per barcode, for plotting.
    counts_by_barcode = pd.Series(gene_counts, index=in_polygon["index"].to_numpy())
    counts_by_barcode = counts_by_barcode[~counts_by_barcode.index.duplicated()]
    joined["gene_counts"] = joined.index.map(counts_by_barcode)

    logger.info(
        "Kept %d bins inside %d polygons (%d genes).",
        filtered_adata.n_obs,
        filtered_adata.obs["id"].nunique(),
        filtered_adata.n_vars,
    )
    _warn_polygons_without_counts(
        gdf, filtered_adata.obs["id"], "contain no bins of the expression matrix", stacklevel=4
    )
    return filtered_adata, joined, overlapping


def _report_off_tissue_bins(adata, in_polygon, in_matrix):
    """Bins inside polygons that Space Ranger marked as outside the tissue (``in_tissue = 0``):
    a warning if the matrix left them out (a filtered matrix), an info line if it holds them
    (a raw matrix). Bins of other platforms (no ``in_tissue``) are not checked."""
    if "in_tissue" not in in_polygon.columns or "in_tissue" not in adata.obs.columns:
        return
    off_tissue = (in_polygon["in_tissue"] == 0).to_numpy()
    if (adata.obs["in_tissue"] == 0).any():  # the matrix has off-tissue bins: a raw matrix
        n_included = int((off_tissue & in_matrix).sum())
        if n_included:
            logger.info(
                "%d bins inside polygons are marked as outside the tissue by Space Ranger "
                "(in_tissue = 0) and are included (raw matrix); .obs['in_tissue'] marks them.",
                n_included,
            )
        return
    lost = off_tissue & ~in_matrix
    if not lost.any():
        return
    ids = in_polygon["id"].to_numpy()
    with_lost = set(ids[lost])
    only_lost = with_lost - set(ids[in_matrix])
    warnings.warn(
        f"{int(lost.sum())} bins inside {len(with_lost)} polygon(s) are not in the expression "
        "matrix: Space Ranger marked them as outside the tissue (in_tissue = 0), and the "
        f"filtered matrix leaves such bins out. {len(only_lost)} of these polygon(s) hold no "
        "other bins, so they get no counts at all (listed in the next warning). To include "
        "these bins, read the raw matrix of the same Space Ranger output: "
        "assign_bins_to_polygons(..., h5_filename='raw_feature_bc_matrix.h5') (its genes are "
        "cut to the probe set, so they match the filtered matrix).",
        stacklevel=4,
    )


# How many polygons to name in a warning before "...".
_MAX_NAMES_IN_WARNING = 10


def _warn_polygons_without_counts(gdf, ids_with_counts, what, stacklevel):
    """Warn about the polygons of ``gdf`` that got no counts: they are not among the cells."""
    missing = gdf[~gdf["id"].isin(set(ids_with_counts))]
    if missing.empty:
        return
    names = missing["name"] if "name" in missing.columns else [None] * len(missing)
    shown = [
        f"{i} ({n})" if n is not None and str(n) != str(i) else str(i)
        for i, n in zip(missing["id"], names, strict=True)
    ]
    more = ", ..." if len(shown) > _MAX_NAMES_IN_WARNING else ""
    warnings.warn(
        f"{len(missing)} of {len(gdf)} polygon(s) {what}, so they are not among the cells: "
        f"{', '.join(shown[:_MAX_NAMES_IN_WARNING])}{more}",
        stacklevel=stacklevel,
    )


def _add_polygon_columns(adata, gdf, polygon_ids):
    """Copy the polygon columns of ``gdf`` to the bins' ``.obs`` (by polygon id)."""
    attributes = pd.DataFrame(gdf.drop(columns=gdf.geometry.name)).set_index("id")
    attributes = attributes.select_dtypes(exclude="geometry")
    values = attributes.reindex(polygon_ids.to_numpy())
    added = []
    for column in attributes.columns:
        target = f"polygon_{column}" if column in adata.obs.columns else str(column)
        adata.obs[target] = values[column].to_numpy()
        added.append(target)
    adata.uns["polygon_columns"] = added


def aggregate_counts_by_polygon(adata, *, polygon_columns=None):
    """Sum the counts of all bins in each polygon: one "cell" row per polygon.

    Parameters
    ----------
    adata
        AnnData with an ``'id'`` column in ``.obs`` naming each bin's polygon (e.g. from
        :func:`assign_bins_to_polygons`). Bins with a missing id are ignored.
    polygon_columns
        Columns of ``adata.obs`` describing the polygon (the same value for all its bins)
        to keep in the cells' ``.obs``. Default: those listed in
        ``adata.uns["polygon_columns"]`` by :func:`assign_bins_to_polygons` (the polygon
        names and any extra polygon fields). A column whose value differs between the bins
        of a polygon is left out, with a warning.

    Returns
    -------
    AnnData
        One row per polygon, sorted by id; ``obs_names`` and ``.obs['id']`` are the
        polygon ids, followed by the polygon columns. ``.X`` is a sparse matrix with the
        same dtype as ``adata.X``.

    Notes
    -----
    The sum is computed as a single sparse matrix product: an indicator matrix
    (polygons × bins, 1 where the bin belongs to the polygon) times the counts matrix
    (bins × genes).
    """
    codes, polygon_ids = pd.factorize(adata.obs["id"], sort=True)
    counts = adata.X
    is_assigned = codes >= 0
    indicator = sparse.csr_matrix(
        (
            np.ones(is_assigned.sum(), dtype=counts.dtype),
            (codes[is_assigned], np.flatnonzero(is_assigned)),
        ),
        shape=(len(polygon_ids), adata.n_obs),
    )
    summed_counts = sparse.csr_matrix(indicator @ counts)

    polygon_ids = np.asarray(polygon_ids)
    obs = pd.DataFrame({"id": polygon_ids}, index=polygon_ids)
    if polygon_columns is None:
        polygon_columns = list(adata.uns.get("polygon_columns", []))
    assigned = adata.obs[is_assigned]
    varying = []
    for column in polygon_columns:
        groups = assigned.groupby(assigned["id"].to_numpy(), sort=False)[column]
        if (groups.nunique(dropna=False) > 1).any():
            varying.append(column)
            continue
        obs[column] = groups.first().reindex(polygon_ids).to_numpy()
    if varying:
        warnings.warn(
            f"Column(s) {varying} differ between the bins of a polygon and were left out.",
            stacklevel=2,
        )
    return anndata.AnnData(X=summed_counts, obs=obs, var=adata.var.copy())


# ----------------------------------------------------------------------
# CosMx (NanoString / Bruker): one FOV as one image
# ----------------------------------------------------------------------


# Files of a CosMx flat-file export, found by these name patterns in the export folder
# (also .csv.gz). Other names: pass them in read_cosmx_fov(files=...).
COSMX_FILE_PATTERNS = {
    "transcripts": "*tx_file.csv*",
    "fov_positions": "*fov_positions_file.csv*",
    "metadata": "*metadata_file.csv*",
}
# Column names in the export, first match wins (newer exports may name them differently).
COSMX_COLUMNS = {
    "fov": ["fov", "FOV"],
    "cell_ID": ["cell_ID", "cell_id", "CellId"],
    "x_local_px": ["x_local_px", "x_FOV_px"],
    "y_local_px": ["y_local_px", "y_FOV_px"],
    "x_global_px": ["x_global_px", "x_slide_px"],
    "y_global_px": ["y_global_px", "y_slide_px"],
    "z": ["z", "z_FOV_slice"],
    "target": ["target", "gene", "codeclass_target"],
    "CellComp": ["CellComp", "cellComp", "compartment"],
}
# Image files of a FOV: any image whose name contains this tag; grouped by their folder.
COSMX_FOV_TAG = "F{fov:03d}"
# Label masks (pixel value = cell_ID) in a folder of this name give the cell outlines.
COSMX_CELL_LABELS = "CellLabels"
# Feature types of the probes that are not genes (by name prefix); all others are genes.
COSMX_CONTROL_PREFIXES = {
    "NegPrb": "Negative Control Probe",
    "Negative": "Negative Control Probe",
    "SystemControl": "System Control",
    "FalseCode": "False Code",
}
COSMX_CACHE_SUBDIR = "CosMx cache"  # in the project directory, not in the source folder
# The CosMx export (flat files and image folders) as delivered, in its own folder of the
# project; read_cosmx_fov looks for its files only there.
COSMX_SOURCE_SUBDIR = "CosMx source"
# Folders never searched for FOV images, as a failsafe: the package's default output folders,
# in case outputs were saved inside the source folder.
_COSMX_IGNORED_FOLDERS = {
    CROPS_SUBDIR, ROIS_SUBDIR, POLYGONS_SUBDIR, EXPORTS_SUBDIR, COSMX_CACHE_SUBDIR,
    OVERLAY_PLOTS_SUBDIR, BIN_OVERLAYS_SUBDIR, CLUSTER_OVERLAYS_SUBDIR, GENE_OVERLAYS_SUBDIR,
    TRANSCRIPT_PLOTS_SUBDIR,
}  # fmt: skip
_IMAGE_SUFFIXES = (".tif", ".tiff", ".jpg", ".jpeg", ".png")


@dataclass
class CosMxFOV:
    """One CosMx field of view (FOV), read by :func:`read_cosmx_fov`.

    All coordinates are pixels of the FOV images, x to the right and y **downwards** (as in
    the images and ImageJ), unless read with ``y_direction="up"``.

    Attributes
    ----------
    fov
        FOV number.
    transcripts
        One row per transcript: ``x``, ``y`` (image pixels), ``gene``, ``feature_type``
        ("Gene Expression", or eg "Negative Control Probe": control probes are kept),
        ``z``, ``cell_ID`` (CosMx's cell, 0: none), ``CellComp`` and the CosMx global
        coordinates ``x_global_px``, ``y_global_px``.
    cells
        CosMx's cell segmentation as ``(name, Polygon)`` tuples, named ``c_<fov>_<cell_ID>``,
        traced from the label mask; None if there is none.
    cell_metadata
        CosMx's metadata of the cells of this FOV (area, mean intensities, ...), indexed by
        the same names; None if there is none.
    images
        The images of this FOV: ``{folder name: path}``, eg ``"CellComposite"``,
        ``"CellLabels"``, ``"Morphology2D"``. They share the coordinates: any of them can be
        used to draw ROIs on and to plot.
    width, height
        Size of the FOV images (pixels).
    position_px
        Position of the FOV on the slide, in CosMx global pixels (x, y).
    pixel_size_um
        Micrometres per pixel.
    y_direction
        "down" (image rows) or "up" (CosMx's own convention).
    """

    fov: int
    transcripts: pd.DataFrame
    cells: list | None
    cell_metadata: pd.DataFrame | None
    images: dict
    width: int
    height: int
    position_px: tuple
    pixel_size_um: float
    y_direction: str = "down"

    def to_global(self, polygons):
        """Polygons (list of tuples or GeoDataFrame) in CosMx global pixel coordinates."""
        matrix = self._global_matrix()
        if hasattr(polygons, "geometry") and hasattr(polygons, "columns"):
            return polygons.set_geometry(polygons.geometry.affine_transform(matrix))
        return [
            (entry[0], shapely.affinity.affine_transform(entry[1], matrix), *entry[2:])
            for entry in polygons
        ]

    def _global_matrix(self):
        x0, y0 = self.position_px
        if self.y_direction == "down":  # inverse of _local_to_image
            return [1, 0, 0, -1, x0 - 0.5, y0 + self.height + 0.5]
        return [1, 0, 0, 1, x0, y0]

    def __repr__(self):
        cells = "no cells" if self.cells is None else f"{len(self.cells)} cells"
        return (
            f"CosMxFOV(fov={self.fov}, {len(self.transcripts)} transcripts, {cells}, "
            f"{self.width} x {self.height} px at {self.pixel_size_um} µm/px, "
            f"y {self.y_direction}, images: {list(self.images)})"
        )


def read_cosmx_fov(
    fov: int,
    *,
    pixel_size_um: float,
    source_subdir: PathLike = COSMX_SOURCE_SUBDIR,
    y_direction: str = "down",
    image_size_px: tuple | None = None,
    load_cells: bool = True,
    cell_simplify_px: float = 0,
    files: dict | None = None,
    cache_subdir: PathLike = COSMX_CACHE_SUBDIR,
) -> CosMxFOV:
    """Read one CosMx field of view (FOV): transcripts, cell segmentation, images.

    In this package a FOV plays the part of the "original image": its images (any of them)
    are what ROIs are drawn on (whole, or cropped with :func:`launch_image_slicer`), and the
    transcripts and cells are in their pixel coordinates.

    **y direction.** CosMx counts y *upwards* from the bottom of the FOV, while the images
    (and ImageJ) count rows *downwards*. With ``y_direction="down"`` (default) the
    coordinates are converted to image coordinates: x = x_local + 0.5, y = height + 0.5 -
    y_local (CosMx puts pixel centres at whole numbers, this package puts pixel edges
    there). ``"up"`` keeps CosMx's local coordinates (they then do not line
    up with the images).

    Parameters
    ----------
    fov
        FOV number, as in the export's ``fov`` column.
    pixel_size_um
        Micrometres per pixel of the instrument (eg 0.18 for the early CosMx data, 0.12028
        for newer instruments); used for binning and recorded.
    source_subdir
        Folder of the CosMx export as delivered (the CSV files and the image folders), inside
        the project directory; files are looked for only there. Default ``"CosMx source"``.
        It must be a folder of its own, not the project directory: the package's outputs
        (crops, composites, polygons, exports, the cache) go into the project directory, so
        they can never be taken for export files. As a failsafe, folders with the names of
        the package's output folders (eg ``"processed microscopy images"``, ``"Exports"``)
        are not searched for images even inside the source folder.
    y_direction
        "down" (default; image coordinates) or "up" (CosMx's coordinates).
    image_size_px
        (width, height) of the FOV images; only needed when the export has no images.
    load_cells
        Trace CosMx's cell segmentation from the label masks (folder ``CellLabels``).
    cell_simplify_px
        Simplify the traced cell outlines with :func:`simplify_polygons` (neighbouring cells
        keep identical borders). Default 0: the exact outline.
    files
        File paths for files not found by name, eg ``{"transcripts": "my_tx.csv"}`` (keys:
        "transcripts", "fov_positions", "metadata"); relative to ``source_subdir``.
    cache_subdir
        The transcript table is converted once into a parquet file per FOV in this folder of
        the project directory (not in the source folder, which is left as delivered), so
        later reads take seconds. Default ``"CosMx cache"``.

    Returns
    -------
    CosMxFOV
        With ``transcripts``, ``cells``, ``cell_metadata``, ``images``, the image size, the
        FOV position on the slide and ``to_global()`` to convert polygons to CosMx global
        coordinates.
    """
    if y_direction not in ("down", "up"):
        raise ValueError(f"y_direction must be 'down' or 'up', not {y_direction!r}")
    folder = project_path(source_subdir)
    if folder.resolve() == project_path("").resolve():
        raise ValueError(
            "The CosMx export must be in a folder of its own inside the project directory "
            f"(source_subdir, default {COSMX_SOURCE_SUBDIR!r}), not the project directory "
            "itself: outputs are saved in the project directory and must not be mixed with "
            "the export's files."
        )
    if not folder.is_dir():
        raise FileNotFoundError(f"CosMx source folder not found: {folder}")
    paths = _cosmx_files(folder, files)
    images = _cosmx_images(folder, fov)

    if image_size_px is not None:
        width, height = (int(v) for v in image_size_px)
    elif images:
        width, height = _image_size(images.get(COSMX_CELL_LABELS) or next(iter(images.values())))
    else:
        raise ValueError(
            f"No images found for FOV {fov} in {folder}: pass image_size_px=(width, height)."
        )

    positions = _rename_columns(pd.read_csv(paths["fov_positions"]), paths["fov_positions"])
    row = positions[positions["fov"] == fov]
    if row.empty:
        raise ValueError(f"FOV {fov} is not in {paths['fov_positions'].name}.")
    position = (float(row["x_global_px"].iloc[0]), float(row["y_global_px"].iloc[0]))

    raw = _cosmx_transcripts_of_fov(paths["transcripts"], project_path(cache_subdir), fov)
    transcripts = _cosmx_transcript_table(raw, height, y_direction)
    if y_direction == "down":
        logger.info(
            "FOV %d: CosMx y (counted upwards from the bottom of the FOV) converted to image "
            "rows: y = %d + 0.5 - y_local, x = x_local + 0.5 (y_direction='down').",
            fov,
            height,
        )
    else:
        logger.info(
            "FOV %d: CosMx coordinates kept, y upwards (they do not line up with the images).", fov
        )

    cells = cell_metadata = None
    if load_cells and COSMX_CELL_LABELS in images:
        cells = _cells_from_label_mask(images[COSMX_CELL_LABELS], fov, cell_simplify_px)
        if y_direction == "up":
            flip = [1, 0, 0, -1, -0.5, height + 0.5]
            cells = [(n, shapely.affinity.affine_transform(p, flip)) for n, p in cells]
    if "metadata" in paths:
        meta = _rename_columns(pd.read_csv(paths["metadata"]), paths["metadata"])
        meta = meta[meta["fov"] == fov].copy()
        meta.index = [_cosmx_cell_name(fov, c) for c in meta["cell_ID"]]
        cell_metadata = meta

    result = CosMxFOV(
        fov=fov,
        transcripts=transcripts,
        cells=cells,
        cell_metadata=cell_metadata,
        images=images,
        width=width,
        height=height,
        position_px=position,
        pixel_size_um=float(pixel_size_um),
        y_direction=y_direction,
    )
    logger.info("%r", result)
    return result


def bin_transcripts(transcripts, *, pixel_size_um: float, bin_size_um: float = 2.0):
    """Count transcripts in a regular grid of square bins (like Visium HD's 2 µm bins).

    Each transcript goes to the grid square it lies in (integer division of its position by
    the bin size: no neighbour search). Only bins holding transcripts are returned.

    Parameters
    ----------
    transcripts
        Table with columns ``x``, ``y`` (pixels) and ``gene`` (eg ``CosMxFOV.transcripts``);
        a ``feature_type`` column is carried to ``.var``.
    pixel_size_um
        Micrometres per pixel (eg ``fov.pixel_size_um``).
    bin_size_um
        Side of the bins in micrometres. Default 2 (Visium HD's smallest bins).

    Returns
    -------
    AnnData
        Bins x genes (counts, sparse). ``.obs``: ``array_row``, ``array_col`` (grid
        position), ``pxl_row_in_fullres``, ``pxl_col_in_fullres`` (bin centre, pixels, as in
        Visium HD) and ``n_transcripts``; bins are named ``s_<size>um_<row>_<col>``. Pass it
        to ``assign_bins_to_polygons(gdf, bins=...)``; ``plot_barcode_overlay`` then works
        as for Visium HD.
    """
    size_px = bin_size_um / pixel_size_um
    col = np.floor(transcripts["x"].to_numpy() / size_px).astype(np.int64)
    row = np.floor(transcripts["y"].to_numpy() / size_px).astype(np.int64)
    bin_codes, bin_index = pd.factorize(pd.MultiIndex.from_arrays([row, col]), sort=True)
    genes = transcripts["gene"].astype("category")
    counts = sparse.csr_matrix(
        (np.ones(len(transcripts), dtype=np.float32), (bin_codes, genes.cat.codes.to_numpy())),
        shape=(len(bin_index), len(genes.cat.categories)),
    )
    rows = bin_index.get_level_values(0).to_numpy()
    cols = bin_index.get_level_values(1).to_numpy()
    label = f"s_{bin_size_um:g}um".replace(".", "p")
    names = [f"{label}_{r:05d}_{c:05d}" for r, c in zip(rows, cols, strict=True)]
    obs = pd.DataFrame(
        {
            "array_row": rows,
            "array_col": cols,
            "pxl_row_in_fullres": (rows + 0.5) * size_px,
            "pxl_col_in_fullres": (cols + 0.5) * size_px,
            "n_transcripts": np.asarray(counts.sum(axis=1)).ravel().astype(int),
        },
        index=names,
    )
    var = pd.DataFrame(index=genes.cat.categories.astype(str))
    var["feature_types"] = _feature_types(transcripts, var.index)
    logger.info(
        "%d transcripts in %d bins of %g µm (%.2f px).",
        len(transcripts),
        len(obs),
        bin_size_um,
        size_px,
    )
    return anndata.AnnData(X=counts, obs=obs, var=var)


def assign_transcripts_to_polygons(
    transcripts, gdf, *, remove_overlaps: bool = True, keep_one_overlap: bool = True
):
    """The polygon each transcript lies in (column ``id``; missing when it is in none).

    Uses the polygons' spatial index (one query for all transcripts): about a million
    transcripts take seconds.

    Parameters
    ----------
    transcripts
        Table with columns ``x``, ``y`` (pixels), eg ``CosMxFOV.transcripts``.
    gdf
        GeoDataFrame of polygons with an ``id`` column, in the same coordinates.
    remove_overlaps, keep_one_overlap
        For a transcript inside several polygons, as in :func:`assign_bins_to_polygons`:
        keep it in the first polygon (default), drop it (``keep_one_overlap=False``), or
        count it in every polygon (``remove_overlaps=False``: its row is repeated).

    Returns
    -------
    DataFrame
        A copy of ``transcripts`` with the column ``id`` (replacing one already there).
    """
    _check_unique_ids(gdf)
    if "id" in transcripts.columns:
        logger.info("The transcripts' 'id' column is replaced by the polygons of this gdf.")
    points = gpd.GeoDataFrame(
        index=transcripts.index,
        geometry=gpd.points_from_xy(transcripts["x"], transcripts["y"]),
    )
    joined = gpd.sjoin(points, gdf[["id", gdf.geometry.name]], how="left", predicate="within")
    repeated = joined.index.duplicated(keep=False)
    n_overlapping = int(pd.Index(joined.index[repeated]).nunique())
    if remove_overlaps:
        if keep_one_overlap:
            joined = joined[~joined.index.duplicated(keep="first")]
        else:
            joined = joined[~repeated]
    result = transcripts.loc[joined.index].copy()
    result["id"] = joined["id"].to_numpy()
    logger.info(
        "%d of %d transcripts inside a polygon; %d inside more than one.",
        int(result["id"].notna().sum()),
        len(transcripts),
        n_overlapping,
    )
    return result


def aggregate_transcripts_by_polygon(
    transcripts,
    gdf,
    *,
    remove_overlaps: bool = True,
    keep_one_overlap: bool = True,
    polygon_columns=None,
):
    """Count the transcripts of each gene in each polygon: one "cell" row per polygon.

    The counterpart of :func:`aggregate_counts_by_polygon` for platforms that give each
    transcript's position (CosMx): no bins in between, so nothing is lost at bin borders.

    Parameters
    ----------
    transcripts
        Table with ``x``, ``y`` and ``gene`` (eg ``CosMxFOV.transcripts``). The transcripts
        are always assigned to the polygons of ``gdf`` (:func:`assign_transcripts_to_polygons`):
        an ``id`` column already in the table is not used (it may come from other polygons,
        whose ids name other cells).
    gdf
        GeoDataFrame of polygons with an ``id`` column, in the same coordinates.
    remove_overlaps, keep_one_overlap
        As in :func:`assign_transcripts_to_polygons`.
    polygon_columns
        Columns of ``gdf`` to keep in ``cells.obs``. Default: all except the geometry and
        ``id`` (eg ``name``, extra polygon fields, ``area``), as for Visium HD bins.

    Returns
    -------
    AnnData
        One row per polygon holding transcripts, sorted by id; ``obs_names`` and
        ``.obs['id']`` are the polygon ids, followed by the polygon columns. ``.X``: counts
        (sparse); ``.var['feature_types']`` tells genes from control probes. Polygons
        without transcripts are listed in a warning.
    """
    # Always assigned anew: an 'id' column already in the table (eg from an earlier
    # assign_transcripts_to_polygons) may come from other polygons, whose ids name other cells.
    transcripts = assign_transcripts_to_polygons(
        transcripts, gdf, remove_overlaps=remove_overlaps, keep_one_overlap=keep_one_overlap
    )
    genes = transcripts["gene"].astype("category")
    inside = transcripts["id"].notna().to_numpy()
    codes, polygon_ids = pd.factorize(transcripts["id"][inside], sort=True)
    counts = sparse.csr_matrix(
        (
            np.ones(int(inside.sum()), dtype=np.float32),
            (codes, genes.cat.codes.to_numpy()[inside]),
        ),
        shape=(len(polygon_ids), len(genes.cat.categories)),
    )
    polygon_ids = np.asarray(polygon_ids)
    obs = pd.DataFrame({"id": polygon_ids}, index=polygon_ids.astype(str))
    attributes = pd.DataFrame(gdf.drop(columns=gdf.geometry.name)).set_index("id")
    if polygon_columns is None:
        polygon_columns = list(attributes.select_dtypes(exclude="geometry").columns)
    for column in polygon_columns:
        obs[column] = attributes[column].reindex(polygon_ids).to_numpy()
    var = pd.DataFrame(index=genes.cat.categories.astype(str))
    var["feature_types"] = _feature_types(transcripts, var.index)
    logger.info(
        "%d cells from %d transcripts (%d features).", len(obs), int(inside.sum()), len(var)
    )
    _warn_polygons_without_counts(gdf, polygon_ids, "contain no transcripts", stacklevel=3)
    return anndata.AnnData(X=counts, obs=obs, var=var)


def _feature_types(transcripts, names):
    if "feature_type" in transcripts.columns:
        types = transcripts.drop_duplicates("gene").set_index("gene")["feature_type"]
        return types.reindex(names).fillna("Gene Expression").to_numpy()
    return [_cosmx_feature_type(n) for n in names]


def _cosmx_feature_type(name):
    for prefix, kind in COSMX_CONTROL_PREFIXES.items():
        if str(name).startswith(prefix):
            return kind
    return "Gene Expression"


def _cosmx_cell_name(fov, cell_id):
    return f"c_{fov}_{int(cell_id)}"


def _rename_columns(df, path):
    """Rename the export's columns to the names in COSMX_COLUMNS (first match wins)."""
    renames = {}
    for name, candidates in COSMX_COLUMNS.items():
        found = next((c for c in candidates if c in df.columns), None)
        if found is not None and found != name:
            renames[found] = name
    return df.rename(columns=renames)


def _cosmx_files(folder, files):
    paths = {}
    for key, pattern in COSMX_FILE_PATTERNS.items():
        if files and key in files:
            paths[key] = folder / files[key]
            continue
        found = sorted(folder.glob(pattern))
        if len(found) > 1:
            raise ValueError(
                f"Several {key} files in {folder}: {[p.name for p in found]}; "
                f"choose one with files={{'{key}': ...}}."
            )
        if found:
            paths[key] = found[0]
    for key in ("transcripts", "fov_positions"):
        if key not in paths:
            raise FileNotFoundError(
                f"No {key} file ({COSMX_FILE_PATTERNS[key]}) in {folder}; pass "
                f"files={{'{key}': ...}}."
            )
    return paths


def _cosmx_images(folder, fov):
    """{folder name: image path} of the images of one FOV (name contains eg 'F001')."""
    tag = COSMX_FOV_TAG.format(fov=fov)
    images = {}
    skipped = set()
    for path in sorted(folder.rglob(f"*{tag}*")):
        if path.suffix.lower() not in _IMAGE_SUFFIXES or path.parent == folder:
            continue
        ignored = _COSMX_IGNORED_FOLDERS.intersection(path.relative_to(folder).parts[:-1])
        if ignored:
            skipped.update(ignored)
            continue
        images.setdefault(path.parent.name, path)
    if skipped:
        logger.warning(
            "Not used as FOV images: images in %s inside the CosMx source folder (output "
            "folders of this package; outputs belong in the project directory).",
            sorted(skipped),
        )
    return images


def _image_size(path):
    """(width, height) of an image, without reading its pixels.

    For a TIFF with channels (eg a multi-channel ``Morphology2D`` image, channels stored
    first in one page or one page per channel) the channel axis is left out, as in
    :func:`make_composite_image`; images whose layout is not recognised use the first
    page's shape.
    """
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        from .images import _channel_axis_of

        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            shape, axes, page_shape = series.shape, series.axes, tif.pages[0].shape
        try:
            axis = _channel_axis_of(shape, axes)
        except ValueError:
            return page_shape[1], page_shape[0]
        height, width = [d for i, d in enumerate(shape) if i != axis][:2]
        return width, height
    from PIL import Image

    with Image.open(path) as im:
        return im.size


# A transcript cache being written: renamed to the cache's own name once complete.
_INCOMPLETE_SUFFIX = ".incomplete"


# Inside each cache: the file it was made from (pyarrow skips files starting with "_" when
# it reads the parquet files).
_CACHE_SOURCE_FILE = "_source.json"
_FINGERPRINT_BYTES = 1 << 20  # read from the start and the end of the transcript file


def _source_fingerprint(csv_path):
    """``{"size", "fingerprint"}`` of a transcript file: its size and a hash of its first and
    last MB (2 MB read, whatever the file size; unchanged when the file is copied)."""
    import hashlib

    size = csv_path.stat().st_size
    digest = hashlib.sha256()
    with open(csv_path, "rb") as f:
        digest.update(f.read(_FINGERPRINT_BYTES))
        f.seek(max(0, size - _FINGERPRINT_BYTES))
        digest.update(f.read(_FINGERPRINT_BYTES))
    return {"size": size, "fingerprint": digest.hexdigest()}


def _cache_mismatch(cache, csv_path):
    """Why an existing cache cannot be used for ``csv_path`` (None: it can)."""
    import json

    record_path = cache / _CACHE_SOURCE_FILE
    if not record_path.is_file():
        return "it has no record of the file it was made from"
    try:
        record = json.loads(record_path.read_text())
    except (OSError, ValueError):
        return "its record of the file it was made from cannot be read"
    if {k: record.get(k) for k in ("size", "fingerprint")} != _source_fingerprint(csv_path):
        return f"the transcript file differs from the one it was made from ({record.get('source')})"
    return None


def _cosmx_transcripts_of_fov(csv_path, cache_folder, fov):
    """The raw transcript rows of one FOV, from a parquet cache built on first use.

    The cache is written into ``<name>.incomplete`` and renamed when it is complete, so an
    interrupted conversion is never taken for the cache: its leftover is removed and the
    conversion done again on the next read. Each cache records the file it was made from
    (``_source.json``: path, size, a hash of its first and last MB); a cache whose record is
    missing or does not match the transcript file is rebuilt, with a message.
    """
    import json
    import shutil

    import pyarrow.dataset as ds

    cache = cache_folder / csv_path.name.split(".csv")[0]
    if cache.is_dir():
        reason = _cache_mismatch(cache, csv_path)
        if reason is not None:
            logger.info("The transcript cache %s is rebuilt: %s.", cache, reason)
            shutil.rmtree(cache)
    if not cache.is_dir():
        import pyarrow.csv as pacsv

        partial = cache.with_name(cache.name + _INCOMPLETE_SUFFIX)
        if partial.exists():
            logger.info("Removing an interrupted conversion: %s", partial)
            shutil.rmtree(partial)
        logger.info("Converting %s to parquet, once (one file per FOV) ...", csv_path.name)
        reader = pacsv.open_csv(csv_path, read_options=pacsv.ReadOptions(block_size=1 << 26))
        columns = reader.schema.names
        fov_column = next(c for c in COSMX_COLUMNS["fov"] if c in columns)
        partitioning = ds.partitioning(
            pa.schema([(fov_column, reader.schema.field(fov_column).type)]), flavor="hive"
        )
        ds.write_dataset(
            reader, partial, format="parquet", partitioning=partitioning,
            max_rows_per_group=1 << 20, existing_data_behavior="error",
        )  # fmt: skip
        try:  # as found in the project (for information; not compared)
            source = str(csv_path.relative_to(project_path("")))
        except ValueError:
            source = str(csv_path)
        record = {"source": source, **_source_fingerprint(csv_path)}
        (partial / _CACHE_SOURCE_FILE).write_text(json.dumps(record, indent=2))
        partial.rename(cache)  # complete: now it is the cache
        logger.info("Parquet cache: %s", cache)
    dataset = ds.dataset(cache, format="parquet", partitioning="hive")
    fov_column = next(c for c in COSMX_COLUMNS["fov"] if c in dataset.schema.names)
    table = dataset.to_table(filter=ds.field(fov_column) == fov)
    if table.num_rows == 0:
        raise ValueError(f"No transcripts for FOV {fov} in {csv_path.name}.")
    return _rename_columns(table.to_pandas(), csv_path)


def _cosmx_transcript_table(raw, height, y_direction):
    missing = [c for c in ("x_local_px", "y_local_px", "target") if c not in raw.columns]
    if missing:
        raise KeyError(
            f"Transcript columns {missing} not found (columns: {list(raw.columns)}). Add "
            "the export's names to spatial_join.COSMX_COLUMNS."
        )
    if y_direction == "down":
        x = raw["x_local_px"].to_numpy() + 0.5
        y = height + 0.5 - raw["y_local_px"].to_numpy()
    else:
        x, y = raw["x_local_px"].to_numpy(), raw["y_local_px"].to_numpy()
    gene = raw["target"].astype(str)
    table = pd.DataFrame(
        {
            "x": x,
            "y": y,
            "gene": gene.astype("category"),
            "feature_type": pd.Categorical([_cosmx_feature_type(g) for g in gene]),
        }
    )
    for column in ("z", "cell_ID", "CellComp", "x_global_px", "y_global_px", "fov"):
        if column in raw.columns:
            table[column] = raw[column].to_numpy()
    return table


def _cells_from_label_mask(path, fov, simplify_px):
    """``(c_<fov>_<cell_ID>, Polygon)`` traced from a label mask (pixel value = cell_ID).

    Each cell's pixels are outlined along the pixel edges (contour at 0.5 of the cell's
    binary mask), with its holes (eg around another, enclosed cell), so that neighbouring
    cells share their borders exactly and do not overlap. A cell in several pieces keeps its
    largest piece (with a warning).
    """
    import contourpy
    import tifffile
    from scipy import ndimage

    labels = tifffile.imread(path)
    cells, split = [], []
    for cell_id, region in enumerate(ndimage.find_objects(labels), start=1):
        if region is None:
            continue
        mask = np.pad(labels[region] == cell_id, 1).astype(float)
        lines = contourpy.contour_generator(z=mask).lines(0.5)
        pieces = [Polygon(line) for line in lines if len(line) >= 4]
        pieces = [p for p in pieces if p.is_valid and p.area > 0]
        if not pieces:
            continue
        outline = max(pieces, key=lambda p: p.area)
        inside = [p for p in pieces if p is not outline and outline.contains(p)]
        if any(p.area >= 1 for p in pieces if p is not outline and p not in inside):
            split.append(_cosmx_cell_name(fov, cell_id))
        if inside:  # holes of the cell (contours of its mask inside its outline)
            outline = Polygon(outline.exterior, [p.exterior for p in inside])
        # Contour coordinates are pixel-centre indices of the padded crop: to image pixels.
        outline = shapely.affinity.translate(
            outline, region[1].start - 1 + 0.5, region[0].start - 1 + 0.5
        )
        cells.append((_cosmx_cell_name(fov, cell_id), outline))
    if split:
        warnings.warn(
            f"{len(split)} cell(s) of FOV {fov} are in several pieces in the label mask; "
            f"the largest piece is kept, eg {split[:5]}.",
            stacklevel=3,
        )
    logger.info("FOV %d: %d cells traced from %s.", fov, len(cells), path.name)
    if simplify_px:  # neighbours keep identical borders
        from .geometries import simplify_polygons

        cells = simplify_polygons(cells, simplify_px)
    return cells
