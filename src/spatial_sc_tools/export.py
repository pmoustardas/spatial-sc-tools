"""Hand results to other tools: spatial AnnData (scanpy/squidpy), 10x files, summaries."""

from __future__ import annotations

import gzip
import logging
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

from ._utils import PathLike, is_path, require_geodataframe
from .config import EXPORTS_SUBDIR, project_path
from .crops import _write_imagej_tiff
from .images import (
    _channels_last,
    _ChannelsLastView,
    _crop_image,
    _display_ready,
    _tiff_axes,
    open_image,
    read_region,
)

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Spatial AnnData for scanpy/squidpy
# ----------------------------------------------------------------------


# Longest side (pixels) of the image stored in the AnnData. Larger regions are
# downsampled; the scale factor records by how much.
DEFAULT_MAX_IMAGE_PX = 4000


def make_spatial_anndata(
    cells,
    polygons,
    img: PathLike | np.ndarray,
    *,
    library_id: str = "tissue",
    crop: bool = True,
    margin: int = 50,
    max_image_px: int | None = DEFAULT_MAX_IMAGE_PX,
    keep_outlines: bool = True,
):
    """Combine the cells AnnData, their polygons and the tissue image into one AnnData.

    The result can be used directly with spatial tools that read the Space Ranger layout,
    e.g. ``scanpy.pl.spatial(adata, color="clusters")`` or squidpy's spatial statistics
    (neighbourhood enrichment, spatial autocorrelation, ...).

    Parameters
    ----------
    cells
        AnnData with one row per polygon (e.g. from :func:`aggregate_counts_by_polygon`,
        possibly filtered and clustered), with the polygon names in ``.obs["id"]``.
    polygons
        The GeoDataFrame the cells were made from (from :func:`polygons_to_geodataframe`),
        in the same (full-slide) pixel coordinates as ``img``: each cell's polygon is found
        by its ``id`` (``cells.obs["id"]``).
    img
        The tissue image: path to the TIFF file, or an array. Only the stored region is read.
    library_id
        Name of the image entry in ``.uns["spatial"]`` (Space Ranger uses the sample name).
    crop
        True (default): store only the part of the image around the cells (their bounding
        box plus ``margin``), and give positions relative to it. False: store the whole
        image (downsampled to ``max_image_px``), positions unchanged.
    margin
        Pixels of image kept around the cells when cropping.
    max_image_px
        Longest side of the stored image; a larger region is downsampled. None: never
        downsample (a whole slide can need several GB).
    keep_outlines
        Also store each polygon's outline as text (WKT) in ``.obs["polygon_wkt"]``, so the
        shapes travel with the AnnData (``shapely.from_wkt`` turns them back into polygons).

    Returns
    -------
    AnnData
        A copy of ``cells`` (the input is not changed), with:

        * ``.obsm["spatial"]``: centroid (x, y) of each cell, in the stored image's
          full-resolution pixel coordinates (relative to the crop when ``crop=True``);
        * ``.obsm["spatial_fullres"]``: centroid (x, y) in the original (full-slide)
          coordinates;
        * ``.obs["area"]``: polygon area in pixels²; ``.obs["polygon_wkt"]`` (see above);
        * ``.uns["spatial"][library_id]``: ``"images"`` (``{"hires": image}``),
          ``"scalefactors"`` (``tissue_hires_scalef``: stored image pixels per full-resolution
          pixel; ``spot_diameter_fullres``: diameter of a circle with the median cell area,
          used by ``scanpy.pl.spatial`` as the default dot size) and ``"metadata"``
          (``crop_offset``: (x, y) of the stored image's corner in the original
          coordinates, and the image source).

        Original coordinates = ``.obsm["spatial"]`` + ``crop_offset``.

    Notes
    -----
    Cells without a polygon raise an error; polygons without a cell (e.g. filtered out) are
    ignored. The AnnData can be saved with ``write_h5ad`` (the outlines are plain text).
    """
    if cells.n_obs == 0:
        warnings.warn("make_spatial_anndata: cells has no rows; nothing to do.", stacklevel=2)
        return cells.copy()
    geometry = _geometry_by_name(polygons)
    names = cells.obs["id"].astype(str).to_numpy()
    missing = [n for n in names if n not in geometry]
    if missing:
        raise KeyError(
            f"{len(missing)} cell(s) have no polygon, e.g. {missing[:5]}. Pass the polygons "
            "the cells were made from (same names in polygons and cells.obs['id'])."
        )
    geoms = [geometry[n] for n in names]
    centroids = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
    areas = np.array([g.area for g in geoms])

    image = open_image(img) if is_path(img) else img
    image = _channels_last(image, _tiff_axes(img) if is_path(img) else None)  # (C, H, W)
    height, width = image.shape[0], image.shape[1]
    box = _cells_box(geoms, width, height, margin) if crop else (0, 0, width, height)
    region, _ = _crop_image(image, box, max_image_px)
    step = (
        1
        if max_image_px is None
        else max(1, math.ceil(max(box[2] - box[0], box[3] - box[1]) / max_image_px))
    )
    offset = np.array(box[:2], dtype=float)

    adata = cells.copy()
    adata.obsm["spatial"] = centroids - offset
    adata.obsm["spatial_fullres"] = centroids
    adata.obs["area"] = areas
    if keep_outlines:
        adata.obs["polygon_wkt"] = pd.Series([g.wkt for g in geoms], index=adata.obs_names)
    adata.uns["spatial"] = {
        library_id: {
            "images": {"hires": _display_ready(region)},
            "scalefactors": {
                "tissue_hires_scalef": 1.0 / step,
                "spot_diameter_fullres": float(2 * np.sqrt(np.median(areas) / np.pi)),
            },
            "metadata": {
                "crop_offset": offset.tolist(),
                "source_image": str(img) if is_path(img) else "array",
            },
        }
    }
    logger.info(
        "Spatial AnnData: %d cells; image %d x %d px (%s, 1 stored px = %d original px).",
        adata.n_obs,
        region.shape[1],
        region.shape[0],
        f"crop at x={box[0]}, y={box[1]}" if crop else "whole image",
        step,
    )
    return adata


def _cells_box(geoms, width, height, margin):
    """(xmin, ymin, xmax, ymax) around the geometries plus ``margin``, within the image."""
    bounds = np.array([g.bounds for g in geoms])
    return (
        max(0, math.floor(bounds[:, 0].min()) - margin),
        max(0, math.floor(bounds[:, 1].min()) - margin),
        min(width, math.ceil(bounds[:, 2].max()) + margin),
        min(height, math.ceil(bounds[:, 3].max()) + margin),
    )


def _geometry_by_name(polygons):
    require_geodataframe(polygons, "polygons")  # the one the cells were made from
    if "id" not in polygons.columns:
        raise KeyError("The GeoDataFrame needs an 'id' column with the polygon names.")
    return dict(zip(polygons["id"].astype(str), polygons.geometry, strict=True))


# ----------------------------------------------------------------------
# Data package for a repository (eg Zenodo)
# ----------------------------------------------------------------------


def export_for_repository(
    cells,
    polygons,
    img,
    output_name: PathLike,
    *,
    subdir: PathLike = EXPORTS_SUBDIR,
    layer=None,
    id_column: str = "id",
    crop: bool = True,
    margin: int = 50,
    description: str | None = None,
) -> dict:
    """Write one sample as a data package for a repository: counts, cell shapes, image.

    Creates the folder ``<project>/<subdir>/<output_name>/`` with:

    * ``<output_name>.h5ad``: the cells AnnData with **raw counts** in ``X`` (from ``layer``
      if given) and no other layers; ``.obs`` (eg clusters, polygon names and fields),
      ``.var``, ``.obsm`` and ``.uns`` are kept. ``.uns`` gains ``X_description``,
      ``normalization``, ``crop_offset`` and ``dataset_description`` (the README text).
    * ``<output_name>_polygons.parquet``: the cell outlines as GeoParquet (read with
      ``geopandas.read_parquet``), one row per cell, in the pixel coordinates of the image
      below; ``id`` matches ``adata.obs[id_column]``, plus the other polygon columns.
    * ``<output_name>_image.tif``: the tissue image around the cells (lossless LZW TIFF,
      full resolution, original pixel values), or the whole image with ``crop=False``.
    * ``README.txt``: what the files are and how they fit together.

    Parameters
    ----------
    cells
        Cells AnnData (one row per polygon), eg from :func:`aggregate_counts_by_polygon`
        after filtering and clustering.
    polygons
        GeoDataFrame of the polygons (from :func:`polygons_to_geodataframe`), in the
        coordinates of ``img``, with an ``id`` column. Polygons without a cell are left out.
    img
        The tissue image (path or array) the polygons are drawn on; None writes no image
        (the polygons then keep their coordinates).
    output_name
        Name of the package folder and the start of the file names, eg ``"sample1_repository"``.
    subdir
        Folder the package folder is created in, inside the project directory. Default
        ``"Exports"``.
    layer
        Take the counts from ``cells.layers[layer]`` (eg ``"counts"`` when ``X`` holds
        normalised values). A warning is given if the counts are not whole numbers.
    id_column
        Column of ``cells.obs`` holding each cell's polygon id. Default ``"id"``.
    crop
        True (default): the image is cut to the cells' bounding box plus ``margin`` pixels,
        and the polygons are moved into the crop's coordinates (the offset is recorded).
        False: the whole image, coordinates unchanged.
    margin
        Pixels around the cells' bounding box, with ``crop``. Default 50.
    description
        Your own text about the sample (eg tissue, age, genotype), added to the README and
        to ``.uns["dataset_description"]``.

    Returns
    -------
    dict
        The paths written: ``"anndata"``, ``"polygons"``, ``"image"`` (if any), ``"readme"``.
    """
    import geopandas as gpd

    require_geodataframe(polygons, "polygons")
    if id_column not in cells.obs:
        raise KeyError(f"cells.obs has no column '{id_column}' with the polygon ids.")
    if "id" not in polygons.columns:
        raise KeyError("The polygons need an 'id' column (see polygons_to_geodataframe).")
    ids = cells.obs[id_column].astype(str)
    shapes = polygons.assign(id=polygons["id"].astype(str)).set_index("id")
    missing = sorted(set(ids) - set(shapes.index))
    if missing:
        raise KeyError(
            f"{len(missing)} cell(s) have no polygon, e.g. {missing[:5]}. Pass the polygons "
            f"the cells were made from (same ids in polygons and cells.obs['{id_column}'])."
        )
    shapes = shapes.loc[ids.to_numpy()].reset_index()  # one row per cell, in cell order

    X = cells.layers[layer] if layer is not None else cells.X
    integer = _is_integer_valued(X)
    if not integer:
        warnings.warn(
            f"{'layers[' + repr(layer) + ']' if layer else 'cells.X'} has non-integer values: "
            "a repository package should hold raw counts. If X is normalised, use eg "
            "layer='counts'.",
            stacklevel=2,
        )

    folder = project_path(subdir, output_name)
    folder.mkdir(parents=True, exist_ok=True)
    name = Path(output_name).name
    written = {}

    offset = (0, 0)
    if img is not None:
        image = open_image(img) if is_path(img) else img
        image = _channels_last(image, _tiff_axes(img) if is_path(img) else None)  # (C, H, W)
        channels_first = isinstance(image, _ChannelsLastView)
        height, width = image.shape[0], image.shape[1]
        box = (
            _cells_box(list(shapes.geometry), width, height, margin)
            if crop
            else (0, 0, width, height)
        )
        offset = (int(box[0]), int(box[1]))
        region = read_region(image, box)
        written["image"] = folder / f"{name}_image.tif"
        # original values; channels first stays channels first, and an image with several
        # channels (not RGB) is written channels first, its axes stated
        _write_imagej_tiff(written["image"], region, channels_first=channels_first)
        shapes = shapes.set_geometry(shapes.geometry.translate(-offset[0], -offset[1]))
        layout = (
            "single channel"
            if region.ndim == 2
            else "colour"
            if region.shape[2] in (3, 4) and not channels_first
            else f"{region.shape[2]} channels, stored channels first (axes CYX)"
        )
        image_text = (
            f"- {name}_image.tif: the tissue image, {region.shape[1]} x {region.shape[0]} px"
            f" ({layout}, {region.dtype},"
            " lossless). The polygon coordinates are pixel coordinates of this image: x to"
            " the right, y downwards, origin at the top-left corner."
            + (
                f" It is a crop of the original slide image; original coordinates = these"
                f" + ({offset[0]}, {offset[1]})."
                if offset != (0, 0)
                else ""
            )
        )
    else:
        image_text = "No image is included; the polygon coordinates are those of the slide."

    written["polygons"] = folder / f"{name}_polygons.parquet"
    gpd.GeoDataFrame(shapes, geometry="geometry").to_parquet(written["polygons"])

    x_text = "Integer raw UMI counts" if integer else "Counts (not all whole numbers)"
    other = [c for c in shapes.columns if c not in ("id", "geometry")]
    readme = f"""Sample {name}: spatial transcriptomics, one row per cell.

- {name}.h5ad: AnnData (read with anndata.read_h5ad). adata.X: {x_text}, cells x genes.
  adata.obs holds per-cell information; adata.obs['{id_column}'] is the cell's polygon id.
- {name}_polygons.parquet: GeoParquet (read with geopandas.read_parquet), the outline of
  each cell: column 'id' matches adata.obs['{id_column}']{
        "; other columns: " + ", ".join(other) if other else ""
    }.
{image_text}
"""
    if description:
        readme += f"\n{description.strip()}\n"

    adata = cells.copy()
    if layer is not None:
        adata.X = adata.layers[layer].copy()
    # Drop the layers but keep .X: one by one, as layers.clear() warns from anndata 0.13 on
    # (a future version may drop .X, which recent versions list under the key None).
    for key in [k for k in adata.layers if k is not None]:
        del adata.layers[key]
    adata.uns["X_description"] = x_text
    adata.uns["normalization"] = "none"
    adata.uns["crop_offset"] = list(offset)
    adata.uns["dataset_description"] = readme
    written["anndata"] = folder / f"{name}.h5ad"
    adata.write_h5ad(written["anndata"])

    written["readme"] = folder / "README.txt"
    written["readme"].write_text(readme)
    logger.info("Repository package for %d cells in %s", adata.n_obs, folder)
    return written


# ----------------------------------------------------------------------
# 10x files, summaries
# ----------------------------------------------------------------------


# Column names in .obs that suggest clusters or cell annotations.
_ANNOTATION_KEYWORDS = (
    "cluster",
    "leiden",
    "louvain",
    "seurat",
    "celltype",
    "cell_type",
    "annotation",
    "group",
)


def export_to_10x(
    adata,
    output_name: PathLike,
    *,
    subdir: PathLike = EXPORTS_SUBDIR,
    layer=None,
    gzip_output=True,
    remove_uncompressed=True,
) -> list[Path]:
    """Write an AnnData as 10x Genomics "filtered feature-barcode matrix" files.

    Writes ``matrix.mtx``, ``barcodes.tsv`` and ``features.tsv`` (gzipped by default), the
    format of Cell Ranger / Space Ranger output, read by Trailmaker, Seurat
    (``Read10X``) and scanpy (``sc.read_10x_mtx``).

    Parameters
    ----------
    adata
        AnnData with one row per cell (e.g. the cells from
        :func:`aggregate_counts_by_polygon`). Tools like Trailmaker expect **raw counts**:
        a warning is given if the values are not whole numbers (e.g. normalised data).
    output_name
        Name of the folder to write the files into, e.g. ``"sample1_trailmaker"``.
    subdir
        Folder that ``output_name`` is created in, inside the project directory (see
        :func:`set_project_dir`). Default ``"Exports"``. Missing folders are created.
    layer
        Export ``adata.layers[layer]`` instead of ``adata.X`` (e.g. ``"counts"`` when ``X``
        holds normalised values).
    gzip_output
        Write gzipped files (``matrix.mtx.gz``, ...), as Cell Ranger does. Default True.
    remove_uncompressed
        With ``gzip_output``: do not keep uncompressed copies (default True). False writes
        both the ``.gz`` and the plain files.

    Returns
    -------
    list of pathlib.Path
        The files written.

    Notes
    -----
    * ``matrix.mtx``: genes x cells (as 10x does), stored as integers when all values are
      whole numbers.
    * ``barcodes.tsv``: ``adata.obs_names``.
    * ``features.tsv``: gene id (``var["gene_ids"]`` if present, else the gene name), gene
      name (``var_names``) and feature type (``var["feature_types"]`` if present, else
      "Gene Expression").
    """
    if not adata.obs_names.is_unique:
        raise ValueError("adata.obs_names must be unique (they become the barcodes).")
    X = adata.layers[layer] if layer is not None else adata.X
    X = sparse.csr_matrix(X) if not sparse.issparse(X) else X.tocsr()
    integer = _is_integer_valued(X)
    if not integer:
        warnings.warn(
            f"{'layers[' + repr(layer) + ']' if layer else 'adata.X'} has non-integer values: "
            "10x files are expected to hold raw counts. If X is normalised, export the raw "
            "counts, e.g. layer='counts'.",
            stacklevel=2,
        )

    var = adata.var
    features = pd.DataFrame(
        {
            "gene_ids": var["gene_ids"].astype(str) if "gene_ids" in var else var.index,
            "gene_names": var.index,
            "feature_type": var["feature_types"].astype(str)
            if "feature_types" in var
            else "Gene Expression",
        }
    )
    barcodes = pd.Series(adata.obs_names)

    out = project_path(subdir, output_name)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    variants = []
    if gzip_output:
        variants.append(True)
    if not gzip_output or not remove_uncompressed:
        variants.append(False)
    for compressed in variants:
        suffix = ".gz" if compressed else ""

        def opener(path, mode, compressed=compressed):
            return gzip.open(path, mode) if compressed else open(path, mode)

        matrix_path = out / f"matrix.mtx{suffix}"
        with opener(matrix_path, "wb") as f:
            matrix = X.T.astype(np.int64) if integer else X.T
            mmwrite(f, matrix, field="integer" if integer else "real")
        barcodes_path = out / f"barcodes.tsv{suffix}"
        with opener(barcodes_path, "wt") as f:
            barcodes.to_csv(f, index=False, header=False)
        features_path = out / f"features.tsv{suffix}"
        with opener(features_path, "wt") as f:
            features.to_csv(f, sep="\t", index=False, header=False)
        written += [matrix_path, barcodes_path, features_path]

    logger.info(
        "Exported %d cells x %d genes to %s (%s).",
        adata.n_obs,
        adata.n_vars,
        out,
        ", ".join(p.name for p in written),
    )
    return written


def summarize_anndata(
    adata,
    name="adata",
    *,
    n_obs_sample=5,
    n_vars_sample=5,
    expression_sample_cells=8,
    expression_sample_genes=8,
    prefer_nonzero=True,
) -> dict:
    """Summarise an AnnData object, e.g. before sharing it in a repository.

    Parameters
    ----------
    adata
        The AnnData.
    name
        Name shown in the summary.
    n_obs_sample, n_vars_sample
        Rows of ``.obs`` and ``.var`` to preview.
    expression_sample_cells, expression_sample_genes
        Size of the expression sample.
    prefer_nonzero
        Sample the cells and genes with most non-zero values (default), instead of the
        first ones (which are often all zeros).

    Returns
    -------
    dict
        Keys: ``object_name``, ``n_cells``, ``n_genes``, ``shape``; ``X`` (shape, sparse,
        dtype, non-zero count, density, and ``integer_valued``: whether all values are whole
        numbers, as raw counts are); ``obs_columns``, ``var_columns``, ``obs_preview``,
        ``var_preview``; ``categorical_obs`` ({column: categories});
        ``possible_clustering_or_annotation_columns``; ``raw_exists`` (and ``raw_shape``,
        ``raw_var_columns``); ``layers`` (a summary like ``X`` for each); ``obsm_keys``,
        ``varm_keys``, ``obsp_keys``, ``varp_keys`` ({key: shape}); ``uns_keys``;
        ``expression_sample`` (a DataFrame). Print it with :func:`print_anndata_summary`.
    """
    summary = {
        "object_name": name,
        "n_cells": adata.n_obs,
        "n_genes": adata.n_vars,
        "shape": adata.shape,
        "X": _matrix_summary(adata.X),
        "obs_columns": list(adata.obs.columns),
        "var_columns": list(adata.var.columns),
        "obs_preview": adata.obs.head(n_obs_sample),
        "var_preview": adata.var.head(n_vars_sample),
        "categorical_obs": {
            col: list(adata.obs[col].cat.categories)
            for col in adata.obs.select_dtypes(["category"]).columns
        },
        "possible_clustering_or_annotation_columns": [
            col
            for col in adata.obs.columns
            if any(key in str(col).lower() for key in _ANNOTATION_KEYWORDS)
        ],
        "raw_exists": adata.raw is not None,
    }
    if adata.raw is not None:
        summary["raw_shape"] = adata.raw.shape
        summary["raw_var_columns"] = list(adata.raw.var.columns)
    # Recent anndata versions also list X itself among the layers (key None): skip it.
    summary["layers"] = {
        key: _matrix_summary(adata.layers[key]) for key in adata.layers if key is not None
    }
    for attr in ("obsm", "varm", "obsp", "varp"):
        mapping = getattr(adata, attr)
        summary[f"{attr}_keys"] = {key: mapping[key].shape for key in mapping}
    summary["uns_keys"] = list(adata.uns.keys())
    summary["expression_sample"] = _expression_sample(
        adata, expression_sample_cells, expression_sample_genes, prefer_nonzero
    )
    return summary


def print_anndata_summary(summary: dict) -> None:
    """Print a summary from :func:`summarize_anndata` (tables shown as tables in notebooks)."""
    print(f"AnnData object: {summary['object_name']}")
    print(f"Shape: {summary['shape']}")
    print(f"Cells: {summary['n_cells']:,}")
    print(f"Genes: {summary['n_genes']:,}")
    print("\nX:")
    for key, value in summary["X"].items():
        print(f"  {key}: {value}")
    print("\nRaw exists:", summary["raw_exists"])
    print("\nLayers:")
    if summary["layers"]:
        for layer, info in summary["layers"].items():
            print(f"  {layer}: {info}")
    else:
        print("  None")
    print("\nPossible clustering / annotation columns:")
    for col in summary["possible_clustering_or_annotation_columns"]:
        print(f"  {col}")
    print("\nobs columns:")
    print(summary["obs_columns"])
    print("\nvar columns:")
    print(summary["var_columns"])
    print("\nobsm:")
    print(summary["obsm_keys"])
    print("\nuns keys:")
    print(summary["uns_keys"])
    print("\nExpression sample:")
    _show(summary["expression_sample"])


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _is_integer_valued(X) -> bool:
    values = X.data if sparse.issparse(X) else np.asarray(X)
    if np.issubdtype(values.dtype, np.integer):
        return True
    return bool(np.all(np.isfinite(values)) and np.all(np.mod(values, 1) == 0))


def _matrix_summary(X) -> dict:
    if sparse.issparse(X):
        nnz, total = X.nnz, X.shape[0] * X.shape[1]
    else:
        X = np.asarray(X)
        nnz, total = int(np.count_nonzero(X)), X.size
    return {
        "shape": X.shape,
        "sparse": sparse.issparse(X),
        "dtype": X.dtype,
        "nonzero": nnz,
        "density": nnz / total if total else np.nan,
        "integer_valued": _is_integer_valued(X),
    }


def _expression_sample(adata, n_cells, n_genes, prefer_nonzero) -> pd.DataFrame:
    X = adata.X
    if prefer_nonzero:
        positive = X > 0
        genes = np.argsort(np.asarray(positive.sum(axis=0)).ravel())[::-1][:n_genes]
        cells = np.argsort(np.asarray(positive.sum(axis=1)).ravel())[::-1][:n_cells]
    else:
        cells = np.arange(min(n_cells, adata.n_obs))
        genes = np.arange(min(n_genes, adata.n_vars))
    sub = X[cells, :][:, genes]
    sub = sub.toarray() if sparse.issparse(sub) else np.asarray(sub)
    return pd.DataFrame(sub, index=adata.obs_names[cells], columns=adata.var_names[genes])


def _show(table) -> None:
    try:
        from IPython.display import display

        display(table)
    except ImportError:
        print(table)
