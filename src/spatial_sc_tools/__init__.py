"""spatial_sc_tools: cell-level analysis of 10x Visium HD data from ImageJ-drawn ROIs.

Crop large slide images, turn ImageJ ROIs into clean polygons, sum the Visium HD bins
inside each polygon into one "cell", and visualize the result. See OVERVIEW.md for a
guide to each module:

config        project directory, default subfolders, messages
images        reading large images lazily; composites of multi-channel images
crops         crops of a slide and their offsets
widgets       interactive tools: slicer, region selection, polygon editor, channels
geometries    ImageJ ROIs, polygon cleaning, overlaps, coordinates, polygon files
spatial_join  measurements (Visium HD bins, CosMx transcripts) to polygons: one row per cell
export        hand results to other tools
plots         polygons, bins, clusters and genes on the tissue image
"""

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
    _configure_default_logging,
    get_project_dir,
    project_path,
    set_project_dir,
    set_verbosity,
)
from .crops import (
    delete_crops,
    delete_orphan_crops,
    find_crop_offset,
    list_orphan_crops,
    remove_crops,
    save_crop,
)
from .export import (
    export_for_repository,
    export_to_10x,
    make_spatial_anndata,
    print_anndata_summary,
    summarize_anndata,
)
from .geometries import (
    check_points,
    check_polygons,
    correct_polygons,
    load_points_from_geojson,
    load_points_from_roi,
    load_polys_from_geojson,
    load_polys_from_roi,
    points_from_polygons,
    points_from_table,
    points_to_imagej_rois,
    polygons_to_geodataframe,
    polygons_to_imagej_rois,
    resolve_overlaps,
    save_polys_to_geojson,
    shift_polygons,
    simplify_polygons,
    subdivide_overlaps,
    to_crop_coordinates,
    to_original_coordinates,
    voronoi_cells,
)
from .images import (
    COMPOSITE_COLORS,
    describe_channels,
    make_composite_image,
    open_image,
    read_region,
    read_thumbnail,
)
from .plots import (
    BLACK_GREEN,
    build_gene_grid,
    plot_barcode_overlay,
    plot_by_obs,
    plot_crop_locations,
    plot_gene_overlay,
    plot_gene_overlays_for_list,
    plot_overlay_filtered,
    plot_polygon_area,
    plot_transcripts,
    zoom_bbox,
)
from .spatial_join import (
    aggregate_counts_by_polygon,
    aggregate_transcripts_by_polygon,
    assign_bins_to_polygons,
    assign_transcripts_to_polygons,
    bin_transcripts,
    read_cosmx_fov,
)
from .widgets import choose_channels, draw_bboxes, edit_polygons, launch_image_slicer

__version__ = "0.1.0"

_configure_default_logging()

# Every function without a leading underscore in the modules is public and listed here.
__all__ = [
    # config: project directory (inputs and outputs), default subfolders, messages
    "set_project_dir",
    "get_project_dir",
    "project_path",
    "CROPS_SUBDIR",
    "ROIS_SUBDIR",
    "POLYGONS_SUBDIR",
    "VISIUM_SUBDIR",
    "EXPORTS_SUBDIR",
    "OVERLAY_PLOTS_SUBDIR",
    "BIN_OVERLAYS_SUBDIR",
    "CLUSTER_OVERLAYS_SUBDIR",
    "GENE_OVERLAYS_SUBDIR",
    "TRANSCRIPT_PLOTS_SUBDIR",
    "set_verbosity",
    # images: reading large images
    "open_image",
    "read_region",
    "read_thumbnail",
    # images: multi-channel (eg 16-bit fluorescence) images to 8-bit RGB composites
    "describe_channels",
    "make_composite_image",
    "COMPOSITE_COLORS",
    # crops: saving a crop by its box, offsets of crops, removing crops
    "save_crop",
    "find_crop_offset",
    "remove_crops",
    "delete_crops",
    "list_orphan_crops",
    "delete_orphan_crops",
    # widgets: cropping, choosing regions, editing polygons (need %matplotlib widget)
    "launch_image_slicer",
    "draw_bboxes",
    "edit_polygons",
    "choose_channels",
    # geometries: ImageJ ROIs, cleaning, overlaps, coordinates, files
    "load_polys_from_roi",
    "load_points_from_geojson",
    "load_points_from_roi",
    "voronoi_cells",
    "correct_polygons",
    "subdivide_overlaps",
    "resolve_overlaps",
    "check_points",
    "check_polygons",
    "simplify_polygons",
    "to_original_coordinates",
    "to_crop_coordinates",
    "shift_polygons",
    "polygons_to_geodataframe",
    "points_from_polygons",
    "points_from_table",
    "points_to_imagej_rois",
    "polygons_to_imagej_rois",
    "save_polys_to_geojson",
    "load_polys_from_geojson",
    # spatial_join: measurements (Visium HD bins) to polygons, one row per cell
    "assign_bins_to_polygons",
    "aggregate_counts_by_polygon",
    # spatial_join, CosMx: one FOV as the image; transcripts to bins or directly to polygons
    "read_cosmx_fov",
    "bin_transcripts",
    "assign_transcripts_to_polygons",
    "aggregate_transcripts_by_polygon",
    # export: other tools (scanpy/squidpy, Trailmaker/Seurat), inspection
    "make_spatial_anndata",
    "export_to_10x",
    "export_for_repository",
    "summarize_anndata",
    "print_anndata_summary",
    # plots: polygons, bins, clusters and genes on the tissue
    "plot_crop_locations",
    "plot_overlay_filtered",
    "plot_polygon_area",
    "plot_barcode_overlay",
    "plot_transcripts",
    "zoom_bbox",
    "plot_by_obs",
    "plot_gene_overlay",
    "plot_gene_overlays_for_list",
    "build_gene_grid",
    "BLACK_GREEN",
]
