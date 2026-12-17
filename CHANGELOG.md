# Changelog

## 0.1.0 (first release)

spatial-sc-tools turns cell outlines into a cell-by-gene table with each cell on the tissue
image, for Visium HD and CosMx data.

- **Large images:** read lazily (only the pixels needed); multi-channel 16-bit images converted
  to 8-bit RGB composites (`make_composite_image`, `choose_channels`).
- **Crops for tracing in ImageJ:** an interactive cropper (`launch_image_slicer`) and exact crops
  by box (`save_crop`); every crop's position recorded in a manifest, so outlines drawn on a crop
  are moved back to the original image (`to_original_coordinates`), and the other way.
- **Cell outlines:** ImageJ ROI sets in and out (polygons, composite ROIs with holes, point ROIs);
  cleaning (`correct_polygons`); overlaps divided along the middle into an exact tiling
  (`resolve_overlaps`); cells from points within areas (`voronoi_cells`); simplification with
  shared borders (`simplify_polygons`); checks (`check_polygons`); GeoJSON files.
- **Interactive editor** (`edit_polygons`): inspect and fix outlines on the image, with review
  queues, snapping, points and Voronoi preview, undo, and export.
- **Counts per cell:** Visium HD 2 µm bins summed per outline (`assign_bins_to_polygons`,
  `aggregate_counts_by_polygon`), with checks for bins outside the tissue and polygons without
  counts; CosMx fields of view with transcripts, segmentation and images (`read_cosmx_fov`,
  `aggregate_transcripts_by_polygon`, `bin_transcripts`).
- **On the tissue:** polygons, bins, transcripts, clusters and genes (single and double staining,
  gene programs) plotted on the image, also as rotated views; gene grids.
- **Exports:** 10x files (eg Trailmaker, Seurat), spatial AnnData for scanpy/squidpy, and data
  packages for repositories.
- Two example notebooks (Visium HD, CosMx) on published data; 605 tests.
