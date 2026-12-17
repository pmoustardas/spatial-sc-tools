# spatial_sc_tools — Overview

A pipeline for VisiumHD spatial transcriptomics: load hand-drawn tissue ROIs,
assign real expression bins to them, cluster, and visualize — by cluster ("overlay") or
by individual gene ("pseudostaining").

## Modules

Everything is used as `sst.<function>` after `import spatial_sc_tools as sst`; the modules
only matter for finding the code. Every function without a leading underscore is public
and available as `sst.<function>`. (Four classes are returned by functions, not created
directly: `BBoxResult` from `draw_bboxes`, `PolygonEditor` from `edit_polygons`,
`ChannelChoice` from `choose_channels`, `CosMxFOV` from `read_cosmx_fov`.)

| Module | What | Functions |
|---|---|---|
| `config.py` | project directory, default subfolders, messages | `set_project_dir`, `get_project_dir`, `project_path`, `set_verbosity`, `*_SUBDIR` |
| `images.py` | reading large images lazily; multi-channel images to RGB composites | `open_image`, `read_region`, `read_thumbnail`, `describe_channels`, `make_composite_image`, `COMPOSITE_COLORS` |
| `crops.py` | crops of a slide: saving, manifest, offsets | `save_crop`, `find_crop_offset`, `delete_crops`, `list_orphan_crops`, `delete_orphan_crops`, `remove_crops` |
| `widgets.py` | interactive tools (need `%matplotlib widget`) | `launch_image_slicer`, `draw_bboxes`, `edit_polygons`, `choose_channels` |
| `geometries.py` | ImageJ ROIs in and out, cleaning, overlaps, coordinates, polygon files | `load_polys_from_roi`, `load_points_from_roi`, `load_points_from_geojson`, `points_from_table`, `points_from_polygons`, `points_to_imagej_rois`, `check_points`, `voronoi_cells`, `correct_polygons`, `simplify_polygons`, `resolve_overlaps`, `subdivide_overlaps`, `check_polygons`, `to_original_coordinates`, `to_crop_coordinates`, `shift_polygons`, `polygons_to_geodataframe`, `polygons_to_imagej_rois`, `save_polys_to_geojson`, `load_polys_from_geojson` |
| `spatial_join.py` | measurements to polygons, one row per cell (Visium HD bins; CosMx transcripts) | `assign_bins_to_polygons`, `aggregate_counts_by_polygon`, `read_cosmx_fov`, `bin_transcripts`, `assign_transcripts_to_polygons`, `aggregate_transcripts_by_polygon` |
| `export.py` | hand results to other tools | `make_spatial_anndata`, `export_to_10x`, `export_for_repository`, `summarize_anndata`, `print_anndata_summary` |
| `plots.py` | polygons, bins, clusters and genes on the tissue | `plot_overlay_filtered`, `plot_polygon_area`, `plot_barcode_overlay`, `plot_transcripts`, `plot_by_obs`, `plot_gene_overlay`, `plot_gene_overlays_for_list`, `build_gene_grid`, `zoom_bbox`, `plot_crop_locations`, `BLACK_GREEN` |

**Reading large images** (`images.py`). Every function that takes an image accepts a path or
an array, and reads only the region it shows. To read images yourself:

- `open_image(path, level=0)` — opens a TIFF lazily: an array-like object with the image's
  shape, from which only the pixels you slice are read from disk (`level`: pyramid level).
  JPEG/PNG files are read whole.
- `read_region(img, bbox)` — one region `(xmin, ymin, xmax, ymax)` of a path or array, as a
  numpy array, at full resolution. A bbox reaching past the image is cut to it, as in the
  plots (the region is then smaller than the bbox; entirely outside: empty); an image stored
  channels first is read as (H, W, C), with a warning.
- `read_thumbnail(path, max_px=2000)` — a small version for display (longest side at most
  `max_px`), using the file's pyramid if it has one; returns `(thumbnail, full_height,
  full_width)`.

**Multi-channel images** (eg fluorescence, 16-bit; `images.py`, `widgets.py`). The functions
of the package show images of shape (H, W) or (H, W, 3/4): an RGB or greyscale image, such as
an H&E slide or a CosMx `CellComposite`. An image with other channels (eg a CosMx
`Morphology2D` TIFF: 5 stains, 16-bit, stored channels first) is converted **once**, before
use, into an 8-bit RGB composite: each chosen channel is scaled between two limits (below:
black, above: full colour), given a colour, and the colours are added up, as in a
microscope's composite view. The composite has the same pixel grid as the original, so ROIs,
polygons and transcripts keep their coordinates; it is then given to any function as the
image. Nothing changes for images that are already RGB or greyscale (eg Visium HD H&E): these
functions are only used when called.

**Images stored channels first** (C, H, W), eg an RGB TIFF stored plane by plane or a
`Morphology2D` stack given directly, are read as (H, W, C) by the plots on the tissue,
`edit_polygons`, `make_spatial_anndata` and `export_for_repository`, with a warning: with 3 or
4 channels they are shown in colour; with other numbers only the first channel is shown (make a
composite for a proper view). `export_for_repository` writes the image file in its own layout
(channels first, original values). Every TIFF the package writes states its layout: an image with
several channels (other than RGB) is written channels first as an ImageJ hyperstack (axes "CYX";
ImageJ opens it as one image with its channels), greyscale and RGB as one page. Channels first is told from the TIFF's axis letters, else
from the shape (the first axis is the channels if it is the smaller outer axis and at most 16,
as for composites). `launch_image_slicer` does not take such images (an error says so).

- `describe_channels(img, *, channel_axis=None, channel_names=None, percentiles=None)`
  — a table of the channels (number, name, data type, min, the two percentiles, max), to
  choose channels and limits.
- `make_composite_image(img, *, channels=None, colors=None, limits=None, percentiles=None, channel_axis=None, channel_names=None, output_name=None, crops_subdir="processed microscopy images")`
  — the composite, returned as an array, or saved as a TIFF with `output_name` (path
  returned), with a record in the crop manifest (below).
- `choose_channels(img, *, channels=None, colors=None, percentiles=None, channel_axis=None, channel_names=None, output_name=None, crops_subdir="processed microscopy images", max_display_px=1500, figsize=(8, 8), switch_to_inline=True, y_direction="down")`
  — the same interactively (`%matplotlib widget`): one row per channel (on/off, colour,
  limits) and a live preview. The limits: a range slider over the full depth of the data
  type (eg 0-65535 for 16-bit, so a limit can go past the image's own values), its knobs
  starting at the default limits (the channel's own range, stray pixels left out), and two
  boxes (low, high) beside it for exact values, eg a dim channel too narrow to drag. **Done & close** keeps the choice and, if "Save as"
  has a file name, saves the full-resolution composite. Returns a `ChannelChoice`:
  `.channels`, `.colors`, `.limits`, `.path`, `.settings` (keyword arguments for
  `make_composite_image`, to make the same composite again without the widget) and
  `.code()` (that call as text, also shown when the widget closes). **Close without saving**
  closes it keeping nothing (`.closed_without_saving` is then True).

| Option | Default | What |
|---|---|---|
| `channels` | None: all (widget: all if at most 7, else the first 3) | channels by number (0 = first) or by name |
| `colors` | `COMPOSITE_COLORS` in order: blue, green, red, magenta, cyan, yellow, white; one channel alone: grey | one colour per channel, any matplotlib colour; `"green"` is pure green (#00ff00), as in microscope software (matplotlib's own "green" is dark green) |
| `limits` | None: from `percentiles` | one `(low, high)` intensity pair per channel (None for a channel: its percentiles) |
| `percentiles` | `None`: the **clip rule**: at each end 0.05 % of the pixels left out, at most 100, so stray hot or dead pixels do not squeeze the contrast while a sparse real signal (eg a few nuclei in a large field) keeps its range | the limits of a channel when none are given; `(low, high)`: those percentiles instead, eg `(1, 99.5)` for a stronger contrast (the brightest 0.5 % saturated). Estimated on every n-th pixel, about 4 million pixels per channel |
| `channel_axis` | None: from the TIFF's axis information, else the smaller of the first and last axes (at most 16 channels) | `0` channels first, `-1` channels last; images with more than 3 dimensions (eg z stacks) need one plane chosen first |
| `channel_names` | None: names stored in the TIFF (ImageJ labels, OME channel names), else "channel 0", ... | names of all channels in order, eg from a CosMx `Morphology_ChannelID_Dictionary.txt` |
| `output_name`, `crops_subdir` | None (not saved); `"processed microscopy images"` (`CROPS_SUBDIR`) | file name (.tif/.tiff); folder of the composite and its manifest record, as for the slicer's crops |

  The saved file is written as the slicer's crops are (RGB, lossless LZW, one page, no
  tiles), so ImageJ opens it directly for drawing ROIs. The limits used are printed. The
  input is read block by block, and closed again at the end; the composite itself is built
  in memory (H x W x 3 bytes: about 60 MB for a CosMx FOV).

  **Traceback in the crop manifest.** A saved composite gets a record in the manifest of its
  source (`<source>_crops_metadata.json` in `crops_subdir`), next to the slicer's records:
  its offset (the source's: (0, 0) for an original, the crop's offset for a composite of a
  crop), so `find_crop_offset`, `to_original_coordinates` and `draw_bboxes` find it; the source
  (`file_origin`: file name, `source_path`: path in the project or absolute);
  `crop_mode: "composite"`; and under `"composite"` how it was made: channels and their names,
  colours, limits, percentiles (if used), channel axis, the source's data type and shape, and
  the package version. A source not yet in any manifest gets the original entry, as the
  slicer gives it. Saving the same file name again replaces its record.

  ```json
  {"filename": "F001 composite.tif", "file_origin": "Morphology2D_F001.TIF",
   "source_path": "Morphology2D/Morphology2D_F001.TIF", "crop_x": 0, "crop_y": 0,
   "crop_width": 5472, "crop_height": 3648, "crop_mode": "composite",
   "composite": {"channels": [0, 1, 2], "channel_names": ["DAPI", "PanCK", "CD45"],
                 "colors": ["blue", "green", "red"], "limits": [[300, 10000], [400, 6000], [350, 7000]],
                 "percentiles": null, "channel_axis": 0, "source_dtype": "uint16",
                 "source_shape": [5, 3648, 5472], "made_by": "spatial_sc_tools 0.1.0 make_composite_image"}}
  ```

  ```python
  sst.describe_channels(MORPH)                    # eg fov.images["Morphology2D"]
  choice = sst.choose_channels(MORPH, channel_names=["DAPI", "PanCK", "CD45", "CD3", "Membrane"],
                               output_name="F001 composite.tif")
  # later cells, or without the widget:
  IMAGE = choice.path                             # or:
  IMAGE = sst.make_composite_image(MORPH, channels=[0, 1, 2], colors=["blue", "green", "red"],
                                   limits=[(300, 10000), (400, 6000), (350, 7000)],
                                   output_name="F001 composite.tif")
  ```

## Pipeline order

1. **Crop the slide image** (`widgets.py`, `crops.py`) — for tracing ROIs in ImageJ (notebook-only tool)
   
   - `launch_image_slicer(input_file_path, ..., *, crops_subdir="processed microscopy images", y_direction="down", box_color="black", intensity_scaling="global", intensity_percentiles=None, min_box_px=100, max_grid_drawn=100, confirm_crops_above=200, box_margin=0.03)` — interactive crop-selection widget
      
   * The function expects the path of the source image (relative paths: inside the project directory, see "Project directory and subfolders").
   * **Box colour** (next to the mode; `box_color="black"` sets the start): colour of the box drawn and of the grid preview, eg white or yellow on a dark fluorescence image.
   * **Close without cropping** closes the cropper without saving; after a first save it reads **Close** (the crops saved stay). Closing frees its memory and switches plots back to inline. The note left in its place, and the summary of **Save & finish**, count every crop saved since the cropper opened and repeat the notes (blue) and warnings (amber) of the session, each once.
   * Two modes, chosen at the top: **Define box** (selected when the cropper opens): drag a rectangle on the preview and save it as one crop (**Save crop**; in Slice mode the button reads **Save crops**); **Slice**: cut the whole image into a grid, by number of parts ("Define subdivisions", `default_grid` x `default_grid`, 4 x 4 by default) or by tile size ("Define slice size"). The grid is drawn as soon as Slice is chosen and follows every change of the numbers while they are typed, with its size in the status box (eg "Grid: 4 x 2 = 8 crop(s) of 500 x 750 px"); with more than 100 parts on a side (`max_grid_drawn`) it is counted but not drawn. The grid starts at the top left of the view, so smaller remainder tiles are at the bottom and right of the view, and crops are saved row by row from there; with `y_direction="up"` (the image's first row at the bottom of the view) the rows therefore start at the image's last row (y down, the default: unchanged). "Save crops" and "Save & finish" save the grid the numbers give at the moment of the click (there is no preview button); a grid of more than 200 crops (`confirm_crops_above`; None: never asked) is saved only after a second click (the first one asks, in amber). The controls are above the preview and the messages in a box of fixed height below it ("Saving ..." while a save runs, then the result); the preview fills its figure (no margins). The Slice inputs are shown only in Slice mode, so the preview moves down a little when switching to it.
   * **Boxes, on release:** a light grey margin around the image (3 % of its longer side; `box_margin`) lets a drag end there and still count; when the mouse button is released the box is cut to the image and made at least `min_box_px` (default 100) image pixels on each side: a new box from where the drag started (at the image border, or corner, if it started in the margin) in the direction dragged, the other way where the image ends; a resized box keeps the edge not moved. A plain click draws no box. Eg a drag from (-50, 100) to (-10, 350) gives the box (0, 100)-(100, 350). An image with a side shorter than `min_box_px` is refused ("The image is too small for boxes").
   * The function does not return direct outputs. When called it launches an interactive ui where source image can be cropped; the crops are saved in `crops_subdir` of the project directory (default `processed microscopy images/`). Every function that reads crops or their manifest (`to_original_coordinates`, `polygons_to_imagej_rois`, `draw_bboxes`, `remove_crops`) takes `crops_subdir` with the same default: if you change it, set it once in the notebook (eg `CROPS_SUBDIR = "my crops"`) and pass it to all of them.
   * The crop manifest (`<image>_crops_metadata.json` in `processed microscopy images/`) lists each crop's position, plus an entry for the original image itself (offset 0, 0, `crop_mode: "original"`). Saving a crop again (same file name, which is overwritten) replaces its record instead of adding a second one. Crop file names encode only the position, `<image>_cropped (<x> x <y>).tif`: two crops at the same corner but of different sizes get the same name, and the later one replaces the earlier. That gives a **warning** (shown in the cropper) with the overwritten crop's position, size and date, so it can be recreated, and the new record lists each overwritten version under `"overwritten"` (date, position, dimensions), oldest first.
   * **Crops of a crop.** The slicer can be opened on a crop (or a composite) listed in the crop manifest, eg to cut a smaller piece for tracing. The status box then says, from the start: "A cropped image has been loaded instead of an original. All coordinates and offsets will be output relative to its original image, not the crop itself." / "Original image: <original>" / "This crop sits at (x, y) in relation to it." Its crops are then crops of the **original image**: their offsets, and the `(<x> x <y>)` in their names, are positions in the original, and they are named like the original's own crops (eg cut from `slide_cropped (25160 x 28670).tif` at (2000, 1000) in it: `slide_cropped (27160 x 29670).tif`), after the nearest image whose pixels they show (a crop of a composite, or of a crop of one, is named after the composite). A crop with the corner of an earlier one replaces it, with the usual warning when the size differs. They are recorded in the original's manifest with `file_origin` the original, and `parent`, `parent_x`, `parent_y` give the crop they were cut from and the position in it. So `to_original_coordinates`, `draw_bboxes` and `polygons_to_imagej_rois(offset_rois_to_crop=...)` place them correctly, and `plot_crop_locations` / `delete_crops` show and number them among the original's crops. The crop's record is looked for in `crops_subdir`, then in the folder of the crop file itself: found there, a warning says that crops and manifests are in two folders (the new crops are recorded in `crops_subdir`); the cropper shows it in amber as soon as it opens (also the warning for an offset known only from the name), with the folders relative to the project folder (eg “my crops/”). Found nowhere, but the crop's name has a `(<x> x <y>)` offset: that offset is used, with a warning to check it, and the new crops are named after that crop (`<crop>_cropped (<x> x <y>)`, x, y in the original) and recorded at their position in the original (`parent_offset_from: "file name"`; as the original's name is unknown, they are listed under the crop, not by `plot_crop_locations` of the original).
   * **Crop format**, chosen with the toggle in the cropper (or `launch_image_slicer(..., crop_format="tiff" | "jpeg", jpeg_quality=95)`): both open directly in ImageJ/Fiji as one colour image.

     | Button | File | Size | Pixel error vs the slide |
     |---|---|---|---|
     | Save TIFF crops (lossless) — default | `.tif`, LZW, 8-bit RGB (like crops saved from Photoshop) | large | none |
     | Save JPEG crops (small) | `.jpg`, quality 95, full colour resolution | about 7 x smaller | small: below 1 grey level on average, up to about 20 at sharp edges |

     TIFF crops larger than 4 GB must be saved as BigTIFF, which ImageJ again opens only through Bio-Formats (a warning says so); JPEG crops cannot be larger than 65 500 px on a side.
   * **Images that are not 8-bit** (eg 16-bit fluorescence) are saved as 8-bit crops: a low and a high value become 0 and 255, values outside are clipped. By default they are set by the **clip rule**: at each end 0.05 % of the pixels left out, at most 100, so stray hot or dead pixels do not squeeze the contrast while a sparse real signal (eg a few nuclei in a large field) keeps its range (eg one hot pixel at 60000 in an image of 1000-2000 is ignored); `intensity_percentiles=(low, high)` uses two percentiles instead (`(0, 100)`: the plain min..max). `intensity_scaling="global"` (default): over the **whole image**, so all crops of an image share one contrast; `"local"`: over each crop, so a crop may look brighter or darker than the preview and than other crops (an amber note in the cropper's status box says so, from the start). The global range is read once per cropper session, on the first save, strip by strip from an exact histogram of the values (8/16-bit; other types: 65 536 bins): little memory for any image size (20 000 x 20 000 16-bit image: 65-81 MB, 1-2 s from cache, longer read cold from disk). Each crop's manifest entry records `intensity_scaling`, the rule (`intensity_clip`) or the percentiles (`intensity_percentiles`), and `intensity_range` (original value = low + pixel / 255 x (high - low), within the range). 8-bit images (eg H&E) are saved as they are.
   * The rest of the pipeline accepts both formats: `to_original_coordinates` (with or without the file extension in the name), `draw_bboxes`, `polygons_to_imagej_rois(offset_rois_to_crop=...)` and the plotting functions read `.jpg` crops too (loaded whole, not lazily: fine for crops).

   - `save_crop(image, bbox, *, crops_subdir="processed microscopy images", crop_format="tiff", jpeg_quality=95, intensity_scaling="global", intensity_percentiles=None)` (`crops.py`) — **one crop by its box, without the widget**: the slicer's crop for a box known in numbers (a crop that can be made again exactly, eg in a script or an example notebook). `bbox = (xmin, ymin, xmax, ymax)` in pixels of `image`, whole numbers, `xmax`/`ymax` exclusive (as `read_region`): the crop is `img[ymin:ymax, xmin:xmax]`. The box must lie inside the image: a box reaching past it (or empty, or not whole numbers) is an error, not cut to the image, so the crop is always the box asked for. The crop is written and recorded exactly as a box saved in the slicer (same file name `<original>_cropped (<x> x <y>).tif`/`.jpg`, file format, manifest record with `crop_mode: "bbox"`, pixel sample, the warning when it replaces a crop of another size), so `to_original_coordinates`, `draw_bboxes`, `plot_crop_locations` and the other crop functions use it in the same way; `crop_format`, `jpeg_quality` and the intensity options are those of the slicer. `image` is a path (relative: inside the project directory), not an array, as the crop is recorded under its file name; a crop listed in a manifest can be cropped again (its crop is then a crop of the original, as in "Crops of a crop" above); images stored channels first are refused, as by the slicer. Returns the path of the crop. Example: `crop = sst.save_crop("slide.tif", (100, 100, 900, 700))` (100 px off each side of a 1000 x 800 image) → `slide_cropped (100 x 100).tif`, and `sst.find_crop_offset(crop.name)` gives `((100, 100), "manifest")`.
   - `find_crop_offset(image_name, crops_subdir="processed microscopy images")` (`crops.py`) — where an image sits in its original image, and how that was found: returns `(offset, source)` with `source` one of `"original"` (offset (0, 0)), `"manifest"` (a crop listed in the manifest), `"filename"` (read from a `(<x> x <y>)` in the name) or `"unknown"` (offset `None`). `to_original_coordinates` and `draw_bboxes` use the same lookup.
     * **Is it still the same image?** Names are what links an image to its position, so an image file is checked against its manifest record whenever it is looked up and the file is found (`find_crop_offset`, `to_original_coordinates`, `polygons_to_imagej_rois(offset_rois_to_crop=...)`, `draw_bboxes`, `make_composite_image`, the slicer): its **size** (width x height, read from the file's header, under 1 ms; every record has it) and a **pixel sample**: 15 evenly spaced pixels in each of the top, middle and bottom rows, stored in the record (`pixel_sample`) when the crop or composite is saved, and read back from those three rows only (5-12 ms for a 400 MB crop). If either differs (the sample by more than 5 grey levels on average, so that saving a JPEG crop again, or saving a TIFF again with other compression, is not reported; 45 pixels recognise another image under the crop's name, they cannot prove that an image is untouched), a warning says: "It seems the image '...' has been altered since it was created (...). Please check alignment with your data: image position data might be wrong." The offset is still given. `draw_bboxes` shows the warning above the image. Not checked: other header fields (channels, bit depth, compression, file size, date), which change with harmless re-saves and do not affect positions; and a missing file. A hash of the whole file was considered and not used: it would need the file read completely, would warn on any re-save, and would not catch the commonest mistake, a wrong image name (see `to_original_coordinates`).
   - `plot_crop_locations(img, *, crops_subdir="processed microscopy images", output_name=None, subdir="Overlay plots", figsize=(10, 10), extra_boxes=None, box_color="red", show_labels=True, max_px=2000, background_alpha=1, y_direction="down")` (`plots.py`) — the whole image, small (from its pyramid), with every crop made from it (the crop manifests in `crops_subdir`; composites, which cover the whole image, are left out) outlined and numbered. Returns a table of the crops, numbered as in the plot (`filename`, `crop_x`, `crop_y`, `crop_width`, `crop_height`, `crop_mode`, `date`). `extra_boxes=[(name, bbox), ...]` outlines other regions too (dashed), eg the `draw_bboxes` regions.
   - `delete_crops(img, crops, *, delete="both", crops_subdir="processed microscopy images", dry_run=False)` (`crops.py`) — deletes crops of the original image `img` (path or file name): `crops` is a list of crop numbers as `plot_crop_locations` shows and lists them (1, 2, ...), or of crop file names (mixed works; one number or name too). `delete="both"` (default): the file and its manifest record(s); `"file"`: only the file (the record stays, as a note of where the crop was); `"record"`: only the record(s) (the file stays; its offset then comes only from the `(<x> x <y>)` in its name, with a warning). `dry_run=True` only reports. Returns a table (`filename`, `file_deleted`, `records_removed`). Unknown numbers or names raise an error listing the crops, before anything is deleted. After deleting, the remaining crops are numbered anew. Orphan crops (next entry) are not among an image's crops.
   - `list_orphan_crops(*, crops_subdir="processed microscopy images")` / `delete_orphan_crops(crops, *, delete="both", crops_subdir="processed microscopy images", dry_run=False)` (`crops.py`) — **orphan crops**: crops whose original image is not known, so no original's crop table (`plot_crop_locations`, `delete_crops`) lists them: crops of a crop that is in no manifest (placed by the offset in that crop's name, with a warning when saved) and crops of a composite made from a crop (placed right, but recorded under the crop). `list_orphan_crops` gives a table numbered from 1 (`filename`, `parent`, `crop_x`, `crop_y` (position in the original), `crop_width`, `crop_height`, `reason`, `date`, `file_exists`); `delete_orphan_crops` takes those numbers or file names, with the options of `delete_crops`. A crop of a crop recorded in another folder (its original's entry is in that folder's manifest) is a crop of that original, not an orphan.
   - `remove_crops(records, manifest_name, indices_to_remove, *, crops_subdir="processed microscopy images")` (`crops.py`) — deletes unwanted crops and their manifest records: `records` is the manifest's list (as loaded from the JSON file), `indices_to_remove` the positions in it. (Older interface, kept; `delete_crops` is simpler.)

2. **Load and clean ROI polygons** (`geometries.py`)
   
   - `load_polys_from_roi(filename, *, subdir="ROIs", max_vertices=1000, max_composite_path_vertices=1000, keep_holes=False)` — parses an ImageJ ROI zip into (name, Polygon) pairs
     
   * The function expects the file name of the ROI zip saved from ImageJ (eg `"RoiSet.zip"`).
   * The function accepts the optional arguments (by name):

     | Option | Default | What it does |
     |---|---|---|
     | `subdir` | `"ROIs"` | folder of the zip, inside the project directory (where `polygons_to_imagej_rois` saves too); `""`: the project directory itself |
     | `max_vertices` | `1000` | polygon ROIs with more vertices are skipped, with one warning naming each with its vertex count (as `check_polygons`' limit; only for efficiency); `None`: no limit |
     | `max_composite_path_vertices` | `1000` | the same for each outline of a composite ROI; `None`: no limit |
     | `keep_holes` | `False` | composite ROIs (shapes combined in ImageJ, eg one minus another) keep their holes. By default holes are dropped (with a warning), by design, and so are parts lying inside another part (eg drawn in a hole). With `True` each composite ROI is rebuilt as ImageJ fills it (its outlines combined by "exclusive or", the even-odd rule ImageJ uses when reading composite ROIs): parts with their holes, and a part inside a hole as a polygon of its own. Composite parts are named `<roi>_part1`, `<roi>_part2`, ...; a composite ROI that gives one polygon (eg an outline with holes, as `polygons_to_imagej_rois` writes it) keeps its own name, with or without `keep_holes`, so it reads back under the name written (by default without its holes). |

   * Files in the zip that are not ROIs (eg a zip inside the zip) are skipped, with a warning naming them.

   * It returns the list of `(name, Polygon)` pairs (eg `rois = sst.load_polys_from_roi("RoiSet.zip")`) and logs how many were read.
   * Point ROIs in the file are skipped (with a warning): read them with `load_points_from_roi`.

   **Alternative: cells from points (Voronoi).** Instead of drawing every cell, mark one point
   per cell (eg each nucleus, with ImageJ's point or multi-point tool) and outline the areas
   the cells fill (eg a tissue layer) as polygon ROIs, in the same ROI set or another.

   - `load_points_from_roi(filename, *, subdir="ROIs")` — the point ROIs of an ImageJ ROI zip as `(name, Point)` pairs: a single-point ROI keeps its name, the points of a multi-point ROI are named `<roi>_<k>` (k = 1, 2, ...). A point at exactly the position of an earlier one is left out (warning).
   - **Other sources of points** (all give `(name, Point)` pairs, for `voronoi_cells`, `check_points` and the editor's `points=`):
     * `load_points_from_geojson(file_name, *, subdir="Polygon files", return_field_names=False)` — the Point features of a GeoJSON file (a MultiPoint gives `<name>_1`, `<name>_2`, ...), with their extra fields; other features are left out (read them with `load_polys_from_geojson`, which in turn leaves the points out). `save_polys_to_geojson` writes points too, so areas and nuclei can share one file (the editor's GeoJSON export does that).
     * `points_from_table(table, *, x="x", y="y", name=None, prefix="point_")` — from a DataFrame or dict of columns, eg nucleus centroids exported as CSV by Cellpose, StarDist or QuPath (`pd.read_csv(...)`); rows without a position are left out (warning); without a name column the points are named `point_001`, ...
     * `points_from_polygons(polygons, *, method="centroid", name_column="id")` — one point per polygon, named as it, eg to tile an area again with Voronoi cells from cells segmented elsewhere: the centroid, or a point inside where the centroid falls outside a concave shape (a message counts them); `method="inside"`: always a point inside.
   - `points_to_imagej_rois(points, output_name, *, subdir="ROIs", offset_rois_to_crop=None, crops_subdir=...)` — points as ImageJ point ROIs (one per point, positions rounded to whole pixels), read back under their names by `load_points_from_roi`. `polygons_to_imagej_rois(..., points=points)` writes polygons and points into one file (the editor's ImageJ export does that).
   - `voronoi_cells(points, areas, *, clean_areas=False, overlap_method="resolve_overlaps", overlap_options=None, name_column="id")` — divides each area among the points inside it: every location goes to the nearest point in that area, and each point's cell is clipped to the area. Returns `(name, Polygon)` pairs named `<area>_<point>`, the same kind of list as `load_polys_from_roi`, so everything downstream (`to_original_coordinates`, `check_polygons`, `edit_polygons`, `polygons_to_imagej_rois`, `polygons_to_geodataframe`, ...) works unchanged.
     * The cells of an area cover it exactly, without overlaps. **The areas themselves must not overlap**, or their cells overlap too (a warning gives the total). `clean_areas=True` cleans the areas first, as ROI polygons are cleaned: holes removed (a warning names the areas that had them), `correct_polygons` (orientation, self-intersections, near-duplicates), then `resolve_overlaps` (default; `overlap_method="subdivide_overlaps"`: the alternative method) without its plot; the points are then assigned to the cleaned areas. Options for the chosen function go in `overlap_options`, eg `{"simplify_px": None}` (`resolve_overlaps`) or `{"snap_tolerance": 0.1}` (`subdivide_overlaps`). Only the areas are changed; the points are not involved in the cleaning.
     * Each point belongs to the first area containing it (on the border counts as inside). Points outside every area, and areas without points, are reported in a warning. An area with one point becomes one cell.
     * In a concave area (eg a U shape), the part nearest to a point can be cut off from it by the area's border, so its cell would be in two pieces. The cut-off piece is removed from that cell and shared among the neighbouring cells it touches, each part going to the nearest of their points, so every cell is one polygon around its point. A part that touches no cell is left out (a warning gives its area).
     * Hand-drawn areas can have many vertices: `load_polys_from_roi` reads up to 1000 per ROI by default; for more, `max_vertices=None`.
     * **Checking and fixing the points before making cells:** `check_points(points, areas)` lists what `voronoi_cells` would report, as a table (the columns of `check_polygons`): points outside every area (`point_outside`: no cell), points at the same position as another (`duplicate_points`: left out), points in more than one area (`point_in_several_areas`: to the first), areas without points (`area_without_points`: no cells) and areas with one point (`area_one_point`: one cell). `edit_polygons(polygons=areas, points=points)` edits points and areas together (mode **Points (p)**, see the editor), with these problems in its status line and the table as a review queue (`focus=sst.check_points(points, areas)`); `editor.points()` gives the edited points, `editor.cells(clean_areas=True)` the cells (`voronoi_cells`).

     ```python
     points = sst.load_points_from_roi("RoiSet.zip")
     areas = sst.load_polys_from_roi("RoiSet.zip", max_vertices=None)
     cells = sst.voronoi_cells(points, areas, clean_areas=True)   # then as any polygon list:
     cells, x_off, y_off = sst.to_original_coordinates(cells, CROPPED_IMAGE_NAME)
     sst.polygons_to_imagej_rois(cells, "voronoi_cells.zip", offset_rois_to_crop=CROPPED_IMAGE_NAME)
     ```

   - `correct_polygons(polygons, overlap_threshold=0.6, *, keep_holes=False, return_issues=False)` — cleans the polygons in four steps, in this order:
     0. **Holes are removed** (unless `keep_holes=True`), by design: only each polygon's outline is used, as holes would make resolving overlaps (`subdivide_overlaps`) much harder. Reported as `holes_removed`. ROIs from `load_polys_from_roi` have none already (holes of composite ROIs are dropped when reading); this covers other sources (GeoJSON, GeoDataFrames, ...). A polygon drawn inside a removed hole then lies inside the filled outline and is removed as a near-duplicate, as the loader does.
     1. **Near-duplicates**: when two polygons overlap by more than `overlap_threshold` (default 0.6) of the **smaller** one's area, only the larger is kept (of two equal ones, the first in the list). Polygons are taken from the largest down, each kept unless it is a near-duplicate of a larger polygon already kept, so the result does not depend on the order of the list. Note that a small polygon lying mostly inside a large one counts too.
     2. **Invalid outlines** (eg crossing themselves) are repaired with `shapely.make_valid`: every area the outline encloses is kept, split into valid pieces (zero-width spikes and folds are left out). Of several pieces, the one with the largest area *outside the other polygons* is kept; usually the largest piece, and reported as `kept_not_largest` when not, so it can be checked with `edit_polygons`.
     3. **Orientation**: every polygon is made counterclockwise (holes clockwise). Without `keep_holes`, a hole produced by a repair is removed too.

     With `keep_holes=True` holes stay throughout: areas exclude them, so a cell drawn in another one's hole is not a near-duplicate of it. Use `resolve_overlaps` next (`subdivide_overlaps` does not handle holes and warns).

   * Fast: overlapping pairs are found with a spatial index (STRtree) and their overlaps computed at once.
   * It returns the kept polygons, in their original order (eg `corrected_rois = sst.correct_polygons(rois)`), and logs a summary. With `return_issues=True` also a table (`polygon_1`, `polygon_2`, `issue`, `description`) of what was done: `duplicate` (polygon_1 removed as a near-duplicate of the larger polygon_2, with the overlap), `repaired` (the reason, number of pieces, area left out), `kept_not_largest` (polygon_2: the polygon covering the largest piece), `empty`, `holes_removed`, `multipart` (a polygon made of several separate parts, eg from a GeoJSON file of another program: kept as it is, its parts cleaned like polygons, holes and orientation; `resolve_overlaps` then keeps its largest part). It has the columns of the `subdivide_overlaps` and `check_polygons` tables, so they can be combined (`pd.concat([correct_issues, issues])`) and passed to `edit_polygons(focus=...)`; a polygon removed as a duplicate is shown there if the list before cleaning is given as `reference`.

   - `simplify_polygons(polygons, tolerance_px=1.0, *, simplify_outer_edges=True, close_junctions_px2=None)` — fewer vertices, same shapes, **with neighbours keeping identical borders**: each border shared by two polygons is simplified once (so no gaps or overlaps appear), and the ends of each shared border (where it meets another neighbour or the outside) stay in place. Uses GEOS coverage simplification (Visvalingam-Whyatt): corners whose triangle is smaller than about `tolerance_px`² are removed. `simplify_outer_edges=False` simplifies only the shared borders. Takes `(name, Polygon, ...)` tuples (extra fields kept) or a GeoDataFrame.
     * Meant for polygons that tile an area along shared borders: CosMx cells, `voronoi_cells`, ROIs after `resolve_overlaps` (which uses it itself, `simplify_px`). Polygons whose borders do not match their neighbours exactly give a warning; there the borders may not stay identical.
     * **Junctions.** Outlines traced along pixel edges (CosMx cells) do not meet in one point where three cells meet: each cuts the shared pixel corner, leaving a 0.25 px² triangle (four cells: a 0.5 px² diamond). The three corners of such a gap are border ends, so they stay fixed. `close_junctions_px2=0.5` first closes every gap up to that area that is bordered by three or more polygons: its centroid is inserted into each of them, between their two corners of the gap, so the junction becomes one point shared by all, and the former corners can be simplified away. Gaps between only two polygons (eg a background pixel between two cells, 1 px²) are left open. The result is still an exact tiling.
     * At every tolerance the borders stay shared and the ends of shared borders stay in place. Simplified outlines move some transcripts or bins near the borders to the neighbouring cell: for the most exact counts, count on the unsimplified outlines.

     ```python
     cells_light = sst.simplify_polygons(fov.cells, 2, close_junctions_px2=0.5)   # eg before editing or ImageJ export
     ```

   - `polygons_to_imagej_rois(polygons, output_name, *, subdir="ROIs", name_column="id", offset_rois_to_crop=None, crops_subdir="processed microscopy images")` — saves polygons as an ImageJ ROI .zip, to inspect them in ImageJ/Fiji (ROI Manager > More > Open) on top of the image, or to share them.

   * The function expects the following obligatory arguments - the polygons, and the file name to write (eg: `"cleaned_rois.zip"`).
     The polygons can be a list of (name, Polygon) pairs (eg: the output of `load_polys_from_roi`, `correct_polygons`, `resolve_overlaps` or `to_original_coordinates`) or a GeoDataFrame (eg: gdf, after filtering); for a GeoDataFrame the ROI names are taken from the `id` column, or from another column with `name_column=` (eg a cluster label column you added to gdf).
   * The function accepts the optional arguments (by name):

     | Option | Default | What it does |
     |---|---|---|
     | `subdir` | `"ROIs"` | folder to save in, inside the project directory (where `load_polys_from_roi` looks too) |
     | `name_column` | `"id"` | GeoDataFrame only: the column with the ROI names |
     | `offset_rois_to_crop` | `None` | the crop the ROIs should line up with in ImageJ (eg: `CROPPED_IMAGE_NAME`). Polygons in full-image coordinates (after `to_original_coordinates`) are shifted back by that crop's offset. `None` writes the coordinates unchanged |
     | `crops_subdir` | `"processed microscopy images"` | folder of the crop manifest, used with `offset_rois_to_crop` (as in `to_original_coordinates`) |
     | `points` | `None` | `(name, Point)` pairs written into the same file as point ROIs (eg nuclei with their areas), shifted with `offset_rois_to_crop` too |

   * The function returns the path of the written file, `<project>/<subdir>/<output_name>`. `.zip` is added if missing.
   * Good to know:
     - Coordinates are rounded to whole pixels (an info line says so on every export, and the editor's status line too), so `load_polys_from_roi` reads the file back exactly. A polygon that rounding would make invalid (eg cells traced along pixel edges, as CosMx's, whose outline then touches itself), or that was invalid already, is repaired first, keeping its rounded vertices so it still meets its neighbours; one smaller than about a pixel is left out. Both are named in the info line.
     - `load_polys_from_roi` skips ROIs with more than 1000 vertices by default (treated as freehand shapes; `max_vertices`).
     - A polygon made of several parts is written as one ROI per part (`<name>_part1`, `<name>_part2`, ...). **A polygon with holes is written as a composite ROI** (its outline and each hole as a closed path, in the directions ImageJ uses), which ImageJ opens with its holes and `load_polys_from_roi(..., keep_holes=True)` reads back identical (by default its holes are dropped again; its name is kept either way).
     - Missing or empty polygons are skipped; repeated names get `-2`, `-3`, ... Each of these is reported in a warning.

     ```python
     # ROIs after cleaning, back onto the crop they were drawn on
     sst.polygons_to_imagej_rois(translated_rois, "cleaned_rois.zip", offset_rois_to_crop=CROPPED_IMAGE_NAME)
     # only the cells kept after filtering, named by their id
     sst.polygons_to_imagej_rois(gdf[gdf["id"].isin(cells.obs["id"])], "kept_cells.zip",
                                 offset_rois_to_crop=CROPPED_IMAGE_NAME)
     ```


3. **Resolve overlapping polygons; move to full-slide coordinates** (`geometries.py`)

   Two functions: **`resolve_overlaps`, the one to use** (the default wherever cells are subdivided: all overlaps at once, a fair split along their middle, an exact tiling) and the alternative `subdivide_overlaps` (pair by pair, along a path through each overlap). `resolve_overlaps` is faster, reports fewer issues, loses almost no area that a polygon covers alone, and gives an exact tiling; `subdivide_overlaps` is kept for comparison.

   **Holes** (optional: `keep_holes=True` when loading and correcting) are kept by every function that reads, writes, moves or uses polygons: `load_polys_from_roi` / `polygons_to_imagej_rois` (composite ROIs), `save_polys_to_geojson` / `load_polys_from_geojson`, `to_original_coordinates` / `shift_polygons`, `polygons_to_geodataframe`, `simplify_polygons`, `check_polygons`, `correct_polygons`, `resolve_overlaps`, `assign_bins_to_polygons` / `assign_transcripts_to_polygons` (a bin or transcript in a hole is not in the cell; in a cell drawn in the hole, it is that cell's), `make_spatial_anndata` (WKT), `export_for_repository` (GeoParquet), and the plots (holes drawn open, also in `edit_polygons`, where hole vertices are edited like outline vertices). `subdivide_overlaps` does not handle holes (it warns).

   - `resolve_overlaps(polygons, plot=True, *, close_gaps_px=0.5, sample_spacing=0.5, max_line_vertices=8, simplify_px=0.5, return_issues=False, figsize=(30, 30), y_direction="down")` — divides every overlap the way one would by hand. The area each polygon covers alone is **not changed**; only overlaps are divided. All polygons are handled together, the result does not depend on their order (they are worked on in name order), and neighbours share their borders exactly (an exact tiling: no overlaps, no gaps between them).
     * **Two polygons overlapping**: the overlap's outline has two sides, the stretch along A's drawn outline and the stretch along B's (where the outlines run together, that stretch is split at its middle). The overlap is divided along the **middle line between the two sides, from one point where the outlines cross to the other** (from the middle of a shared stretch), as one would by hand; the line is simplified to at most `max_line_vertices` (default 8), staying inside the overlap (within 0.1 px). Tiny extra crossings near an end (bits under 2 px or a third of the side) are ignored.
     * **One polygon drawn right across the other** (a cross), **or up to its far edge**: dividing would cut a polygon in two, so the overlap goes whole to the polygon that would otherwise be cut; if both would be (a cross), to the one that keeps more, and the other loses its smaller cut-off part (`pieces_dropped`; `subdivide_overlaps` drops the small parts of both).
     * **Three or more polygons overlapping** (a junction): each point goes to the polygon whose own area is nearest, so they meet in one point.
     * **Gaps** are kept (they may be true empty space or area to exclude); only **enclosed narrow gaps** are closed: a gap piece no wider than `close_gaps_px` (px, the largest circle that fits inside; default 0.5, `0`/`None`: off) with two or more polygons around it and no opening to the outside is divided between those polygons exactly like an overlap (middle line), so no polygon loses area. Gaps opening to the outside, wider gaps and holes stay.
     * Steps: all outlines together cut the plane into pieces (covered by one polygon, several, or none); each overlap piece is divided as above (middle lines from a Voronoi diagram of points every `sample_spacing` px along the sides); each polygon is put together from its pieces (a separate bit of overlap goes to the neighbour next to it). Finally all borders between cells are simplified with `simplify_polygons(..., tolerance_px=simplify_px, simplify_outer_edges=False)` (default 0.5 px, `None`: off): outlines facing the outside or a gap stay as drawn. The dividing lines are already simple, but where they meet the drawn outlines (junctions, outlines drawn almost on top of each other) many short pieces remain, which this removes.

     **Holes** are kept (from `load_polys_from_roi(..., keep_holes=True)` and `correct_polygons(..., keep_holes=True)`), and a cell inside another one's hole is left as it is. A polygon lying entirely inside others has no own area and is removed (`contained`). With `return_issues=True` also a table, as for `subdivide_overlaps` (`contained`, `pieces_dropped`, `pieces_moved` (both from 1 px²; smaller ones only counted in the log), `repaired_input`, `empty` (a missing polygon, left out), `multipart_input`, and the final check's `invalid`, `overlap`, `multipart`, `empty`).

     **Polygons in several parts** (MultiPolygons) do not come from ImageJ ROIs or CosMx cells, but can from a GeoJSON file of another program (QuPath, QGIS), from your own geopandas steps, or from `voronoi_cells` (an area in two parts holding one point). `resolve_overlaps` keeps only the largest part of each, with a warning naming them, and lists the rest as `multipart_input`.

   - `subdivide_overlaps(polygons, plot=True, *, return_issues=False, cut_points="farthest", snap_tolerance=None, figsize=(30, 30), y_direction="down")` — splits overlapping regions along their real shared boundary, resolves all overlaps between polygons: cuts along the shared boundary, then automatically removes any overlap left over. No manual cleanup step needed.

   * The function expects the polygons to resolve (eg the output of `correct_polygons`). The list you pass is not modified: the function returns a new list.
   * The function accepts the optional arguments such as plot=True or False, `return_issues=True` (see below), and `cut_points`. The plot of the result (`plot=True`) has the size `figsize` and y downwards as in ImageJ (`y_direction="down"`, default; `"up"`: upside down).
   * `cut_points` chooses where to cut an overlap whose outlines cross in more than two points:
     - `"farthest"` (default): between the two crossing points farthest apart. Such an overlap is always cut.
     - `"shared_point"`: from the one crossing point that lies on both polygons to the crossing point outside both polygons farthest from it. If there is no such single point, no boundary cut is made and the overlap is trimmed instead.
   * `snap_tolerance` (a distance in pixels, eg `0.01`; default `None`: off) cleans up each pair right after its overlap is resolved, before the next comparisons: vertices of the two polygons closer together than this get exactly the same coordinates (an existing vertex, the first polygon's if it has one); consecutive vertices that coincide are merged; and vertices lying within this distance of the line through their neighbours (needless points on straight edges, tips of zero-width spikes) are removed. Cutting leaves many nearly coinciding vertices, which can make a polygon pinch itself and become invalid, eg after shifting it to full-slide coordinates. A clean-up is only kept if the polygon stays valid and no overlap is added; slivers it pushes into earlier neighbours (hundredths of a px²) are trimmed at the end. Results differ from those without snapping, as the later cuts follow slightly different shapes.
   * Each pair the shared-point method cannot handle is reported as it happens (`Complex intersection geometry for polygons ...`), in both modes, and so is each cut that falls back to a straight line (`Failed to find any path within 5 subdivisions ...`). Hide these messages with `sst.set_verbosity("warning")`.
   * The function returns the new polygon list (and plots it if plot=True).
   * With `return_issues=True` it returns `(polygons, issues)`: `issues` is a table (pandas DataFrame) of the pairs where the cut along the shared boundary did not work as intended, so you can inspect them with `edit_polygons` (section 3b). Columns: `polygon_1`, `polygon_2`, `issue`, `description`. A one-line summary is printed in any case.

     | `issue` | Meaning |
     |---|---|
     | `contained` | polygon_1 lay completely inside polygon_2 and was removed |
     | `pieces_dropped` | polygon_2 split polygon_1 into several pieces; only the largest was kept (the dropped area is in the description) |
     | `complex_intersection` | the outlines cross in more than two points and the original method found no single shared point; the description says why and how the pair was handled (depends on `cut_points`) |
     | `straight_cut` | no path through the overlap was found; it was cut along a straight line |
     | `trimmed` | overlap left after cutting was removed from one of the two polygons directly (area in the description) |
     | `no_cut_points`, `intersection_failed`, `cut_rejected` | the overlap could not be cut along the boundary; it was trimmed instead |

     Dropped pieces and trimmed overlaps smaller than 1 px² are not listed (rounding noise).

   - `check_polygons(polygons, *, max_vertices=1000, overlap_tolerance=1e-6)` — lists problems in any polygon list: overlapping pairs, invalid (eg self-intersecting) shapes, polygons made of several parts, empty ones, repeated names, and polygons with more than `max_vertices` vertices (which `load_polys_from_roi` would skip after an ImageJ export; default 1000, the loader's default; `None` to not check). Overlaps smaller than `overlap_tolerance` (px²) are ignored (rounding noise). Same table format as above; an empty table means no problems. Use it after editing polygons, before continuing with the pipeline.

   - `to_original_coordinates(polygons, image_name, crops_subdir="processed microscopy images")` — moves polygons drawn on a crop to the coordinates of the original image, by the crop's offset (from the crop manifest; else from the `(<x> x <y>)` in its name, with a warning; else (0, 0), with a warning).

   * The function expects the polygons (eg the output of `resolve_overlaps`) and the file name of the crop they were drawn on, with or without its extension (eg `"slide_cropped (1200 x 3400).tif"`); `crops_subdir` (default `"processed microscopy images"`) is the folder of the crop manifest.
   * It returns `(polygons, x_offset, y_offset)` (the same kind of object as given: a list or a GeoDataFrame), eg `rois_full, x_off, y_off = sst.to_original_coordinates(rois, CROPPED_IMAGE_NAME)`.
   * **Do the ROIs fit the image named?** ROIs drawn on a crop lie within it. If polygons reach outside the crop's recorded size (by more than 1 px), they were probably drawn on another image, eg the name of another crop was given (copy-pasted): a warning gives their number and extent ("Please check alignment with your data: image position data might be wrong"); they are shifted anyway. This needs no image file. The image file, if found, is also checked (see `find_crop_offset`).
   - `to_crop_coordinates(polygons, image_name, crops_subdir="processed microscopy images")` — the reverse: polygons in the original image's coordinates moved onto a crop (the crop's offset looked up in the same way and subtracted), eg to look at them on the crop in ImageJ or to share a crop with its polygons. Returns `(polygons, x_offset, y_offset)`; polygons outside the crop are kept (their number on the crop is logged). `polygons_to_imagej_rois(..., offset_rois_to_crop=...)` does the same while writing an ImageJ ROI set.
   - `shift_polygons(polygons, x_offset, y_offset)` — a plain shift by an offset you give (a list of tuples or a GeoDataFrame; negative offsets go the other way), eg when the crop was made outside the slicer: `sst.shift_polygons(rois, x0, y0)`. The two functions above look the offset up in the crop manifest and check the crop; this one does neither.

3b. **Inspect and fix polygons; keep them between sessions** (optional; `widgets.py`, `geometries.py`)

   - `edit_polygons(*, polygons, img=None, reference=None, focus=None, bbox=None, margin=30, figsize=(9, 8), max_display_px=2000, switch_to_inline=True, y_direction="down", snap="off", snap_add_vertex=True, move_shared=False, snap_max_vertices=60, pick_tolerance_px=8, zoom_step=2.0, max_undo=100, context_max_polygons=2000, hole_gap_px=2.0, auto_names=True, name_prefix="polygon_", export_name="edited_polygons", polygons_subdir="Polygon files", rois_subdir="ROIs", field_names=None, offset_rois_to_crop=None, crops_subdir="processed microscopy images", start_scale=3.0, auto_load=True, polygon_color="#bdbdbd", active_color="yellow", line_scale=1.0, points=None, point_prefix="point_", point_color="deepskyblue", show_cells=True, point_marker_size=4.9, voronoi_cell_color=None, voronoi_cell_line_width=0.8, vertex_marker_size=3, label_font_size=8, highlight_fill_alpha=0.25, reference_outline_color="black", polygon_fill_alpha=0.0, polygon_fill_colors=None)` — interactive editor on the tissue image (needs `%matplotlib widget`). **All arguments are given by name.** The polygons in `polygons` are drawn filled and can be edited (polygons with holes: drawn with the holes open, and hole vertices are moved, added and deleted like outline vertices; a hole always stays inside its polygon, at least 2 px from the outline and from other holes, a dragged vertex being held back there; deleting a vertex of a 3-vertex hole removes the hole, and a polygon left without holes is exported as a simple polygon; no tool to draw new holes); `reference` (optional) is drawn as dashed outlines for comparison only. Overlaps between the shown polygons are shaded red, and the active polygon's validity and overlaps (with areas) are shown live, so you see when a problem is fixed. Every change can be undone. The figure keeps its size (`figsize`); each view is enlarged to the shape of the plot area, so the image fills it (more of the surroundings is shown), and above it there is only room for the title's lines.

   * The function expects the following obligatory argument - `polygons=`: the list to edit (list of (name, Polygon) tuples; more fields after the polygon are kept). Which list you pass decides what you edit: eg the output of `resolve_overlaps` to fix its dividing lines, or the list before it (from `correct_polygons`) to fix the drawing and then run `resolve_overlaps` again. Polygons and image must be in the same coordinates: eg the translated polygons with the source image, or the polygons before `to_original_coordinates` with the cropped tif.
   * The function accepts the optional arguments (by name):

     | Option | Default | What it does |
     |---|---|---|
     | `img` | `None` | tissue image: path or array; only the loaded area is read. `None`: no background |
     | `reference` | `None` | a second polygon list drawn as dashed outlines, for comparison only (not editable): eg the list before `resolve_overlaps` when editing its result, or the other way round. A checkbox hides/shows them. Also used to find polygons that were removed (eg `contained`) |
     | `focus` | `None` | what to look at: a list of names (one view, fitted around them); a list of lists of names (a review queue); or an issues table from `resolve_overlaps(..., return_issues=True)`, `correct_polygons`, `subdivide_overlaps` or `check_polygons` (a review queue, one view per pair, listed with the pair's names and the problem). Prev/Next and the list under "Focus area navigation" move through the queue; each entry shows ✓ or ✗ live |
     | `bbox` | `None` | (xmin, ymin, xmax, ymax) region to show instead of fitting the view around the polygons |
     | `margin` | `30` | space (px) around the polygons when fitting the view |
     | `snap` | `"off"` | snapping to other polygons at the start (changeable in the editor, see below): `"off"`, `"vertices"`, `"edges"` |
     | `snap_add_vertex` | `True` | with `snap="edges"`: a vertex snapped onto an edge is added to that edge of the other polygon too (tick box) |
     | `move_shared` | `False` | dragging a vertex also moves the other polygons' vertices at the same place (tick box) |
     | `pick_tolerance_px` | `8` | screen pixels: how close a click must be to a vertex or edge, the snapping distance, and closing a drawn polygon on its first vertex |
     | `zoom_step` | `2.0` | factor of the toolbar's Zoom in / Zoom out |
     | `max_undo` | `100` | steps Undo can go back |
     | `context_max_polygons` | `2000` | grey (and reference) outlines drawn around the loaded area at most; with more, only those on screen |
     | `hole_gap_px` | `2.0` | image pixels a hole keeps from the outline and other holes while vertices are dragged |
     | `snap_max_vertices` | `60` | snapping and moving shared vertices are switched off (greyed out, with an amber note) where the polygons in the loaded area have more vertices than this on average; `None`: never |
     | `auto_names` | `True` | name new polygons automatically (checkbox "Auto-fill names"): the name field shows the next name, `name_prefix` + a zero-padded number, counted up after each polygon and skipping names in use; see "Drawing polygons from scratch" |
     | `name_prefix` | `"polygon_"` | prefix of the automatic names |
     | `export_name`, `polygons_subdir`, `rois_subdir` | `"edited_polygons"`, `"Polygon files"`, `"ROIs"` | file name and folders of the export buttons |
     | `field_names` | `None` | names of the extra tuple fields, for the GeoJSON export (`field_1`, ... by default) |
     | `offset_rois_to_crop` | `None` | for the ImageJ export: the crop the ROIs should line up with (its offset subtracted); `None`: the coordinates of `img` |
     | `crops_subdir` | `"processed microscopy images"` | folder of the crop manifest, where the offset of `offset_rois_to_crop` is looked up (as in `polygons_to_imagej_rois`). Messages of the export buttons (eg an offset taken from the crop's file name, or a crop that seems altered) are shown in the editor's status line |
     | `start_scale` | `3.0` | with an empty list: image pixels per screen pixel of the first view (at the image centre) |
     | `auto_load` | `True` | load the surroundings automatically after panning and zooming (checkbox "Auto-load when panning"; see "Loaded area") |
     | `polygon_color` | `"#bdbdbd"` (light grey) | colour of the polygons not under review; any matplotlib colour (only as an argument, not in the editor's controls) |
     | `active_color` | `"yellow"` | colour of the active polygon (outline, fill, vertices) |
     | `line_scale` | `1.0` | multiplies every outline width, eg 2 for thicker lines |
     | `points` | `None` | points to edit with the polygons, eg nuclei for `voronoi_cells` (the polygons: the areas they fill): `(name, Point)` tuples; `[]` starts with none; None: no points layer. Adds the mode **Points (p)** |
     | `point_prefix` | `"point_"` | names of new points (`point_001`, ...) |
     | `point_color` | `"deepskyblue"` | colour of the points (points outside every area are red) |
     | `point_marker_size` | `4.9` | diameter of the points (points under review 1.7 × larger) |
     | `voronoi_cell_color` | `None` | outline colour of the Voronoi cells preview; None: as `point_color` |
     | `voronoi_cell_line_width` | `0.8` | outline width of the Voronoi cells preview (× `line_scale`) |
     | `vertex_marker_size` | `3` | diameter of the vertex markers (the active polygon's 2 larger) |
     | `label_font_size` | `8` | font size of the names shown (active polygon, polygons and points under review) |
     | `highlight_fill_alpha` | `0.25` | fill opacity (0-1) of the active polygon and the polygons under review, eg stronger on a dark fluorescence image |
     | `polygon_fill_alpha` | `0.0` | fill the polygons in the loaded area (opacity 0-1), so that spaces between them (gaps) show the bare image; touching polygons get different colours. 0: no fill, and no colouring is done at all. On H&E, 0.5-0.6 shows gaps best |
     | `polygon_fill_colors` | `None` | the fill palette: a list of colours or a colormap name (eg `"tab20"`); None: eight soft colours without pinks or purples (so a gap on H&E does not look filled). With a fill, the active polygon and the polygons under review are filled 0.25 more (at least `highlight_fill_alpha`, at most 1), with their thicker coloured outlines |
     | `reference_outline_color` | `"black"` | colour of the dashed reference outlines, eg `"white"` on a dark image |
     | `show_cells` | `True` | with points: the Voronoi cells `voronoi_cells` would make, drawn dashed (tick box "Show Voronoi cells") |

   * The function returns an editor object. The list you passed is never changed: in a later cell, get the edited polygons with `editor.polygons()` (each oriented as `correct_polygons` does, outline counterclockwise and holes clockwise, as editing can turn a ring around; the exports too; same order and tuple format; deleted polygons left out, new ones at the end). `editor.changes` lists the names edited, added and deleted. Click "Done" to close the widget.

     **The active polygon.** One polygon at a time is active (yellow). Vertices and edges are only ever taken from the active polygon, so a vertex shared with a neighbour never switches polygons. To make another polygon active, click inside it (away from the active polygon's vertices, and its edges in "Add vertex" mode). Clicking where several polygons lie on top of each other cycles through them; clicking inside the active polygon only, or on empty space, changes nothing.

     **Mode** (what a click on the image does): **Move vertex** (drag a vertex of the active polygon), **Add vertex** (click on an edge of the active polygon; keep the button pressed to drag the new vertex), **Delete vertex** (click a vertex of the active polygon), **Draw new polygon** (click to place vertices, click the first vertex or "Finish polygon" to close it; the name box sets its name).

     **Points** (with `points=`): mode **Points (p)**: a click adds a point (named `point_001`, ...), a drag moves one, a right click deletes one; Undo covers them. Points outside every bounding area are drawn red (they would get no Voronoi cell); with points, the messages call the polygons "polygons (bounding areas)", points under review larger with their name; the status line reports what `check_points` would (outside, at the same place, in several areas; areas without points or with one). `.points()` gives the edited points, `.point_changes` the names moved, added and deleted, `.cells(**options)` the Voronoi cells (`voronoi_cells` of the current points and polygons). Without `points=` (polygon mode) `.points()` and `.cells()` stop with a clear error ("No points layer: ..."); `points=[]` starts Voronoi work with no points. Only the points in the loaded area are drawn. **Show Voronoi cells** (tick box, `show_cells=True`): the cells `voronoi_cells` would make of the current points, as dashed outlines in the points' colour, recomputed when a point or an area changes (on release), only for the areas changed (5 areas, 400 points: 0.1 s when opening, 0.13 s after moving a point). The preview uses the areas as they are; `cells(clean_areas=True)` cleans them first, so cells near overlapping areas can differ.

     **Keys** (click on the image first, so that it receives them): **m**, **a**, **d**, **n** (and **p** with a points layer) choose the modes (shown in the buttons, eg "Move vertex (m)"), exactly as a click on the button; **Space** held down pans (the toolbar's Pan), releasing it returns to the mode before (a polygon being drawn is kept); **Ctrl+Z** undoes (while drawing: the last vertex). While Pan or Zoom box (toolbar) is on, no mode is shown selected; choosing a mode switches them off; switching them off brings the last mode back. **Undo** (button or Ctrl+Z) undoes nothing when the change to undo is outside the view: an amber message names the polygon, to go there first (eg Back, or zoom out), so that an undo is always seen happening.

     **Loaded area.** The background image and the editable polygons are loaded for the view plus its size again on every side (3 x 3 views), so you can pan that far without waiting. With **Auto-load when panning** (default) the area around the new view is loaded automatically when you release the mouse after a pan (or a zoom box), or after a click on Zoom in / Zoom out or on the toolbar's Home, Back or Forward, if the view came within half its size of the edge of the loaded area (on sides where the image goes on), or if zooming in made the loaded background much coarser than a reload gives. The active polygon, a polygon being drawn and Undo are kept. A reload happens after the pan, not during it, so one very long drag can still reach unloaded (blank) space until the mouse is released. **Edit current view** loads by hand; it is active only while auto-load is off (with auto-load on, every way of moving the view loads what is needed by itself).

     **Drawing polygons from scratch.** `edit_polygons(polygons=[], img=IMAGE)` starts with no polygons, in mode **Draw new polygon**, at the centre of the image, 3 image pixels per screen pixel (`start_scale`); in mode **Draw new polygon** each polygon is drawn by clicks and closed with a **right click** (at least three vertices; the right click adds no vertex), a click on the first vertex, or **Finish polygon**. Every new polygon is oriented counterclockwise (shapely's `is_ccw`, as `correct_polygons` does); an invalid one (eg crossing itself) is reported. **Ctrl+Z** (mouse over the image) undoes: while drawing it removes the last vertex, otherwise it undoes the last change.

     *Names*: with **Auto-fill names** (default) the name field shows the next name (`polygon_001`, `polygon_002`, ...; numbers in use are skipped). Typing changes it: a name ending in a number continues from there (`region_010`, then `region_011`), a name without one is used as the prefix (`region` -> `region_001`, then `region_002`). Without auto-fill the name typed is used as it is (empty: `new_1`, ...). A name already in use gets `_2`, `_3`, ... (with a note).

     *Export without closing*: **Export GeoJSON** (`save_polys_to_geojson`, into `polygons_subdir`) and **Export ImageJ ROIs** (`polygons_to_imagej_rois`, into `rois_subdir`) save the current polygons (and points, with `points=`, into the same file) under the name in "Export as"; the editor stays open, so you can save as you go. Polygons in several parts (MultiPolygons, shown but not editable) are exported too, with a note in the status line: kept as MultiPolygons in GeoJSON, one ROI per part (`<name>_part1`, ...) in the ImageJ export. GeoJSON is a standard format (GIS tools such as QGIS read it; QuPath imports GeoJSON, not tested with these files) and reads back with `load_polys_from_geojson`.

     **Snapping** (under the mode; the arguments set the start), for keeping a tiling (CosMx cells, `voronoi_cells`, ROIs after `resolve_overlaps`) exact while editing. **Snapping to other polygons** and **Move shared vertices together** are independent and can be combined:

     | Control | Argument | What happens when a vertex is dragged (or a new polygon's vertex placed) |
     |---|---|---|
     | **Off** | `snap="off"` (default) | it moves freely |
     | **Vertices** | `snap="vertices"` | it snaps to the nearest vertex of another polygon within 8 screen pixels, never to one of its own polygon's vertices. The message names the polygon snapped to |
     | **Vertices and edges** | `snap="edges"` | as Vertices; where no vertex is that near, onto the nearest edge of another polygon (a vertex nearby always wins) |
     | tick box **Add the vertex to the other polygon** (shown with Vertices and edges) | `snap_add_vertex=True` (default) | the other polygon gets a vertex at that point of its edge, so the border is truly shared (and moves together with "Move shared vertices together"); the other polygon counts as edited. For a new polygon, the vertices are added when it is finished. Unticked: the vertex only lies on the edge |
     | tick box **Move shared vertices together** | `move_shared=True` | the vertices of other polygons at exactly the same place move with it, so the shared border stays shared; with snapping on too, the vertices moving together never snap to each other |

     One Undo restores every polygon a drag (or a finished new polygon) changed. Snap targets (and shared vertices) are taken only from the polygons in the current view, the only ones a vertex can reach before panning, so snapping stays fast.

     **Dense polygons: no snapping.** Moving vertices one by one only makes sense for polygons with few vertices. Where the polygons in the loaded area have more than `snap_max_vertices` (default 60) vertices on average, snapping and "Move shared vertices together" are switched off (greyed out, the choices kept) with an amber note: simplify first, eg `sst.simplify_polygons(polygons, tolerance_px=2)`. Cells traced from a pixel mask (eg CosMx) have a few hundred vertices each as traced, hand-drawn ImageJ ROIs usually a handful. In an area below the limit they come back as chosen; the other editing works everywhere.

     **Actions**: Undo, Delete polygon (the active one), Fit view (back to the focus item), **Edit current view**, Done. Around the view, an area one view width/height larger on each side is loaded: its background, and its polygons, which are editable. All other polygons near the screen are drawn as thin grey outlines that cannot be selected (and the dashed reference outlines likewise), so the tissue's segmentation stays visible while panning or zooming out (up to 2000 outlines; with more, only those on screen). With auto-load on, they become editable as soon as the area around the view is loaded; with it off, click "Edit current view", which loads the background and makes the polygons of the area now shown editable. **Zooming**: the buttons **Zoom in** and **Zoom out** (magnifiers) in the toolbar at the side of the plot zoom 2 x around the centre of the view; the toolbar's zoom box and pan also work (turn them off again to edit). The mouse wheel does not zoom: it scrolls the notebook (wheel zooming would clash with scrolling the notebook in VS Code).

     ```python
     corrected_rois = sst.correct_polygons(rois)
     rois_cut, issues = sst.resolve_overlaps(corrected_rois, return_issues=True)

     %matplotlib widget
     editor = sst.edit_polygons(polygons=rois_cut, img=crop_image_path,
                                focus=issues, reference=corrected_rois)
     # ... fix what needs fixing in the widget, then in a new cell:
     rois_fixed = editor.polygons()
     sst.check_polygons(rois_fixed)                  # empty table: nothing left to fix
     sst.save_polys_to_geojson(rois_fixed, "rois_fixed.geojson")
     ```

   - `save_polys_to_geojson(polygons, output_name, *, subdir="Polygon files", field_names=None)` / `load_polys_from_geojson(file_name, *, subdir="Polygon files", return_field_names=False)` — save polygons to a GeoJSON file and read them back, eg to keep manually fixed polygons between sessions. Coordinates are stored exactly (unlike an ImageJ ROI file, which `polygons_to_imagej_rois` rounds to whole pixels). GeoJSON is a standard format: it also opens in QGIS and QuPath, and with `geopandas.read_file`.

   * `save_polys_to_geojson` takes a list of (name, Polygon) tuples, or tuples with extra fields after the polygon (eg `(name, Polygon, region, cell_type)`; name them with `field_names=["region", "cell_type"]`, default `field_1`, `field_2`, ...), or a GeoDataFrame (names from `id`, other columns saved as fields). The file is saved in `subdir` of the project directory (default `Polygon files/`, where `load_polys_from_geojson` looks too); `.geojson` is added unless the name ends in .geojson or .json. Returns the path.
   * `load_polys_from_geojson` returns the same tuples: `(name, Polygon)` or `(name, Polygon, field values...)`. The two work as a pair: `return_field_names=True` also returns the field names, so polygons can be saved again under the same names:

     ```python
     polygons, names = sst.load_polys_from_geojson("rois_fixed.geojson", return_field_names=True)
     sst.save_polys_to_geojson(polygons, "rois_fixed_v2.geojson", field_names=names)
     ```
   * `load_polys_from_geojson` also reads a plain JSON list of polygon records (`{"name", "geometry", ...}`): the other keys of each record become extra fields, eg `(name, Polygon, region)`. `save_polys_to_geojson` writes them as standard GeoJSON.
   * Tuples with extra fields work everywhere a polygon list is taken. Functions that return one entry per polygon keep each polygon's fields: `correct_polygons`, `resolve_overlaps`, `subdivide_overlaps`, `simplify_polygons`, `to_original_coordinates`, `shift_polygons`, `edit_polygons`. `polygons_to_geodataframe(polygons, field_names=[...])` turns them into columns (default names `field_1`, `field_2`, ...). `check_polygons`, `polygons_to_imagej_rois` (an ImageJ ROI cannot store them) and the areas of `voronoi_cells` ignore them. When looping over such a list yourself, unpack with `for name, poly, *fields in polygons:`.

4. **Polygon GeoDataFrame, regions to show, polygons on the image** (`geometries.py`, `widgets.py`, `plots.py`)
   
   - `polygons_to_geodataframe(polygons, *, field_names=None, tissue_name=None, source_image=None)` — builds a GeoDataFrame with sequential IDs (extra tuple fields become columns, named by `field_names`, default `field_1`, ...)

   * The function expects the polygons in full-slide coordinates (eg the output of `to_original_coordinates`).
   * It returns a GeoDataFrame with the polygons (`geometry`), their ids (`id`: `Cell_1`, `Cell_2`, ... in list order), their names (`name`, eg the ImageJ ROI names) and any extra tuple fields as columns, eg `gdf = sst.polygons_to_geodataframe(rois_full)`. Missing polygons (None) are skipped.
   * **`tissue_name`** (eg `"sample1"`): the ids become `sample1_Cell_1`, `sample1_Cell_2`, ... and a column `tissue_name` is added. The ids are the cells' names (`cells.obs_names`), so give each tissue (slide or area) its own name if its cells will be joined with others later (eg `anndata.concat`): the names stay distinct and each cell records its tissue. **`source_image`**: the image the coordinates refer to (the full slide, or a CosMx FOV image); its file name only (no folders) goes into a column `source_image`. Both columns travel to `cells.obs` like any polygon column; on disk (`.h5ad`) they are stored once, as categories (0.2 MB per 100 000 cells), and they survive `anndata.concat`, which drops `.uns` by default.
   * Polygon ids must be unique: `assign_bins_to_polygons`, `assign_transcripts_to_polygons` and `aggregate_transcripts_by_polygon` refuse a `gdf` with repeated ids (eg two tables joined with `pandas.concat`), naming them. Make one table from all the polygons, or each with its own `tissue_name`.
   * **Polygon columns travel with the cells.** Every column of `gdf` other than `geometry` and `id` (the names, extra fields, and columns you add, eg `gdf["area"] = gdf.area` before `assign_bins_to_polygons`) is copied to each bin by `assign_bins_to_polygons` and kept per cell by `aggregate_counts_by_polygon`, so `cells.obs` has eg `name`, `region`, `cell_type` and `area`, and from there the 10x export and the spatial AnnData. A column whose name the bins already use gets the prefix `polygon_` (eg `index`, which `gdf.reset_index()` adds, becomes `polygon_index`, in `result_spatial_join` too).

   - `draw_bboxes(image_subdir=None, image_name=None, mode="single", max_display_px=2000, figsize=(8, 8), switch_to_inline=True, *, crops_subdir="processed microscopy images", y_direction="down", box_color="red", min_box_px=100, box_margin=0.03, zoom_step=2.0)` - Draw one or several bounding boxes on an image (tif or jpg) in an interactive widget (needs `%matplotlib widget`).

   * `image_subdir`: the folder of the image(s), inside the project directory (`""`: the project directory itself; default `None`: the crops folder, `crops_subdir`). `image_name`: the crop's file name; a list of names, or `None` (every image in the folder), shows a dropdown to switch images. `mode`: `"single"` (one bbox, eg for a plot) or `"multiple"` (named regions, for workflows that loop over regions).
   * The function accepts the optional arguments such as max_display_px and figsize (can be modified). `figsize` (default 8 x 8 inches) is the largest size of the figure: each image gets a figure of its own shape within it (with room for the axis labels and the title), so a wide image has no empty bands above and below it.
   * **Boxes, on release:** a light grey margin around the image (3 % of its longer side; `box_margin`) lets a drag end there and still count; when the mouse button is released the box is cut to the image and made at least `min_box_px` (default 100) image pixels on each side: a new box from where the drag started (at the image border, or corner, if it started in the margin) in the direction dragged, the other way where the image ends; a resized box keeps the edge not moved. A plain click draws no box. Eg a drag from (-50, 100) to (-10, 350) gives the box (0, 100)-(100, 350). Images with a side shorter than `min_box_px` are left out of the image list (named in the status line); if none is left, an error says the image is too small.
   * It returns a result object: assign it (eg `bbox_selector = sst.draw_bboxes(...)`), draw, close the widget with its one button, and in a later cell read it with `bbox = bbox_selector.get()`:
     - `"single"`: `(xmin, ymin, xmax, ymax)`. **Save** saves the box drawn and closes the widget.
     - `"multiple"`: `[("region_name", (xmin, ymin, xmax, ymax)), ...]`: type a name, draw the box, click **Add region**; **Remove last** removes the most recent one. **Done & close** keeps the regions added and closes the widget. A box drawn and named but not yet added is added first; a box drawn without a name gives a warning on the first click, and a second click closes without it. All regions are drawn on one image (the dropdown is locked after the first region). Names are required (they end up in file names).
     - **Closing without a selection**: with nothing drawn ("single") or no region added ("multiple"), the button closes the widget anyway: memory freed, plots back to inline, a warning in its place; `.saved` is False and `.closed_without_selection` True (`.get()` raises). An unnamed box drawn in "multiple" mode is warned about first.
     - **Box colour** (selector next to the offsets; `box_color="red"` sets the start): colour of the box being drawn. Regions already added keep the colour they were drawn with (outline and name), so regions can be told apart by colour.
     - **Toolbar** (the plot's sidebar): Home, Back/Forward, Pan, and **Zoom in** / **Zoom out** (2 x around the centre of the view; zooming out stops at the whole image). There is no zoom-to-rectangle tool: boxes are drawn with no toolbar button pressed (turn Pan off to draw).
   * Coordinates are in full-slide pixels. Meant for the **original image** (offset 0, 0); a crop works too. A line above the image says which applies, for each image shown (also when switching images in the dropdown):
     - original image (it has the manifest's original entry, or crops were made from it): offset (0, 0), no warning;
     - crop listed in the crop manifest: its offset is added, with a notice;
     - not in a manifest: a warning, and **offset boxes** to enter the offset by hand (prefilled from a `(<x> x <y>)` in the file name if there is one, else 0, 0). In multiple mode they lock after the first region.

     The manifests in `crops_subdir` are searched; they list the crops and the original they were cut from, so `draw_bboxes("", "slide.tif")` (the original in the project directory) is recognised too.
   * A box drawn outside the image is refused. To change a saved result, run the cell again.

   - `plot_overlay_filtered(title, gdf, img, *, bbox=None, output_name=None, subdir="Overlay plots", figsize=(8, 8), cmap=None, alpha=0.7, edge_color="black", edge_width=1.0, edge_alpha=None, background_alpha=0.5, grid=True, show_axes=True, y_direction="down", rotation=0, rotation_fit="bbox", rotation_pad=0)` — true overlay (not side-by-side) of image and polygons on one shared axes, cropped and filtered to bbox if given.

     The image can be given directly as its path (eg `source_image = "slide.tif"`); only the shown region is read from disk. No need to read it with `imread` first.

     8-bit images (H&E, CosMx composites) are shown as they are. Other images (eg 16-bit RGB or greyscale) are shown stretched over the region shown by the **clip rule**: at each end 0.05 % of the pixels left out, at most 100, so stray hot or dead pixels do not squeeze the contrast while a sparse real signal (eg a few nuclei in a large field) keeps its range (the same in every plot and widget, the slicer's preview included, and for saved crops and composites), as in the editor, in every plot on the tissue. An image with other channels shows its first channel; for a proper view, make a composite first (see "Multi-channel images").

   * The function expects the following obligatory arguments - (title, gdf, img), eg: ("My title", gdf, source_image).
   * All other arguments are optional and must be given by name (eg `bbox=bbox`, `cmap=cmap`); see "Argument order in plotting functions" below.

     | Option | Default | What it does |
     |---|---|---|
     | `bbox` | `None` | (xmin, ymin, xmax, ymax) region to show; `None` for the whole image. The view is cut at the bbox: polygons crossing its edge are drawn up to it (as in every plot). A bbox may reach past the image's edges (eg cells at the edge of a CosMx FOV, `zoom_bbox(..., 0.5)`): the image is shown up to its edge, in place, and the rest of the view stays blank |
     | `output_name` | `None` | file name to save to; `None` shows the plot |
     | `subdir` | `"Overlay plots"` | folder to save in, inside the project directory |
     | `figsize` | `(8, 8)` | figure size in inches |
     | `cmap` | tab20 colours | colormap for the polygons |
     | `alpha` | `0.7` | opacity of the polygon fill |
     | `edge_color` | `"black"` | colour of the polygon outlines, eg `"yellow"`; `"none"` draws no outlines |
     | `edge_width` | `1.0` | line width of the outlines, in points |
     | `edge_alpha` | `None` | opacity of the outlines; `None` uses the same value as `alpha` |
     | `background_alpha` | `0.5` | opacity of the tissue image |
     | `grid` | `True` | draw grid lines |
     | `show_axes` | `True` | show axis ticks, labels and frame; `False` gives a clean figure (eg for a paper) |

     Example, clean figure with yellow outlines:
     ```python
     sst.plot_overlay_filtered("Segmentation overlay", gdf, source_image, bbox=bbox, cmap=cmap,
                               alpha=0.3, edge_color="yellow", edge_width=0.7, edge_alpha=0.9,
                               background_alpha=1, grid=False, show_axes=False)
     ```
   * It shows the overlay, or saves it with `output_name`.


5. **Visium HD bins to polygons: one row per cell** (`spatial_join.py`, `export.py`) — loads the bin-level expression data and positions and assigns the bins to the polygons

   - `assign_bins_to_polygons(gdf, visium_subdir="", remove_overlaps=True, keep_one_overlap=True, h5_filename="filtered_feature_bc_matrix.h5", positions_filename="tissue_positions.parquet", *, bins=None, y_direction="down", image_height_px=None, probe_set_genes_only=True)` — spatial-joins bins to polygons;
   * `y_direction` (see "Image orientation: y_direction"): `"down"` (default) uses the bin positions as Space Ranger gives them (image rows, counted downwards, as ImageJ and the polygons): nothing is converted. `"up"` converts **only the bins** to y counted upwards from the bottom of the image, `y = image_height_px - pxl_row_in_fullres` (needs `image_height_px`, eg `sst.open_image("slide.tif").shape[0]`); polygons drawn on the image then no longer line up with them unless you convert them too. Not for `bins=` (CosMx: set by `read_cosmx_fov(..., y_direction=...)`).

   * The function expects the following obligatory argument - gdf (eg: gdf).
   * The function accepts the optional arguments such as (visium_subdir, h5_filename, positions_filename) to say where the Space Ranger files are (see "Where the Space Ranger files are looked for" below), and (remove_overlaps and keep_one_overlap)
   * It returns three objects, in this order: the bins inside polygons (AnnData), all bins with the polygon they lie in (GeoDataFrame), and the barcodes of the bins inside more than one polygon, eg `bins, result_spatial_join, barcodes_overlapping = sst.assign_bins_to_polygons(gdf)`. It logs how many bins were kept and how many lay in more than one polygon.
   * The bin AnnData (`filtered_adata`, eg `bins` in the notebooks) is an intermediate step towards the cells: `.obs` has `id` (the cell), `is_within_polygon`, `gene_counts`, the cell's columns from `gdf` and the Space Ranger columns; **`.obsm["spatial"]`** holds the bin centres (x, y in full-resolution pixels, as the polygons; y as set by `y_direction`), plain numbers, where scanpy / squidpy look for positions, so it can be saved with `write_h5ad`. The bin plots take positions from `result_spatial_join` (all bins).

   **Where the Space Ranger files are looked for**

   The function needs two Space Ranger output files. Default names:
   `filtered_feature_bc_matrix.h5` (expression matrix) and `tissue_positions.parquet` (bin positions).
   Default folder: the project directory (see "Project directory and subfolders").

   | You pass | Files looked for |
   |---|---|
   | nothing | default names, in the project directory, then in its `spatial/` subfolder |
   | `visium_subdir` only | default names, in that folder of the project, then in its `spatial/` subfolder |
   | `h5_filename` and/or `positions_filename` only | those names, in the project directory, then in its `spatial/` subfolder |
   | `visium_subdir` and file names | those names, in that folder, then in its `spatial/` subfolder |

   - The folder where each file was found is printed, e.g. `Found tissue_positions.parquet in /data/sample1/spatial`.
   - If a file is not found, the function stops with a `FileNotFoundError` that lists every path it tried. It does not fall back to other folders, so data from the wrong sample can't be picked up by accident.
   - A file name with a folder part (e.g. `h5_filename="run1/matrix.h5"`) is used as given, relative to `visium_subdir`; an absolute path is used as is. Use this when the two files are in different folders.

   ```python
   assign_bins_to_polygons(gdf)                                    # files in the project directory
   assign_bins_to_polygons(gdf, "data/binned_outputs/square_002um")
   assign_bins_to_polygons(gdf, h5_filename="sample1_matrix.h5")  # renamed matrix, default positions file
   assign_bins_to_polygons(gdf, h5_filename="raw_feature_bc_matrix.h5")  # also bins marked outside the tissue
   ```

   **Bins marked outside the tissue; the raw matrix.** Space Ranger decides which bins lie on
   the tissue (`in_tissue` in `tissue_positions.parquet`), and `filtered_feature_bc_matrix.h5`
   holds only those (`in_tissue = 1`). Its tissue detection can miss faint tissue, eg at an
   edge, so cells drawn there by eye can lose bins or get none at all. The function then gives a **warning**:
   how many bins inside polygons are missing for this reason, in how many polygons, and how
   many polygons get no counts at all. Their counts are in **`raw_feature_bc_matrix.h5`**,
   next to the filtered matrix in Space Ranger's output folder (`outs/binned_outputs/
   square_002um/`): every bin with counts, on or off the tissue, with the same counts for the
   bins in both. Read it with `h5_filename="raw_feature_bc_matrix.h5"`; everything after
   works the same. Only bins inside the polygons are used, so background outside the cells
   does not enter. Which matrix was read is told from the data: with the raw one an info line
   counts the off-tissue bins included, and `.obs["in_tissue"]` marks them (0) in the bin
   AnnData.

   | Option | Default | What it does |
   |---|---|---|
   | `probe_set_genes_only` | `True` | keep only the genes of the probe set recorded in the matrix file. Visium HD measures the genes its probes target, and the filtered matrix holds only those; the raw matrix lists every gene of the reference, the others almost without counts. With `True` the genes are the same with either matrix, with the same names (repeated gene names get the same `-1`, `-2` suffixes). Nothing changes for a filtered matrix; a file that records no probe set (eg Visium HD 3', which captures all RNA) keeps all its genes. `False`: all genes of the file |

   **Polygons without counts** (no bin of the matrix inside them, eg very small polygons, or
   only off-tissue bins with the filtered matrix) are not among the cells: a warning lists
   them (`id (name)`). The same for CosMx (`aggregate_transcripts_by_polygon`: polygons
   without transcripts).

   - `aggregate_counts_by_polygon(adata, *, polygon_columns=None)` — sums the counts of all bins in each polygon: one row per polygon ("cell"). Run it after `assign_bins_to_polygons` (and after checking the alignment with `plot_barcode_overlay`).

   * The function expects the following obligatory argument - the bin-level AnnData from `assign_bins_to_polygons` (eg: filtered_adata). It needs the `id` column in `.obs`; bins without an id are ignored.
   * The function returns a new **AnnData** object (eg: `cells = aggregate_counts_by_polygon(filtered_adata)`). The input is not modified.
   * `cells.obs` has the polygon `id` and the polygon columns (see `polygons_to_geodataframe`): those listed by `assign_bins_to_polygons` in `adata.uns["polygon_columns"]`, or the ones given in `polygon_columns` (`[]`: only the id). A column whose value differs between the bins of a polygon is left out, with a warning. In the bins' `.obs`, a polygon column whose name is already used there (eg `in_tissue`) gets the prefix `polygon_`.

     | Part | Content |
     |---|---|
     | `.X` | sparse matrix, polygons × genes: the summed counts of each polygon's bins (same number type as the input, float32 for 10x data) |
     | `.obs` | one row per polygon, named by polygon id: `id`, then the polygon columns (see above). Rows are sorted by id as text, so `Cell_10` comes before `Cell_2` (`Cell_1, Cell_10, Cell_11, ..., Cell_2, ...`) |
     | `.var` | copied from the input: the same genes |

   * Nothing else from the bins is carried over (no coordinates, `geometry` or `gene_counts`). The polygon shapes stay in the GeoDataFrame; link the two through `id`, eg to keep cells by area:
     ```python
     gdf["area"] = gdf.area
     small = cells[cells.obs["id"].isin(gdf.loc[gdf["area"] < 20000, "id"])]
     ```
   * Bins inside more than one polygon count towards one polygon only with the default settings of `assign_bins_to_polygons`; with `remove_overlaps=False` they count towards every polygon they lie in.

   - `make_spatial_anndata(cells, polygons, img, *, library_id="tissue", crop=True, margin=50, max_image_px=4000, keep_outlines=True)` (module `export.py`) — combines the cells AnnData, their polygons and the tissue image into one AnnData in the layout of a Space Ranger output, so established spatial tools work on it directly: `scanpy.pl.spatial(adata, color="clusters")`, and squidpy (`squidpy.pl.spatial_scatter`, which scanpy now recommends, and its spatial statistics: neighbourhood enrichment, spatial autocorrelation, co-occurrence, ...). Run it on the final cells (after filtering/clustering), or at any point after `aggregate_counts_by_polygon`.

   * The function expects the following obligatory arguments - `cells` (eg the cells AnnData, with polygon names in `.obs["id"]`), `polygons` (the GeoDataFrame the cells were made from, `gdf`: each cell's polygon is found by its `id`; a list of tuples is not taken) and `img` (eg the source image path; polygons and image in the same full-slide coordinates).
   * The function returns a new AnnData (the input is not changed): a copy of `cells` with

     | Where | What |
     |---|---|
     | `.obsm["spatial"]` | centroid (x, y) of each cell, in the stored image's full-resolution pixels (relative to the crop) |
     | `.obsm["spatial_fullres"]` | centroid (x, y) in the original full-slide coordinates |
     | `.obs["area"]` | polygon area, pixels² |
     | `.obs["polygon_wkt"]` | each polygon's outline as text (WKT); `shapely.from_wkt` turns it back into a polygon. Off with `keep_outlines=False` |
     | `.uns["spatial"][library_id]` | `images["hires"]` (the stored image), `scalefactors` (`tissue_hires_scalef`: stored pixels per original pixel; `spot_diameter_fullres`: diameter of a median-sized cell, the default dot size) and `metadata` (`crop_offset`, image source) |

   * **Which image is stored.** By default (`crop=True`) only the part of the image around the cells (their bounding box plus `margin` pixels), so it can keep a useful resolution; positions in `.obsm["spatial"]` are then relative to that crop: original coordinates = `.obsm["spatial"]` + `crop_offset`. `crop=False` stores the whole image instead (positions unchanged), which for a whole slide means strong downsampling (a 64 000 px slide at 4000 px: a 50 px cell becomes 3 px).
   * **Resolution.** `max_image_px` (default 4000) is the longest side of the stored image; larger regions are downsampled (`tissue_hires_scalef` records by how much). For cell-level views use a higher value or `None` (full resolution: the region's full size in memory and in the .h5ad).
   * It can be saved with `adata.write_h5ad(...)` and read back with `scanpy.read_h5ad`.

     ```python
     spatial_cells = sst.make_spatial_anndata(cells, gdf, source_image_path)
     sc.pl.spatial(spatial_cells, color="clusters")              # or squidpy.pl.spatial_scatter
     sc.pl.spatial(spatial_cells, color="GeneA", crop_coord=(x0, x1, y0, y1))  # zoom
     spatial_cells.write_h5ad(sst.project_path("Exports", "cells_spatial.h5ad"))
     ```

6. **Bins on the image; polygon areas** (`plots.py`)

   - `plot_barcode_overlay(title, gdf, img, barcodes_overlapping, result_spatial_join, *, bbox=None, output_name=None, subdir="Bin overlays", figsize=(35, 30), visualize_counts="none", text_size=10, show_overlapping=True, overlapping_color="red", overlapping_size=50, cmap=None, alpha=0.7, edge_color="black", edge_width=1.0, edge_alpha=None, background_alpha=0.5, grid=True, show_axes=True, show_legend=True, y_direction="down", rotation=0, rotation_fit="bbox", rotation_pad=0)` — real bins over the tissue and polygons, optionally showing each bin's gene count.

   * The function expects the following obligatory arguments - (title, gdf, img, barcodes_in_overlapping_polygons, result_spatial_join); the last two are outputs of `assign_bins_to_polygons`.
   * All other arguments are optional and must be given by name (eg `bbox=bbox`); see "Argument order in plotting functions" below.

     | Option | Default | What it does |
     |---|---|---|
     | `bbox` | `None` | (xmin, ymin, xmax, ymax) region to show; `None` for the whole image. The view is cut at the bbox (polygons crossing its edge are drawn up to it, as in every plot) |
     | `output_name` | `None` | file name to save to; `None` shows the plot |
     | `subdir` | `"Bin overlays"` | folder to save in, inside the project directory |
     | `figsize` | `(35, 30)` | figure size in inches |
     | `visualize_counts` | `"none"` | how bins inside a polygon show their gene count: `"none"` (blue dots), `"color"`, `"size"`, `"colorsize"` or `"text"` (the number; in `overlapping_color` for bins in more than one polygon). Bins in a polygon without a count (not in the expression matrix, eg marked outside the tissue with the filtered matrix) are not drawn in the count modes |
     | `text_size` | `10` | font size of the numbers in `"text"` mode, in points |
     | `show_overlapping` | `True` | highlight bins that are inside more than one polygon; `False` draws them like any other bin in a polygon |
     | `overlapping_color` | `"red"` | colour of the highlighted bins (in `"text"` mode: colour of their number) |
     | `overlapping_size` | `50` | marker size of the highlighted bins, in points² (as `s` in matplotlib's `scatter`); not used in `"text"` mode |
     | `cmap` | tab20 colours | colormap for the polygons |
     | `alpha` | `0.7` | opacity of the polygon fill |
     | `edge_color` | `"black"` | colour of the polygon outlines, eg `"yellow"`; `"none"` draws no outlines |
     | `edge_width` | `1.0` | line width of the outlines, in points |
     | `edge_alpha` | `None` | opacity of the outlines; `None` uses the same value as `alpha` |
     | `background_alpha` | `0.5` | opacity of the tissue image |
     | `grid` | `True` | draw grid lines |
     | `show_axes` | `True` | show axis ticks, labels and frame; `False` gives a clean figure (eg for a paper) |
     | `show_legend` | `True` | draw the legends |

   * It shows the plot (or saves it with `output_name`): bins outside all polygons are light grey, bins inside a polygon blue (or coloured/sized by gene count), and bins inside more than one polygon highlighted (large red dots by default). Legends are drawn inside the plot at the top right, in every mode: the bin groups on top and, in `"color"`, `"size"` and `"colorsize"`, a gene-count legend just below it.

     Example, gene counts as colour and size, clean figure with yellow outlines:
     ```python
     sst.plot_barcode_overlay("Bins", gdf, source_image, barcodes_in_overlapping_polygons,
                              result_spatial_join, bbox=bbox, visualize_counts="colorsize",
                              alpha=0.2, edge_color="yellow", edge_width=0.7, edge_alpha=0.9,
                              background_alpha=1, grid=False, show_axes=False)
     ```


   - `plot_polygon_area(gdf, area_cut_off)` — histograms of polygon areas, all and below `area_cut_off` (needs `gdf["area"] = gdf.area`). Shows the figure.


5b. **CosMx data: one field of view (FOV) as the image** (`spatial_join.py`)

   CosMx (NanoString / Bruker) gives every transcript with its position, per field of view (FOV), plus CosMx's own cell segmentation and several images per FOV. Here one FOV plays the part of the "original image": its images are what ROIs are drawn on (whole, or cropped with the slicer; crop offsets work as usual), and transcripts, cells and plots are in their pixel coordinates.

   - `read_cosmx_fov(fov, *, pixel_size_um, source_subdir="CosMx source", y_direction="down", image_size_px=None, load_cells=True, cell_simplify_px=0, files=None, cache_subdir="CosMx cache")` — reads one FOV of a CosMx flat-file export (the folder `source_subdir` with the `*tx_file.csv`, `*fov_positions_file.csv`, `*metadata_file.csv` and the image folders). Returns a `CosMxFOV` with:

     | Attribute | What |
     |---|---|
     | `transcripts` | one row per transcript: `x`, `y` (image pixels), `gene`, `feature_type` (genes, and the control probes, kept and marked eg "Negative Control Probe"), `z`, `cell_ID` (CosMx's cell, 0: none), `CellComp`, and CosMx's global coordinates `x_global_px`, `y_global_px` |
     | `cells` | CosMx's cell segmentation as `(name, Polygon)`, named `c_<fov>_<cell_ID>` (CosMx numbers the cells of each FOV), traced from the label mask: usable as any polygon list (editor, ImageJ export, plots, counting) |
     | `cell_metadata` | CosMx's cell metadata of this FOV (area, mean stain intensities, ...), indexed by the same names |
     | `images` | all images of this FOV, `{folder name: path}`, eg `CellComposite`, `CellOverlay`, `CellLabels`, `CompartmentLabels` (newer exports: eg `Morphology2D`). They share the coordinates: choose any for drawing ROIs and for the plots |
     | `width`, `height`, `position_px`, `pixel_size_um`, `y_direction` | FOV image size, FOV position on the slide (CosMx global pixels), µm per pixel, and the y convention used |
     | `to_global(polygons)` | polygons (list or GeoDataFrame) in CosMx global pixel coordinates, eg to place several FOVs together later |

   * **y direction.** CosMx counts y *upwards* from the bottom of the FOV; the images (and ImageJ) count rows downwards. With `y_direction="down"` (default) everything is converted to image coordinates, x = x_local + 0.5, y = height + 0.5 - y_local (CosMx puts pixel centres at whole numbers), and the conversion is printed. `"up"` keeps CosMx's coordinates (they do not line up with the images).
   * **Global coordinates.** CosMx's global position = FOV position + local position; with the y flip, from image coordinates: x_global = x0 + x - 0.5, y_global = y0 + height + 0.5 - y. A crop of the FOV image only adds its crop offset (as for any image) before that.
   * `pixel_size_um` is required (eg 0.18 µm for the early instruments, 0.12028 µm for newer ones): it converts bin sizes from µm.
   * **Project layout: the export in a folder of its own.** The export is kept as delivered in its own folder inside the project directory (`source_subdir`, default `"CosMx source"`; eg the export's own folder name), and its files are looked for only there. The outputs (crops and composites, polygons, ROIs, plots, exports, the cache) go into the project directory, so they are never taken for export files. `source_subdir=""` (the project directory itself) is refused. As a failsafe, image folders inside the source folder that have the name of one of the package's output folders (eg `processed microscopy images`, `Exports`) are skipped, with a warning.

     ```
     my_cosmx_project/                        the project directory
         CosMx export/                        the export, as delivered (source_subdir)
         CosMx cache/                         parquet copy of the transcripts
         processed microscopy images/  ROIs/  Polygon files/  Exports/ ...
     ```
   * **Speed.** The first read converts the transcript table once into one parquet file per FOV, in `<project>/CosMx cache/` (`cache_subdir`); later reads take about a second per FOV. The cache is written as `<name>.incomplete` and renamed when complete, so an interrupted conversion (eg the kernel stopped) is never used: it is removed and redone on the next read. Each cache records the file it was made from (`_source.json` in it: path, size, a hash of the file's first and last MB); a cache whose record is missing or does not match the transcript file (eg a re-export under the same name) is rebuilt, with a message saying why.
   * **Export formats: tested on real data in the legacy format; the newer AtoMx format on synthetic data only.** The library was checked on real CosMx data in the *legacy* flat-file format (a public NanoString dataset, from before AtoMx). Data from current instruments is processed in NanoString's cloud platform AtoMx SIP, and exported in a newer flat-file format (v1.3.2 described by NanoString): gzip-compressed files (`.csv.gz`), `FOV` instead of `fov` and positions also in mm, `CellComp` "None" instead of "0", negative probes named `Negative...`, `SystemControl` probes, a study-wide `cell` / `cell_id` column, a new `polygons.csv` (not used: the cells are traced from `CellLabels`, the same segmentation), same image folders. The library was written to read this format too, and is tested on a synthetic export in it (same transcripts, cells and counts as from the legacy format); it has not been tested on a real AtoMx export. Results of AtoMx analyses (eg clusters) in the metadata are kept as extra columns of `cell_metadata`.
   * **Raw morphology images** (`Morphology2D`, multi-channel 16-bit, if exported): convert them first with `make_composite_image` or `choose_channels` (see "Multi-channel images" under "Modules"); the composite is then used as the image. Tested on a synthetic 5-channel 16-bit stack, not on a real `Morphology2D` file.
   * **Other export versions.** Files are found by name pattern, and columns by a list of known names (`spatial_join.COSMX_FILE_PATTERNS`, `COSMX_COLUMNS`); other names can be given with `files={"transcripts": ...}` or added to those lists. Images are found by the FOV tag in their name (`F001`), whatever the folder.
   * **Cells.** Outlines follow the pixel edges of the label mask, holes included, so neighbouring cells share their borders exactly and do not overlap (exact by default, often a few hundred vertices per cell; `cell_simplify_px=2` simplifies them with `simplify_polygons`, borders still shared). A cell in several pieces in the mask keeps its largest piece (a warning lists them, counting pieces of 1 px² or more). Exported to ImageJ, they read back with `load_polys_from_roi(..., max_vertices=None)`.

   - `aggregate_transcripts_by_polygon(transcripts, gdf, *, remove_overlaps=True, keep_one_overlap=True, polygon_columns=None)` — counts the transcripts of each gene in each polygon: the cells AnnData, as `aggregate_counts_by_polygon` gives for Visium HD (same `id`, same polygon columns in `.obs`; `.var["feature_types"]` tells genes from control probes). No bins in between, so nothing is lost at bin borders. With CosMx's own cells as polygons (as traced, not simplified) the counts agree with CosMx's own expression matrix, apart from outline corners and cells in several pieces. Polygons without transcripts are not among the cells; a warning lists them. The transcripts are always assigned to the polygons of `gdf`: an `id` column already in the table (eg from `assign_transcripts_to_polygons` with other polygons) is replaced, not used (it may come from other polygons, whose ids name other cells).
   - `assign_transcripts_to_polygons(transcripts, gdf, *, remove_overlaps=True, keep_one_overlap=True)` — the polygon of each transcript (column `id`), eg to look at transcripts outside the cells; one spatial-index query, about a second for half a million transcripts.
   - `plot_transcripts(title, gdf, img, transcripts, *, bbox=None, output_name=None, subdir="Transcript plots", figsize=(10, 8), genes=None, color_list=None, marker_size=3, inside_color="cyan", outside_color="white", alpha=0, edge_color="yellow", edge_width=0.8, edge_alpha=1, background_alpha=1, grid=False, show_axes=True, show_legend=True, y_direction="down", rotation=0, rotation_fit="bbox", rotation_pad=0)` (`plots.py`) — the transcripts as dots on the image, with the polygons as outlines: without `genes`, coloured by whether they lie inside a polygon (legend with the counts in view); with `genes=["GeneA", "GeneB"]`, those genes only, one colour each. The view is cut at `bbox`. Same image orientation as the other overlay plots, so it compares directly with `plot_barcode_overlay` of the same region.
   - `zoom_bbox(bbox, zoom)` (`plots.py`) — a bbox `zoom` times smaller around the same centre (`zoom=2`: half the width and height; `0.5`: twice), eg `sst.plot_transcripts(..., bbox=sst.zoom_bbox(bbox, 4))` for a close look at a region.
   - **Polygon fill on fluorescence images.** The CosMx composite is black where there is no stain, so a coloured fill (`alpha` > 0) only tints the cells and makes their stains look washed out; outlines only (`alpha=0`) keep the stains visible.
   - `bin_transcripts(transcripts, *, pixel_size_um, bin_size_um=2.0)` — counts transcripts in a square grid (2 µm, as Visium HD, or any size): each transcript goes to the grid square it lies in (integer division, no neighbour search). The bins have the Visium HD layout, so `assign_bins_to_polygons(gdf, bins=bins)` and `plot_barcode_overlay` work on them as for Visium HD.

     ```python
     sst.set_project_dir("my_cosmx_project")
     fov = sst.read_cosmx_fov(1, pixel_size_um=0.18, source_subdir="CosMx export")
     IMAGE = fov.images["CellComposite"]          # or any other image of the FOV

     # cells: CosMx's own, or polygons drawn in ImageJ on IMAGE (load_polys_from_roi ...)
     gdf = sst.polygons_to_geodataframe(fov.cells)
     cells = sst.aggregate_transcripts_by_polygon(fov.transcripts, gdf)

     # bins, eg for the alignment check
     bins = sst.bin_transcripts(fov.transcripts, pixel_size_um=fov.pixel_size_um, bin_size_um=2)
     assigned, joined, overlapping = sst.assign_bins_to_polygons(gdf, bins=bins)
     sst.plot_barcode_overlay("FOV 1", gdf, IMAGE, overlapping, joined, bbox=(2000, 1200, 2600, 1650))
     ```


## Standard single-cell analysis: use scanpy

After `aggregate_counts_by_polygon`, the cells AnnData (`cells`) is an ordinary single-cell
object, with two extras: the GeoDataFrame (`gdf`, linked through `id`) and the tissue image.
QC, filtering, normalization, highly variable genes, PCA, clustering, marker genes etc. are
done with scanpy directly; this package deliberately has no wrappers for them. For example:

```python
import scanpy as sc

sc.pp.calculate_qc_metrics(cells, inplace=True)
sc.pl.violin(cells, "total_counts")                     # QC plot
gdf["area"] = gdf.area
keep = cells.obs["id"].isin(gdf.loc[gdf["area"] < 20000, "id"]) & (cells.obs["total_counts"] > 50)
cells = cells[keep].copy()

sc.pp.normalize_total(cells)
sc.pp.log1p(cells)
sc.pp.highly_variable_genes(cells, flavor="seurat", n_top_genes=100)
sc.pp.pca(cells)
sc.pp.neighbors(cells)
sc.tl.leiden(cells, resolution=0.65, key_added="clusters")
sc.tl.rank_genes_groups(cells, groupby="clusters", method="wilcoxon")
```

The results (any column in `cells.obs`, or genes) are then shown on the tissue with the
functions below.

## Pipeline order (continued): results on the tissue

7. **Clusters on the tissue: polygons coloured by a category** (`plots.py`)
   - `plot_by_obs(title, gdf, img, adata, *, bbox=None, output_name=None, subdir="Cluster overlays", figsize=(25, 20), color_by="clusters", color_list=None, unassigned="palette", unassigned_label="Unassigned", show_barcodes=False, result_spatial_join=None, barcodes_overlapping=None, alpha=0.7, edge_color="black", edge_width=1.0, edge_alpha=None, background_alpha=0.5, grid=True, show_axes=True, show_legend=True, y_direction="down", rotation=0, rotation_fit="bbox", rotation_pad=0, legend_counts=False)` — each polygon filled with the colour of its category in `adata.obs[color_by]` (eg Leiden clusters, or any labels). Saved at 300 dpi with `output_name`, like every plot.

   * The function expects the following obligatory arguments - (title, gdf, img, adata): `img` can be the image path (only the shown region is read) or an array; `adata` needs `id` and the `color_by` column in `.obs` (eg the clustered cells AnnData). Polygons without a row in `adata` (eg filtered out) are not drawn. Everything else is given by name.
   * **Colours and legend use the whole dataset**: a category keeps its colour in every region (`bbox`), and the legend lists all categories, also those absent from the region (useful when looping over regions). If the column is categorical, its category order is used.

     | Option | Default | What it does |
     |---|---|---|
     | `bbox` | `None` | region to show; polygons crossing its edge are cut off there |
     | `output_name` | `None` | file to save to (folder `Cluster overlays/`); the figure is then **closed** to free memory, so no `plt.close("all")` is needed in loops. `None` shows the plot |
     | `color_by` | `"clusters"` | the `.obs` column to colour by |
     | `color_list` | package palette | colours of the categories in order. The default starts with `'#1f77b4', '#ff7f0e', '#279e68', '#d62728', '#aa40fc', '#8c564b', '#e377c2', '#b5bd61', '#17becf', '#aec7e8', '#ffbb78', '#98df8a'` (30 more follow). A shorter list is extended from that palette |
     | `unassigned` | `"palette"` | the category `unassigned_label` (default "Unassigned"): `"palette"` like any other, `"gray"` grey (#bdbdbd), `"skip"` not drawn and not in the legend |
     | `legend_counts` | `False` | legend entries as "3 (412, 12.5%)": polygons per category and % of all polygons, over the whole dataset |
     | `show_barcodes` | `False` | also draw the bins (needs `result_spatial_join=` and `barcodes_overlapping=`, from `assign_bins_to_polygons`); their legend goes below the category legend |
     | `alpha`, `edge_color`, `edge_width`, `edge_alpha`, `background_alpha`, `grid`, `show_axes`, `show_legend` | | as in `plot_overlay_filtered`; `grid=False, show_axes=False` gives a clean figure |

     Example, one clean figure per region (eg regions from `draw_bboxes(..., mode="multiple")`):
     ```python
     for region_name, bbox in regions:
         sst.plot_by_obs(f"{region_name} — clusters", gdf, source_image, cells, bbox=bbox,
                         color_by="clusters", legend_counts=True, unassigned="gray",
                         grid=False, show_axes=False, output_name=f"{region_name}_clusters.jpg")
     ```


8. **Genes on the tissue: "pseudostaining", single or double** (`plots.py`)

   - `plot_gene_overlay(gdf, img, adata, gene, *, second_gene=None, title=None, bbox=None, output_name=None, ...)` — polygons filled by the expression of `gene`: black (none) to bright green (highest), like a fluorescence image (`sst.BLACK_GREEN`). With `second_gene`: **double staining**, `gene` in green and `second_gene` in red, added together, so cells expressing both appear yellow (like fluorescence co-staining); a small 2-D colour key replaces the colour bar.

   * The function expects the following obligatory arguments - (gdf, img, adata, gene): `img` can be the image path (only the shown region is read); `adata` must have one row per polygon (eg the cells AnnData from `aggregate_counts_by_polygon`): bin-level data stops with an error pointing to that function. The title is optional (default: the gene names) and, like everything else, given by name.
   * Returns `(fig, ax)`. With `output_name` the figure is saved at 300 dpi (in `subdir`, default `Gene overlays/`) and closed.

     | Option | Default | What it does |
     |---|---|---|
     | `second_gene` | `None` | double staining (see above); each gene scaled on its own |
     | `layer` | `None` | use `adata.layers[layer]` instead of `.X` |
     | `log1p` | `True` | show log(1 + expression). **Set `False` if the data is already log-transformed** (eg after `sc.pp.log1p`), or it is transformed twice |
     | `norm_mode` | `"none"` | `"none"`, `"zscore"` (over all cells; symmetric colours; not for double staining) or `"percentile"` (`percentile_range`, default (1, 99), of all cells mapped to 0..1) |
     | `vmin`, `vmax` (`second_vmin`, `second_vmax`) | from the cells drawn | colour range: by default 0 to the highest value among the cells drawn (bbox + cluster filter). Fix it to compare images (give both; one alone is ignored, with a warning) |
     | `cluster_key`, `cluster_filter` | `None` | clusters: outlines in cluster colours and a legend; `cluster_filter` (a name or list) draws only those clusters (all cells still count for normalisation) |
     | `cluster_palette` | scanpy's colours | {cluster: colour}; default scanpy's `adata.uns["<cluster_key>_colors"]` if present, else the package palette over all clusters (same colour in every image) |
     | `draw_cluster_borders`, `border_thickness`, `inner_border`, `inner_border_offset`, `show_cluster_legend` | `True`, `1.0`, `True`, `0.3`, `True` | the cluster outlines (drawn slightly inside each polygon so neighbours' outlines do not overlap) and their legend |
     | `add_gene_label`, `gene_label_inset`, `gene_label_kwargs` | | gene name in the corner |
     | `cmap` | `BLACK_GREEN` | colour map for one gene; `double_colors` (default green, red) for two |
     | `alpha`, `background_alpha`, `grid`, `show_axes` | `0.7`, `0.5`, `False`, `False` | fill and image opacity; a clean figure by default |
     | `rotation`, `rotation_fit`, `rotation_pad` | `0`, `"bbox"`, `0` | turn the view (see "Rotated views: `rotation`") |

   - `plot_gene_overlays_for_list(gdf, img, adata, genes, bboxes, *, subdir="Gene overlays", prefix="gene_overlay", global_scaling=True, custom_gene_norm=None, ...)` — one image per gene and region. `genes` can mix single genes and **pairs for double staining**: `["GeneA", "GeneB", ("GeneA", "GeneB")]`. `bboxes` is `[(region_name, bbox), ...]` (eg from `draw_bboxes(..., mode="multiple")`). With `global_scaling` (default) each gene gets the same colour range in every region (0 to its highest value over all cells), so images are comparable; `custom_gene_norm={gene: (vmin, vmax)}` fixes ranges. Files: `<prefix>_<region>_<gene or gene1+gene2>_<Clust_all or Clust_2-3>.jpg`, in `subdir` of the project directory. Any option of `plot_gene_overlay` can be added (eg `cluster_key=`, `cluster_filter=`). Returns the list of saved files.

     Example, a list of genes plus one double-stained pair, with cluster outlines, in a folder of their own:
     ```python
     paths = sst.plot_gene_overlays_for_list(
         gdf, source_image, cells, genes + [("GeneA", "GeneB")], regions,
         subdir="Gene overlays/marker genes", prefix="markers",
         cluster_key="clusters", border_thickness=0.5)
     ```

   - `build_gene_grid(image_paths, *, output_name=None, subdir="Gene overlays", ncols=None, titles=None, panel_width=4.0, dpi=300)` — arranges saved images into one grid figure, row by row (returns the figure; with `output_name` it is saved in `subdir`, default `Gene overlays/`, and closed). Each image is shrunk while reading to its size in the grid (`panel_width` inches at `dpi`), so many full-resolution overlays need little memory; panels take the images' aspect ratio. `titles`: `None` (default, the overlays carry their own), `"filename"`, or one per image. `ncols` defaults to 4. The paths from `plot_gene_overlays_for_list` are ordered gene by gene, so `ncols=len(regions)` gives one row per gene and one column per region:
     ```python
     paths = sst.plot_gene_overlays_for_list(gdf, img, cells, ["GeneA", ("GeneA", "GeneB")], regions)
     sst.build_gene_grid(paths, ncols=len(regions), output_name="GeneA_grid.png")
     ```

## Argument order in plotting functions

Plotting functions list their arguments in the same groups, in this order, so that an option
is always found in the same place:

1. **Data** (required, positional): `title, gdf, img`, then any data the function needs
   (eg `barcodes_overlapping, result_spatial_join`). Gene plots start with `gdf, img, adata, gene`:
   their title is optional (built from the gene) and given by name.
2. **Region and output**: `bbox, output_name, subdir, figsize`.
3. **What to draw**: options specific to the function (eg `visualize_counts`, `show_overlapping`).
4. **Polygon style**: `cmap, alpha, edge_color, edge_width, edge_alpha`.
5. **Background and decoration**: `background_alpha, grid, show_axes, show_legend, y_direction`,
   then the rotation of the view: `rotation, rotation_fit, rotation_pad`.

Everything after the data must be given by name (eg `bbox=bbox`). Giving it by position raises
a `TypeError`, so a value can never end up in the wrong argument unnoticed.
Applied to every plotting function (`plot_overlay_filtered`, `plot_barcode_overlay`,
`plot_transcripts`, `plot_by_obs`, `plot_gene_overlay`, `plot_gene_overlays_for_list`), and
checked by a test (`tests/test_plotting.py::test_shared_plot_arguments_in_same_order`).

## Image orientation: `y_direction`

Images count rows downwards from the top-left corner (ImageJ, image viewers, image files);
a mathematical plot counts y upwards. Every function that shows an image, or converts
coordinates between the two, has one argument for this, `y_direction="down" | "up"`, with the
same meaning everywhere: the direction in which y grows.

| Function(s) | Default | `"up"` |
|---|---|---|
| plots: `plot_overlay_filtered`, `plot_barcode_overlay`, `plot_transcripts`, `plot_by_obs`, `plot_gene_overlay` (and `plot_gene_overlays_for_list`), `plot_crop_locations`, the plot of `resolve_overlaps` / `subdivide_overlaps(plot=True)` | `"down"`: the image looks as in ImageJ and the widgets | image upside down |
| widgets: `launch_image_slicer`, `draw_bboxes`, `edit_polygons`, `choose_channels` | `"down"` | image upside down (the slicer's crops are still saved as in the image file, y down; its status box says so) |
| `read_cosmx_fov` (data) | `"down"`: CosMx's upward y converted to image rows | CosMx's coordinates kept |
| `assign_bins_to_polygons` (Visium HD data) | `"down"`: Space Ranger's positions are already image rows; nothing converted | bins converted to y upwards (`image_height_px` needed) |

In the plots and widgets only the y axis is turned: the image, polygons, bins and transcripts
keep their coordinates and stay aligned, and a bbox means the same region either way
(`bbox=(xmin, ymin, xmax, ymax)`, `ymin` at the top with `"down"`). Colour keys and legends
are not affected. `build_gene_grid` puts saved images together as they are.

## Rotated views: `rotation`

The image plots (`plot_overlay_filtered`, `plot_barcode_overlay`, `plot_transcripts`,
`plot_by_obs`, `plot_gene_overlay` and `plot_gene_overlays_for_list`) can turn the view, eg to
lay an oblique section horizontally in a figure:

| Option | Default | What it does |
|---|---|---|
| `rotation` | `0` | degrees, **counter-clockwise on screen** (as in InDesign or Illustrator): `-90` is a quarter turn clockwise. 0 leaves the plot exactly as without the option. The turn is about the centre of `bbox` and means the same on screen with `y_direction="up"` |
| `rotation_fit` | `"bbox"` | the region shown. `"bbox"`: the whole bbox (the whole image if `bbox` is None), turned, in an upright frame around it; at angles other than multiples of 90 degrees the frame's corners show tissue beyond the bbox. `"cells"`: an upright frame around the polygons that touch the bbox, turned, so an oblique band of cells fills the frame |
| `rotation_pad` | `0` | margin in pixels around the polygons, with `rotation_fit="cells"` |

- **Image.** Only the part of the image under the turned frame is read (lazily for TIFFs;
  views larger than 8000 px are read downsampled, as without rotation). For multiples of 90
  degrees it is copied pixel for pixel; other angles resample it (bicubic). Where the frame
  reaches past the image, the view is blank.
- **Everything drawn turns with it**: polygons, bins, transcripts, cluster outlines; legends,
  colour bars, keys and labels stay upright.
- **Ticks** give original-image coordinates. At multiples of 90 degrees each axis runs along one
  original axis (eg at -90 the horizontal axis is the original y), labelled so, with ticks at
  round values. At other angles no axis runs along an original one: grid lines and ticks are
  then shown only together (`grid=True, show_axes=True`), each tick giving the original x, y
  where its grid line meets the axis; if only one of the two is on, both are switched off with
  a warning. With both off (eg `plot_gene_overlay`'s defaults) nothing is said.

```python
sst.plot_by_obs("", gdf, source_image, cells, bbox=region, color_by="clusters",
                rotation=-145, rotation_fit="cells", rotation_pad=120,
                grid=False, show_axes=False, output_name="region_turned.png")
```

## Sharing results: 10x export, inspection, cropped coordinates

Module `export.py` (and `shift_polygons` in `geometries.py`).

- `export_to_10x(adata, output_name, *, subdir="Exports", layer=None, gzip_output=True, remove_uncompressed=True)` — writes the cells as 10x Genomics files, into the folder `<project>/<subdir>/<output_name>` (`matrix.mtx.gz`, `barcodes.tsv.gz`, `features.tsv.gz`, the format of Cell Ranger / Space Ranger output), eg for **Trailmaker**, Seurat (`Read10X`) or scanpy (`sc.read_10x_mtx`). Returns the files written.
  * These tools expect **raw counts**: a warning is given if the values are not whole numbers (eg after `sc.pp.normalize_total`/`log1p`). Export the counts from a layer with `layer="counts"`.
  * Whole numbers are written as integers (smaller files). Barcodes are `obs_names`; features are `var["gene_ids"]` (or the gene name), the gene name, and `var["feature_types"]` (or "Gene Expression").
  * `remove_uncompressed=True` (default) keeps only the gzipped files; `False` also writes plain copies; `gzip_output=False` writes plain files only.

     ```python
     sst.export_to_10x(cells, "sample1_trailmaker")   # → Exports/sample1_trailmaker/
     ```

- `export_for_repository(cells, polygons, img, output_name, *, subdir="Exports", layer=None, id_column="id", crop=True, margin=50, description=None)` — one sample as a data package for a repository (eg Zenodo), in the folder `<project>/<subdir>/<output_name>/`:
  * `<output_name>.h5ad`: the cells with **raw counts** in `X` (from `layer`, eg `layer="counts"`, if `X` is normalised; a warning if they are not whole numbers) and no other layers; `.obs` (clusters, polygon names and fields), `.var`, `.obsm`, `.uns` kept; `.uns` gains `X_description`, `normalization`, `crop_offset` and `dataset_description` (the README text);
  * `<output_name>_polygons.parquet`: the cell outlines as GeoParquet (`geopandas.read_parquet`), one row per cell, `id` matching `adata.obs[id_column]`, plus the other polygon columns;
  * `<output_name>_image.tif`: the tissue image around the cells (bounding box plus `margin` px; `crop=False`: the whole image), lossless TIFF, full resolution, original pixel values. The polygons are in the pixel coordinates of this image (moved by the crop's offset, which the README and `.uns["crop_offset"]` record). `img=None`: no image, coordinates unchanged;
  * `README.txt`: what the files are and how they fit together, plus your `description` (eg tissue, age, genotype).

  Returns the paths written.

     ```python
     sst.export_for_repository(cells, gdf, "slide.tif", "sample1_repository", layer="counts",
                               description="Tissue, condition, age; Visium HD 2 µm bins.")
     ```

- `summarize_anndata(adata, name="adata", ...)` / `print_anndata_summary(summary)` — an overview of an AnnData, eg before depositing it in a repository: cells, genes, `X` (shape, sparse, dtype, non-zeros, density, and **`integer_valued`**: whether it really holds whole-number counts), raw, layers, likely cluster/annotation columns, categories, obs/var columns, obsm/varm/obsp/varp/uns keys, and a sample of the expression matrix (cells and genes with most non-zero values).

     ```python
     summary = sst.summarize_anndata(cells, "sample1_cells")
     sst.print_anndata_summary(summary)
     ```

- `shift_polygons(polygons, x_offset, y_offset)` also takes a GeoDataFrame (returns a shifted copy). To share only a cropped image with its polygons, move them onto the crop: `sst.to_crop_coordinates(gdf, crop_name)` for a crop in the manifest, or `sst.shift_polygons(gdf, -x0, -y0)` with its top-left corner.

## Interactive widgets: finishing them

**Messages are coloured by kind** in every widget: red for errors (nothing was done, eg "Draw a
box first"), amber for warnings (done, but check: eg an offset taken from a file name, an image
that seems altered, an invalid or overlapping polygon), blue for notes about the image or the display (a crop
loaded instead of an original, y upwards), plain text for results and instructions (saved,
exported, deleted, how to draw). Lines are single-spaced; a small gap sets apart messages of
different kinds.

The four widgets (`launch_image_slicer`, `draw_bboxes`, `edit_polygons`, `choose_channels`) need
`%matplotlib widget`. They check their arguments and inputs first (eg images too small for a
box, a GeoDataFrame where a polygon list is needed), so such errors appear also in inline mode,
without switching to widget mode; only then do they ask for it. In the slicer the controls are at the top, then the image, then a status
box of fixed height (longer messages scroll inside it), so messages never move the image. Each can be finished, which closes it and frees its memory (its figure
is removed from matplotlib's registry, and its image data and widgets are released; without
this they stay in memory for as long as the notebook runs):

| Widget | Keep working | Finish |
|---|---|---|
| `launch_image_slicer` | **Save crop** / **Save crops** (more crops can follow) | **Save & finish**, or **Close without cropping** (**Close** after a save) |
| `draw_bboxes` | draw (multiple mode: **Add region**) | single: **Save**; multiple: **Done & close** (with nothing to save: closes without a selection) |
| `edit_polygons` | edit | **Done** (the polygons stay available via `.polygons()`) |
| `choose_channels` | channels, colours, limits (preview) | **Done & close** (saves the composite if a file name is given), or **Close without saving** (keeps nothing) |

After finishing, the widget is replaced by a short summary, and plots switch back to
**inline** mode (as `%matplotlib inline`), so the rest of the notebook needs no manual
switching. This is skipped if other interactive figures are still open (switching would close
them; a note says so), and can be turned off with `switch_to_inline=False`.

## Project directory and subfolders

All files are found in, and saved to, one **project directory**:

- Default: the folder of the notebook, or **its parent when the notebook is in a folder named
  `notebooks`**. So a project laid out as

  ```
  my_project/
      notebooks/            the notebooks
      ROIs/                 ImageJ ROI sets
      processed microscopy images/   images made from an original (slicer crops,
                                     composites), with their manifests
      Exports/ ...          outputs, one subfolder each
  ```
  needs no setting.
- Another folder: `sst.set_project_dir(path)` once, at the start of the notebook (a relative
  path is taken relative to the notebook). `sst.get_project_dir()` shows the current one,
  `sst.set_project_dir(None)` goes back to the default.
- Every **relative** path given to a function, input or output (image paths, ROI zips, Space
  Ranger folder, file names, subfolders), is taken inside the project directory. An absolute
  path is used as given.
- `sst.project_path("Exports", "cells.h5ad")` gives `<project>/Exports/cells.h5ad`, for your
  own files (eg `adata.write_h5ad(sst.project_path("Exports", "cells.h5ad"))`).

Every function that saves files takes the file name (`output_name`) and the folder (`subdir`)
separately; the file goes to `<project>/<subdir>/<output_name>`, and missing folders are
created. `output_name=None` shows a plot instead of saving it. Every save prints its full path.

| Function(s) | `subdir` default (also `sst.<NAME>`) |
|---|---|
| `plot_overlay_filtered`, `plot_crop_locations` | `Overlay plots` (`OVERLAY_PLOTS_SUBDIR`) |
| `plot_barcode_overlay` | `Bin overlays` (`BIN_OVERLAYS_SUBDIR`) |
| `plot_by_obs` | `Cluster overlays` (`CLUSTER_OVERLAYS_SUBDIR`) |
| `plot_gene_overlay`, `plot_gene_overlays_for_list`, `build_gene_grid` | `Gene overlays` (`GENE_OVERLAYS_SUBDIR`) |
| `plot_transcripts` | `Transcript plots` (`TRANSCRIPT_PLOTS_SUBDIR`) |
| `export_to_10x`, `export_for_repository` (`output_name` is the folder of the files) | `Exports` (`EXPORTS_SUBDIR`) |

The example notebooks write every default folder name out in their settings cell and pass it
to each function explicitly.

Files that one function writes and another reads have one shared argument, with the same
default in every function that uses it (also available as `sst.<NAME>`):

| Files | Argument (default) | Written by | Read by |
|---|---|---|---|
| Images made from an original (crops, composites) and their manifest `<image>_crops_metadata.json` | `crops_subdir` (`"processed microscopy images"`, `sst.CROPS_SUBDIR`) | `launch_image_slicer`, `make_composite_image`, `choose_channels` (`delete_crops`, `delete_orphan_crops`, `remove_crops` delete) | `find_crop_offset`, `to_original_coordinates`, `to_crop_coordinates`, `polygons_to_imagej_rois`, `draw_bboxes`, `edit_polygons` (ROI export) |
| ImageJ ROI sets (.zip) | `subdir` (`"ROIs"`, `sst.ROIS_SUBDIR`) | `polygons_to_imagej_rois` (and ImageJ) | `load_polys_from_roi` |
| Polygon files (GeoJSON) | `subdir` (`"Polygon files"`, `sst.POLYGONS_SUBDIR`) | `save_polys_to_geojson` | `load_polys_from_geojson` |
| Space Ranger output | `visium_subdir` (`""`: the project directory, `sst.VISIUM_SUBDIR`) | Space Ranger | `assign_bins_to_polygons` |

If you change one of these, define it once in the notebook and pass the same variable to every
function that uses it, eg `CROPS_SUBDIR = "my crops"` and then
`launch_image_slicer(..., crops_subdir=CROPS_SUBDIR)`,
`to_original_coordinates(..., crops_subdir=CROPS_SUBDIR)`. The example notebooks do this for
every folder: their settings cell writes all default names out (`CROPS_SUBDIR = "processed
microscopy images"`, `ROIS_SUBDIR = "ROIs"`, ...) and every call passes them, so a folder is
renamed in one place. Every folder argument has a default (tested:
`tests/test_project_dir.py::test_every_folder_argument_has_a_default`), and every function that
saves writes into the folder given, and nowhere else
(`test_every_saver_writes_into_the_folder_given`).


## A typical run, start to finish
```python
import scanpy as sc
import spatial_sc_tools as sst

# ROIs to polygons in full-image coordinates
sst.set_project_dir("../data/sample1")   # only if the notebook is not in <project>/notebooks
rois = sst.load_polys_from_roi(roi_zip_name)   # in <project>/ROIs
rois = sst.correct_polygons(rois)
rois = sst.resolve_overlaps(rois)
rois, x_offset, y_offset = sst.to_original_coordinates(rois, cropped_image_name)  # processed microscopy images/
gdf = sst.polygons_to_geodataframe(rois)

# Visium HD bins to polygons, and a visual check of the alignment
filtered_adata, result_spatial_join, barcodes_in_overlapping_polygons = sst.assign_bins_to_polygons(gdf)
sst.plot_barcode_overlay("Bins", gdf, source_image_path, barcodes_in_overlapping_polygons,
                         result_spatial_join, bbox=bbox, visualize_counts="colorsize")

# One row per cell, then QC
cells = sst.aggregate_counts_by_polygon(filtered_adata)
sc.pp.calculate_qc_metrics(cells, inplace=True)
gdf["area"] = gdf.area

# Standard single-cell analysis with scanpy (see "Standard single-cell analysis: use scanpy"),
# eg normalize_total, log1p, highly_variable_genes, pca, neighbors, leiden.
# Then show the results on the tissue: by cluster (plot_by_obs) or by gene
# (plot_gene_overlay).
```