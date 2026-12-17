# spatial-sc-tools

A Python library that turns cell outlines into a cell-by-gene table with each cell on the
tissue image. Crop large slide images for tracing cells in ImageJ, clean up the outlines and
divide their overlaps, sum the Visium HD bins (or CosMx transcripts) inside each cell, and plot
clusters and genes on the tissue.

See [OVERVIEW.md](OVERVIEW.md) for the full pipeline and every function's arguments.

## Install

You need [conda](https://conda-forge.org/download/) (Miniforge recommended; Anaconda or
Miniconda work too; `mamba` can replace `conda` below for a faster install). In a terminal
(Windows: the "Miniforge Prompt"), from the repository's root folder:

```bash
conda env create -f environment.yml    # creates the environment "spatial-sc-tools" (a few minutes)
conda activate spatial-sc-tools
pip install .                          # installs the library into it
```

`environment.yml` lists every dependency of the library (Python 3.12, conda-forge) and what the
example notebooks need (JupyterLab, Leiden clustering, scikit-learn), at the versions the library
was tested with, so the tests pass and the examples give the published results. To check the install:
`python -c "import spatial_sc_tools as sst; print(len(sst.__all__), 'functions')"`.

Then open a notebook with `jupyter lab`, or in VS Code choose the kernel "spatial-sc-tools". The
interactive tools (cropper, region selector, polygon editor) need `%matplotlib widget` (ipympl,
installed with the environment).

Update: `conda env update -f environment.yml --prune`, then `pip install .` again.
Remove: `conda env remove -n spatial-sc-tools`.

**Development** (tests, linting, editable install): `conda env create -f environment-dev.yml`,
`conda activate spatial-sc-tools-dev`, `pip install -e ".[dev]"`, then `pytest` and
`ruff check src tests`.

## Example notebooks

In [`examples/`](examples/), each running start to finish on published data (outputs are written
into a project folder next to the notebook):

* `Visium HD example - slide 401.ipynb`: mouse cornea (wild type), Visium HD 2 µm bins and 1,202
  cells traced in ImageJ: cropping, ROI cleaning, overlaps, bins to cells, clustering, genes and
  gene programs on the tissue, exports. The input files (about 280 MB, from ZENODO,
  doi:10.5281/zenodo.25323559) are downloaded by the notebook.
* `CosMx example - Lung5_Rep1 FOV 1.ipynb`: one field of view of NanoString's public CosMx
  NSCLC dataset (download instructions in the notebook): transcripts and CosMx's cells, bins,
  clustering, genes on the tissue, global coordinates.

## Short example

```python
import spatial_sc_tools as sst

sst.set_project_dir("..")   # project folder; default: the notebook's folder, or its parent if it is "notebooks"
rois = sst.load_polys_from_roi("RoiSet.zip")                   # in <project>/ROIs
rois = sst.resolve_overlaps(sst.correct_polygons(rois))
rois, x_offset, y_offset = sst.to_original_coordinates(rois, "slide_cropped (1200 x 3400).tif")
gdf = sst.polygons_to_geodataframe(rois)

bins, joined, overlapping = sst.assign_bins_to_polygons(gdf)   # see "Input files" below
cells = sst.aggregate_counts_by_polygon(bins)                  # one row per cell
spatial_cells = sst.make_spatial_anndata(cells, gdf, "slide.tif")  # for scanpy/squidpy spatial tools
sst.export_to_10x(cells, "slide_trailmaker")                   # Exports/slide_trailmaker/, e.g. for Trailmaker

# ...analysis with scanpy...
sst.polygons_to_imagej_rois(gdf, "cells.zip", offset_rois_to_crop="slide_cropped (1200 x 3400).tif")
# → "ROIs/cells.zip" in the project, opens in ImageJ on top of the crop
```

## Input files

`assign_bins_to_polygons` reads two Space Ranger output files:

| File | Default name | Option to change the name |
|---|---|---|
| Expression matrix | `filtered_feature_bc_matrix.h5` | `h5_filename=` |
| Bin positions | `tissue_positions.parquet` | `positions_filename=` |

By default they are looked for in the project directory (see `set_project_dir`), and then in
its `spatial/` subfolder. Pass `visium_subdir=` to look in another folder (and its `spatial/`
subfolder) instead. The folder where each file was found is printed. A missing file stops the
function with an error listing every path it tried. Details: [OVERVIEW.md](OVERVIEW.md), section 5.

## Authors

Petros Moustardas (petros.moustardas@liu.se, moustardas@gmail.com) and Harish Kalaiarasan
(harish.kalaiarasan@liu.se), Linköping University.

## How to cite

Please cite the paper describing the library (reference to follow) and this software
(`CITATION.cff`; GitHub's "Cite this repository").

## License

BSD 3-Clause License, see [LICENSE](LICENSE).

## Acknowledgements

The library has been developed with assistance of ChatGPT (models GPT-4o and GPT-5) for
individual functions and snippets while analyzing data, and Claude Code (model
claude-opus-5-5) for function consolidation into a library and code cleanup.
