"""Project directory and logging.

The project directory is where input files are looked for and outputs are saved (each kind
of output in its own subfolder, see the ``*_SUBDIR`` defaults); ``set_verbosity`` controls the
package's messages.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from ._utils import PathLike, as_path

logger = logging.getLogger(__name__)
PACKAGE_LOGGER_NAME = "spatial_sc_tools"


# ----------------------------------------------------------------------
# Messages
# ----------------------------------------------------------------------


class _LevelPrefixFormatter(logging.Formatter):
    """Print INFO messages as-is and prefix everything else with its level."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if record.levelno == logging.INFO:
            return message
        return f"{record.levelname}: {message}"


def _configure_default_logging() -> None:
    """Make the package's INFO messages visible in notebooks by default.

    Called once when the package is imported. Adds a single handler to the package
    logger, so calling it again has no effect.
    """
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    if package_logger.handlers:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_LevelPrefixFormatter("%(message)s"))
    package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = False


def set_verbosity(level: str | int = "info") -> None:
    """Set how much the package reports while it works.

    Parameters
    ----------
    level
        ``"debug"`` (everything), ``"info"`` (default: progress and summaries),
        ``"warning"`` (only problems) or ``"error"``. A ``logging`` level number
        is accepted too.

    Notes
    -----
    Messages that ask you to act (for example "gene not found") are issued with
    :mod:`warnings` and are not affected by this setting.
    """
    if isinstance(level, str):
        numeric = logging.getLevelName(level.upper())
        if not isinstance(numeric, int):
            raise ValueError(
                f"Unknown verbosity {level!r}; use 'debug', 'info', 'warning' or 'error'."
            )
        level = numeric
    logging.getLogger(PACKAGE_LOGGER_NAME).setLevel(level)


# ----------------------------------------------------------------------
# Project directory
# ----------------------------------------------------------------------


NOTEBOOKS_FOLDER_NAME = "notebooks"
_project_dir: Path | None = None  # set with set_project_dir(); None: the default

# Default subfolders of the project directory. Files that one function writes and another
# reads use the same default on both sides.
# Images made from an original image and their manifests: slicer crops, composites
CROPS_SUBDIR = "processed microscopy images"
ROIS_SUBDIR = "ROIs"  # ImageJ ROI sets (.zip): read and written
# GeoJSON polygon files: save_polys_to_geojson / load_polys_from_geojson
POLYGONS_SUBDIR = "Polygon files"
VISIUM_SUBDIR = ""  # Space Ranger output files: the project directory itself
EXPORTS_SUBDIR = "Exports"  # files for sharing (10x export)
# Saved plots (only when an output_name is given)
OVERLAY_PLOTS_SUBDIR = "Overlay plots"  # plot_overlay_filtered, plot_crop_locations
BIN_OVERLAYS_SUBDIR = "Bin overlays"  # plot_barcode_overlay
CLUSTER_OVERLAYS_SUBDIR = "Cluster overlays"  # plot_by_obs
GENE_OVERLAYS_SUBDIR = "Gene overlays"  # plot_gene_overlay(s_for_list), build_gene_grid
TRANSCRIPT_PLOTS_SUBDIR = "Transcript plots"  # plot_transcripts


def _default_project_dir() -> Path:
    """The working directory, or its parent when it is a folder named "notebooks"."""
    cwd = Path.cwd()
    return cwd.parent if cwd.name == NOTEBOOKS_FOLDER_NAME else cwd


def set_project_dir(path: PathLike | None) -> Path:
    """Set the project directory: where input files are looked for and outputs are saved.

    Every relative path given to the package (file names, subfolders, image paths) is
    taken relative to this folder; absolute paths are used as given.

    Parameters
    ----------
    path
        The folder (must exist). A relative path is taken relative to the notebook's
        folder. None goes back to the default: the notebook's folder, or its parent when
        the notebook is in a folder named "notebooks".

    Returns
    -------
    The project directory, as an absolute path.
    """
    global _project_dir
    if path is None:
        _project_dir = None
    else:
        folder = as_path(path).resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"Project directory not found: {folder}")
        _project_dir = folder
    folder = get_project_dir()
    logger.info("Project directory: %s", folder)
    return folder


def get_project_dir() -> Path:
    """The project directory (see :func:`set_project_dir`), as an absolute path."""
    return _project_dir if _project_dir is not None else _default_project_dir()


def project_path(*parts: PathLike) -> Path:
    """Absolute path of ``parts`` inside the project directory.

    ``project_path("Exports", "cells.h5ad")`` is ``<project>/Exports/cells.h5ad``. An
    absolute part replaces everything before it, so absolute paths are used as given.
    """
    return get_project_dir().joinpath(*(as_path(p) for p in parts))


def _output_file(file_name: PathLike, subdir: PathLike) -> Path:
    """``<project>/<subdir>/<file_name>``, with its folder created."""
    path = project_path(subdir, file_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
