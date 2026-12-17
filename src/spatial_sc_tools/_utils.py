"""Small path helpers shared by the modules (not part of the public API)."""

from __future__ import annotations

import os
from pathlib import Path

PathLike = str | os.PathLike


def as_path(path: PathLike) -> Path:
    """Convert a str or Path to a Path, expanding a leading ``~``."""
    return Path(path).expanduser()


def is_path(obj) -> bool:
    """True if ``obj`` is a str or Path (rather than e.g. an image array)."""
    return isinstance(obj, str) or hasattr(obj, "__fspath__")


def list_files(folder: PathLike, suffixes: tuple[str, ...]) -> list[Path]:
    """Sorted list of files in ``folder`` whose suffix (case-insensitive) is in ``suffixes``."""
    return sorted(p for p in as_path(folder).iterdir() if p.suffix.lower() in suffixes)


def require_geodataframe(obj, argument: str = "gdf") -> None:
    """Raise a clear TypeError unless ``obj`` is a GeoDataFrame (eg a polygon list was given
    where the polygons' GeoDataFrame is needed)."""
    if not (hasattr(obj, "geometry") and hasattr(obj, "columns")):
        raise TypeError(
            f"{argument} must be a GeoDataFrame of polygons (from "
            f"polygons_to_geodataframe(...)), not a {type(obj).__name__}."
        )
