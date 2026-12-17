import logging

import spatial_sc_tools as sst


def test_all_exports_exist():
    assert [name for name in sst.__all__ if not hasattr(sst, name)] == []


def test_star_import():
    namespace = {}
    exec("from spatial_sc_tools import *", namespace)
    assert "assign_bins_to_polygons" in namespace


def test_set_verbosity():
    logger = logging.getLogger("spatial_sc_tools")
    try:
        sst.set_verbosity("warning")
        assert logger.level == logging.WARNING
    finally:
        sst.set_verbosity("info")
    assert logger.level == logging.INFO
