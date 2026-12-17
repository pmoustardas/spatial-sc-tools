"""Polygons made of several parts (MultiPolygon, eg from a GeoJSON file of another program)."""

import logging

import matplotlib.pyplot as plt
import pytest
from shapely.geometry import MultiPolygon, Polygon, box

import spatial_sc_tools as sst
from spatial_sc_tools.geometries import _plot_polygons
from spatial_sc_tools.widgets import PolygonEditor

TWO_PARTS = MultiPolygon([box(0, 0, 10, 10), box(20, 0, 32, 10)])  # 100 px² and 120 px²


def test_resolve_overlaps_keeps_the_largest_part_with_a_warning():
    with pytest.warns(UserWarning, match=r"1 polygon\(s\) are made of several separate parts.*: m"):
        result, issues = sst.resolve_overlaps(
            [("m", TWO_PARTS), ("far", box(100, 0, 110, 10))], plot=False, return_issues=True
        )
    kept = dict((name, geom) for name, geom, *_ in result)["m"]
    assert kept.equals(box(20, 0, 32, 10))  # the largest part
    (row,) = issues.itertuples(index=False)
    assert (row.polygon_1, row.issue) == ("m", "multipart_input")
    assert "100.0 px²" in row.description


def test_resolve_overlaps_cut_off_parts_still_pieces_dropped():
    """A polygon cut in two by another one (a cross) is not a multi-part input."""
    cross = [("h", box(0, 40, 100, 60)), ("v", box(45, 0, 55, 100))]
    _, issues = sst.resolve_overlaps(cross, plot=False, return_issues=True)
    assert "multipart_input" not in set(issues["issue"])


def test_editor_exports_multipart_polygons_with_a_warning(tmp_path):
    ed = PolygonEditor(polygons=[("m", TWO_PARTS), ("s", box(50, 0, 60, 10))], export_name="ex")
    ed._export_geojson_btn.click()
    assert "kept as MultiPolygons: m" in ed._help.value
    back = dict(sst.load_polys_from_geojson("ex.geojson"))
    assert back["m"].equals(TWO_PARTS) and set(back) == {"m", "s"}
    ed._export_rois_btn.click()
    assert "one ROI per part" in ed._help.value
    rois = [name for name, _ in sst.load_polys_from_roi("ex.zip")]
    assert rois == ["m_part1", "m_part2", "s"]


def test_result_plot_draws_every_part(caplog):
    _plot_polygons([("m", TWO_PARTS), ("gone", None)])
    ax = plt.gcf().axes[0]
    colours = {tuple(p.get_facecolor()) for p in ax.patches}
    assert len(ax.patches) == 2 and len(colours) == 1  # both parts, in one colour
    assert "Polygon 'gone' is missing or empty and is not plotted" in caplog.text
    assert "'m'" not in caplog.text


@pytest.fixture(autouse=True)
def _messages(caplog):
    caplog.set_level(logging.INFO, logger="spatial_sc_tools")


def test_correct_polygons_cleans_and_reports_multipolygons():
    """The parts of a MultiPolygon get the same cleaning as polygons (holes, orientation) and
    it is reported as "multipart"."""
    holed = Polygon([(0, 0), (0, 10), (10, 10), (10, 0)], [[(3, 3), (6, 3), (6, 6), (3, 6)]])
    clockwise = Polygon([(20, 0), (20, 5), (25, 5), (25, 0)])
    multi = MultiPolygon([holed, clockwise])
    polygons = [("m", multi), ("p", box(40, 0, 50, 10))]

    result, issues = sst.correct_polygons(polygons, return_issues=True)
    m = dict(result)["m"]
    assert isinstance(m, MultiPolygon) and len(m.geoms) == 2
    assert not any(part.interiors for part in m.geoms)  # holes removed (keep_holes=False)
    assert all(part.exterior.is_ccw for part in m.geoms)  # oriented
    rows = {issue: desc for name, _, issue, desc in issues.itertuples(index=False) if name == "m"}
    assert rows["holes_removed"] == "1 hole(s), 9.0 px², removed"
    assert rows["multipart"].startswith("made of 2 separate parts; kept as it is")

    kept, issues = sst.correct_polygons(polygons, keep_holes=True, return_issues=True)
    assert len(dict(kept)["m"].geoms[0].interiors) == 1
    assert list(issues["issue"]) == ["multipart"]
