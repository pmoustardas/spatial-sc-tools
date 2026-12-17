"""Polygons with holes (optional, keep_holes=True) through every function that reads,
writes, moves or uses them: each keeps the holes."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from matplotlib.patches import PathPatch
from shapely.geometry import Polygon, box

import spatial_sc_tools as sst
from spatial_sc_tools.widgets import PolygonEditor

# A cell with a hole (30-70), and a cell inside the hole (40-60); on the synthetic Visium
# grid (bin centres at 5, 15, ..., 195), 16 bin centres lie in the hole, 4 of them in the
# island: the ring has 100 - 16 = 84 bins, the island 4.
RING = Polygon(
    [(0, 0), (100, 0), (100, 100), (0, 100)], holes=[[(30, 30), (70, 30), (70, 70), (30, 70)]]
)
ISLAND = box(40, 40, 60, 60)
POLYGONS = [("ring", RING), ("island", ISLAND), ("other", box(150, 150, 190, 190))]


def _by_name(polygons):
    return {str(e[0]): e[1] for e in polygons}


@pytest.fixture
def holed_gdf():
    gdf = sst.polygons_to_geodataframe(POLYGONS)
    gdf["id"] = gdf["name"]  # the ROI names as ids
    return gdf


def test_imagej_rois_round_trip_keeps_holes_and_names(tmp_path):
    sst.polygons_to_imagej_rois(POLYGONS, "holes.zip", subdir="")
    back = _by_name(sst.load_polys_from_roi("holes.zip", subdir="", keep_holes=True))
    assert set(back) == {"ring", "island", "other"}  # the names as written
    assert back["ring"].equals(RING) and back["island"].equals(ISLAND)
    # by default holes are dropped; one polygon left: the ROI keeps its name
    default = _by_name(sst.load_polys_from_roi("holes.zip", subdir=""))
    assert default["ring"].equals(Polygon(RING.exterior))


def test_geojson_round_trip_keeps_holes():
    path = sst.save_polys_to_geojson(POLYGONS, "holes", subdir="")
    back = _by_name(sst.load_polys_from_geojson(path.name, subdir=""))
    assert back["ring"].equals(RING) and back["island"].equals(ISLAND)


def test_moving_and_geodataframe_keep_holes(holed_gdf):
    moved = _by_name(sst.shift_polygons(POLYGONS, 10, 20))
    assert moved["ring"].equals(shapely.affinity.translate(RING, 10, 20))
    assert holed_gdf.geometry.iloc[0].equals(RING)
    moved_gdf = sst.shift_polygons(holed_gdf, 10, 20)
    assert len(moved_gdf.geometry.iloc[0].interiors) == 1


@pytest.mark.parametrize("outer", [True, False])
def test_simplify_and_check_keep_holes(outer):
    out = _by_name(sst.simplify_polygons(POLYGONS, tolerance_px=1, simplify_outer_edges=outer))
    assert out["ring"].equals(RING) and out["island"].equals(ISLAND)
    assert sst.check_polygons(POLYGONS).empty  # the island in the hole is no overlap


def test_cells_with_holes_divided_with_their_holes():
    overlapping = [*POLYGONS, ("neighbour", box(90, 0, 130, 100))]
    out = _by_name(sst.resolve_overlaps(sst.correct_polygons(overlapping, keep_holes=True),
                                        plot=False))  # fmt: skip
    assert len(out["ring"].interiors) == 1 and out["island"].equals(ISLAND)
    assert out["ring"].bounds[2] == pytest.approx(95)  # the overlap divided in its middle


def test_bins_and_transcripts_in_a_hole_go_to_the_island(visium_dir, holed_gdf):
    bins, _, _ = sst.assign_bins_to_polygons(holed_gdf, visium_dir)
    counts = bins.obs["id"].value_counts().to_dict()
    assert counts["ring"] == 84 and counts["island"] == 4
    transcripts = pd.DataFrame({"x": [10, 35, 50], "y": [10, 35, 50]})  # ring, hole, island
    assigned = sst.assign_transcripts_to_polygons(transcripts, holed_gdf)
    assert assigned["id"].tolist()[0] == "ring" and pd.isna(assigned["id"].iloc[1])
    assert assigned["id"].iloc[2] == "island"


def test_exports_keep_holes(tmp_path, visium_dir, holed_gdf, rgb_image):
    bins, _, _ = sst.assign_bins_to_polygons(holed_gdf, visium_dir)
    cells = sst.aggregate_counts_by_polygon(bins)
    spatial = sst.make_spatial_anndata(cells, holed_gdf, rgb_image)
    wkt = dict(zip(spatial.obs["id"].astype(str), spatial.obs["polygon_wkt"], strict=True))
    assert shapely.from_wkt(wkt["ring"]).equals(RING)
    paths = sst.export_for_repository(cells, holed_gdf, None, "pkg", subdir=tmp_path)
    shapes = gpd.read_parquet(paths["polygons"]).set_index("id")
    assert shapes.geometry["ring"].equals(RING)


def test_editor_draws_holes_open_and_keeps_them():
    ed = PolygonEditor(polygons=POLYGONS, bbox=(-10, -10, 200, 200))
    assert isinstance(ed._artists[0][0][0], PathPatch)  # the hole is drawn as a hole
    assert type(ed._artists[2][0][0]).__name__ == "Polygon"  # no hole: a plain polygon
    ed._move_vertex(0, 1, 110, 0)  # the outline is edited; the hole stays
    ed._update_artists(0)  # as while dragging
    assert (110, 0) in map(tuple, ed._artists[0][0][0].get_path().vertices)
    result = _by_name(ed.polygons())
    assert result["ring"].exterior.coords[1] == (110, 0)
    assert result["ring"].interiors[0].bounds == (30, 30, 70, 70)
    assert result["island"].equals(ISLAND)


@pytest.mark.parametrize("hole_direction", [1, -1])
def test_hole_drawn_open_whatever_its_direction(hole_direction):
    import matplotlib.pyplot as plt

    from spatial_sc_tools.widgets import _polygon_patch

    hole = list(RING.interiors[0].coords)[::hole_direction]
    fig, ax = plt.subplots(figsize=(2, 2), dpi=100)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100), ax.set_ylim(0, 100), ax.axis("off")
    ax.add_patch(_polygon_patch(Polygon(RING.exterior, [hole]), facecolor="black"))
    fig.canvas.draw()
    red = np.asarray(fig.canvas.buffer_rgba())[..., 0]
    assert red[100, 100] == 255 and red[180, 20] == 0  # hole white, ring filled


def test_result_plot_draws_holes_open():
    import matplotlib.pyplot as plt

    sst.resolve_overlaps(POLYGONS, plot=True, figsize=(3, 3))
    patches = plt.gcf().axes[0].patches
    assert [type(p).__name__ for p in patches] == ["PathPatch", "Polygon", "Polygon"]


# ---------------------------------------------------------------- editing holes in the editor


def _hole_editor(**kwargs):
    from test_polygon_editor import _click

    ed = PolygonEditor(polygons=POLYGONS, bbox=(-10, -10, 110, 110), **kwargs)
    _click(ed, 10, 10)  # in the ring: active
    assert ed._selected == 0
    return ed


def _hole(ed):
    ring = _by_name(ed.polygons())["ring"]
    return [tuple(round(v, 6) for v in c) for c in ring.interiors[0].coords[:-1]]


def test_hole_vertices_move_like_outline_vertices():
    from test_polygon_editor import _drag

    ed = _hole_editor()
    _drag(ed, (30, 30), (25, 25))
    assert (25, 25) in _hole(ed) and len(_hole(ed)) == 4
    assert _by_name(ed.polygons())["ring"].exterior.coords[:-1] == RING.exterior.coords[:-1]
    ed._undo_step()
    assert _by_name(ed.polygons())["ring"].equals(RING)


def test_hole_vertex_held_back_from_the_outline():
    from test_polygon_editor import _drag

    from spatial_sc_tools.widgets import HOLE_GAP_PX

    ed = _hole_editor()
    _drag(ed, (30, 30), (-5, -5))  # out of the polygon: held back on the way
    ring = _by_name(ed.polygons())["ring"]
    assert ring.is_valid and len(ring.interiors) == 1
    gap = Polygon(ring.interiors[0]).exterior.distance(ring.exterior)
    assert HOLE_GAP_PX <= gap < HOLE_GAP_PX + 0.1  # as close as allowed
    assert "held back" in ed._help.value
    # an outline vertex cannot be pulled onto the hole either
    _drag(ed, (100, 100), (50, 50))
    ring = _by_name(ed.polygons())["ring"]
    assert (
        ring.is_valid and Polygon(ring.interiors[0]).exterior.distance(ring.exterior) >= HOLE_GAP_PX
    )


def test_vertex_added_on_a_hole_edge():
    from test_polygon_editor import _click

    ed = _hole_editor()
    ed._mode.value = "Add vertex"
    _click(ed, 50, 30)  # on the hole's lower edge
    assert len(_hole(ed)) == 5 and (50, 30) in [(round(x), round(y)) for x, y in _hole(ed)]


def test_hole_removed_with_its_last_vertices_and_exported_as_simple_polygon():
    import roifile
    from test_polygon_editor import _click

    ed = _hole_editor()
    ed._mode.value = "Delete vertex"
    _click(ed, 30, 30)
    assert len(_hole(ed)) == 3
    _click(ed, 70, 70)  # a hole needs 3 vertices: removed
    ring = _by_name(ed.polygons())["ring"]
    assert not ring.interiors and ring.equals(Polygon(RING.exterior))
    assert "no holes now" in ed._help.value
    ed._export_name.value = "edited"
    ed._export_rois_btn.click()
    assert [r.composite for r in roifile.roiread(ed.last_export)] == [False, False, False]
    ed._undo_step()  # the hole is back
    assert len(_by_name(ed.polygons())["ring"].interiors) == 1


def test_shared_vertex_of_a_hole_and_the_cell_in_it_move_together():
    from test_polygon_editor import _click, _drag

    island = box(30, 30, 70, 70)  # fills the hole exactly: they share all four vertices
    ed = PolygonEditor(polygons=[("ring", RING), ("island", island)], bbox=(-10, -10, 110, 110),
                       move_shared=True)  # fmt: skip
    _click(ed, 50, 50)  # in the island
    assert ed._selected == 1
    _drag(ed, (30, 30), (35, 35))
    result = _by_name(ed.polygons())
    assert (35, 35) in result["island"].exterior.coords and (35, 35) in _hole(ed)


def test_composite_of_several_outlines_keeps_part_names(tmp_path):
    """Only a composite ROI giving one polygon keeps its own name; separate outlines are
    still <roi>_part1, <roi>_part2, ... (also with holes dropped)."""
    import roifile

    def path(*rings):
        out = []
        for ring in rings:
            out += [0, *ring[0]]
            for x, y in ring[1:]:
                out += [1, x, y]
            out.append(4)
        return np.asarray(out, dtype=np.float32)

    square = [(0, 0), (0, 10), (10, 10), (10, 0)]  # counterclockwise on screen: an outline
    far = [(20, 0), (20, 10), (30, 10), (30, 0)]
    hole = [(3, 3), (6, 3), (6, 6), (3, 6)]  # the other direction: a hole
    rois = []
    for name, rings in (("two", (square, far)), ("two_holed", (square, hole, far))):
        roi = roifile.ImagejRoi.frompoints([(0, 0), (1, 0), (1, 1)])
        roi.name, roi.roitype = name, roifile.ROI_TYPE.RECT
        roi.multi_coordinates = path(*rings)
        roi.shape_roi_size = len(roi.multi_coordinates)
        roi.n_coordinates = 0
        rois.append(roi)
    roifile.roiwrite(tmp_path / "multi.zip", rois)
    names = [n for n, _ in sst.load_polys_from_roi("multi.zip", subdir=tmp_path)]
    assert names == ["two_part1", "two_part2", "two_holed_part1", "two_holed_part2"]
