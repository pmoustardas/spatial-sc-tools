"""Cells from ImageJ point ROIs, expanded by Voronoi within polygon areas."""

import itertools

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box
from synthetic import square, write_roi_zip

import spatial_sc_tools as sst


def _overlap(cells):
    return sum(a.intersection(b).area for (_, a), (_, b) in itertools.combinations(cells, 2))


def test_load_points_from_roi(tmp_path):
    (tmp_path / "ROIs").mkdir()  # tmp_path is the project directory
    write_roi_zip(
        tmp_path / "ROIs" / "r.zip",
        {"area": square(0, 0, 100)},
        points={"nuclei": np.array([[10, 20], [30, 40], [10, 20]]), "single": [[50, 60]]},
    )
    with pytest.warns(UserWarning, match="1 point.*earlier point.*nuclei_3"):
        points = sst.load_points_from_roi("r.zip")  # default subdir "ROIs"
    assert [(n, p.x, p.y) for n, p in points] == [
        ("nuclei_1", 10, 20), ("nuclei_2", 30, 40), ("single", 50, 60),  # one point: its name
    ]  # fmt: skip
    # The areas in the same file, without the points
    assert [n for n, _ in sst.load_polys_from_roi("r.zip")] == ["area"]


def test_point_rois_skipped_by_load_polys_say_where_to_read_them(tmp_path, caplog):
    write_roi_zip(tmp_path / "r.zip", {"area": square(0, 0, 10)}, points={"p": [[1, 1]]})
    sst.load_polys_from_roi("r.zip", subdir="")
    assert "load_points_from_roi" in caplog.text


def test_cells_cover_each_area_without_overlaps():
    areas = [("left", box(0, 0, 100, 100)), ("right", box(100, 0, 200, 100))]
    points = [("a", Point(20, 50)), ("b", Point(70, 50)), ("c", Point(150, 50))]
    cells = sst.voronoi_cells(points, areas)
    assert [n for n, _ in cells] == ["left_a", "left_b", "right_c"]
    assert all(isinstance(c, Polygon) for _, c in cells)
    assert _overlap(cells) == pytest.approx(0, abs=1e-9)
    assert sum(c.area for _, c in cells) == pytest.approx(20000)
    cell = dict(cells)
    assert cell["left_a"].equals(box(0, 0, 45, 100))  # border halfway between a and b
    assert cell["right_c"].equals(box(100, 0, 200, 100))  # one point: the whole area
    assert sst.check_polygons(cells).empty


def test_points_outside_and_empty_areas_reported():
    areas = [("full", box(0, 0, 10, 10)), ("empty", box(20, 0, 30, 10))]
    points = [("in", Point(5, 5)), ("edge", Point(10, 5)), ("out", Point(50, 50))]
    with pytest.warns(UserWarning) as record:
        cells = sst.voronoi_cells(points, areas)
    messages = " ".join(str(w.message) for w in record)
    assert "outside every area" in messages and "out" in messages
    assert "contain no points" in messages and "empty" in messages
    assert [n for n, _ in cells] == ["full_in", "full_edge"]  # on the border counts as inside


def test_concave_area_gives_one_polygon_per_cell():
    # U shape: the nearest point to the top of the right arm is the point in the left arm,
    # but the left arm's cell would then be in two pieces.
    u_shape = Polygon([(0, 0), (100, 0), (100, 100), (60, 100), (60, 20), (40, 20), (40, 100),
                       (0, 100)])  # fmt: skip
    points = [("left", Point(20, 60)), ("bottom", Point(50, 5))]
    cells = sst.voronoi_cells(points, [("u", u_shape)])
    assert all(isinstance(c, Polygon) for _, c in cells)
    assert all(c.covers(p) for (_, c), (_, p) in zip(cells, points, strict=True))
    assert sum(c.area for _, c in cells) == pytest.approx(u_shape.area)
    assert _overlap(cells) == pytest.approx(0, abs=1e-9)


def test_overlapping_areas_warned():
    areas = [("a", box(0, 0, 10, 10)), ("b", box(8, 0, 20, 10))]
    with pytest.warns(UserWarning, match="1 pair.*20.0 px"):
        sst.voronoi_cells([("p", Point(2, 2)), ("q", Point(15, 5))], areas)


def test_round_trip_through_imagej_rois(tmp_path):
    write_roi_zip(
        tmp_path / "r.zip",
        {"band": [[0, 0], [300, 0], [300, 100], [0, 100]]},
        points={"nuclei": np.array([[30, 50], [100, 40], [180, 60], [260, 50]])},
    )
    points = sst.load_points_from_roi("r.zip", subdir="")
    areas = sst.load_polys_from_roi("r.zip", subdir="")
    cells = sst.voronoi_cells(points, areas)
    path = sst.polygons_to_imagej_rois(cells, "cells.zip")
    back = sst.load_polys_from_roi(path.name)
    assert [n for n, _ in back] == [n for n, _ in cells]
    assert all(
        a.hausdorff_distance(b) <= 0.71 for (_, a), (_, b) in zip(cells, back, strict=True)
    )  # whole-pixel rounding only


def test_cut_off_piece_shared_among_bordering_cells():
    # The left point's nearest region also covers the top of the right arm (1199 px²), which
    # borders two other cells: it is removed from the left cell and shared between them.
    import shapely
    from shapely.geometry import MultiPoint

    u_shape = Polygon([(0, 0), (100, 0), (100, 100), (60, 100), (60, 20), (40, 20), (40, 100),
                       (0, 100)])  # fmt: skip
    points = [(str(k), Point(xy)) for k, xy in enumerate([(20, 80), (30, 10), (70, 10), (95, 5)])]
    diagram = shapely.voronoi_polygons(
        MultiPoint([p for _, p in points]), extend_to=u_shape, ordered=True
    )
    own = [  # each point's own piece of its plain Voronoi cell
        next(g for g in getattr(c.intersection(u_shape), "geoms", [c.intersection(u_shape)])
             if g.covers(p))
        for c, (_, p) in zip(diagram.geoms, points, strict=True)
    ]  # fmt: skip
    cells = sst.voronoi_cells(points, [("u", u_shape)])
    assert all(isinstance(c, Polygon) for _, c in cells)
    assert sum(c.area for _, c in cells) == pytest.approx(u_shape.area)
    assert _overlap(cells) == pytest.approx(0, abs=1e-9)
    assert dict(cells)["u_0"].area == pytest.approx(own[0].area)  # its cut-off piece removed
    grown = [n for (n, c), o in zip(cells, own, strict=True) if c.area > o.area + 1e-6]
    assert len(grown) == 2  # shared between the two bordering cells


def test_clean_areas_cleans_the_areas_first():
    import matplotlib.pyplot as plt

    hole = [(5, 5), (8, 5), (8, 8), (5, 8)]
    areas = [
        ("a", Polygon([(0, 0), (10, 0), (10, 10), (0, 10)], [hole])),  # with a hole
        ("b", box(8, 0, 20, 10)),  # overlaps "a" by 20 px²
    ]
    points = [("p", Point(2, 2)), ("q", Point(15, 5)), ("r", Point(9, 5))]  # r: in the overlap
    with pytest.warns(UserWarning) as record:
        cells = sst.voronoi_cells(points, areas, clean_areas=True)
    messages = " ".join(str(w.message) for w in record)
    assert "1 area(s) had holes" in messages and ": a" in messages
    assert "overlap" not in messages  # the areas no longer overlap
    assert plt.get_fignums() == []  # subdivide_overlaps did not plot
    assert _overlap(cells) == pytest.approx(0, abs=1e-6)
    assert sum(c.area for _, c in cells) == pytest.approx(200)  # 20 x 10, hole filled
    assert len(cells) == 3


def test_overlap_options():
    areas = [("a", box(0, 0, 10, 10)), ("b", box(8, 0, 20, 10))]
    points = [("p", Point(2, 2)), ("q", Point(15, 5))]
    cells = sst.voronoi_cells(
        points,
        areas,
        clean_areas=True,
        overlap_method="subdivide_overlaps",
        overlap_options={"snap_tolerance": 0.1},
    )
    assert _overlap(cells) == pytest.approx(0, abs=1e-6)
    with pytest.raises(TypeError, match="plot"):
        sst.voronoi_cells(points, areas, clean_areas=True, overlap_options={"plot": True})


def test_clean_areas_default_method_and_unknown_arguments():
    areas = [("a", box(0, 0, 12, 10)), ("b", box(10, 0, 20, 10))]
    points = [("p", Point(2, 2)), ("q", Point(15, 5))]
    cells = dict(sst.voronoi_cells(points, areas, clean_areas=True))  # resolve_overlaps
    assert cells["a_p"].bounds == pytest.approx((0, 0, 11, 10))  # split in the middle
    with pytest.raises(TypeError, match="sample_spacing"):  # an option of the other method
        sst.voronoi_cells(points, areas, clean_areas=True, overlap_method="subdivide_overlaps",
                          overlap_options={"sample_spacing": 1})  # fmt: skip
    with pytest.raises(ValueError, match="overlap_method"):
        sst.voronoi_cells(points, areas, clean_areas=True, overlap_method="nope")
    with pytest.raises(TypeError, match="unexpected"):
        sst.voronoi_cells(points, areas, clean_area=True)
    with pytest.raises(TypeError, match="unexpected"):  # the argument's name before clean_areas
        sst.voronoi_cells(points, areas, resolve_overlaps=True)
