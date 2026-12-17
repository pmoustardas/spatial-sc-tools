"""Layout of the interactive widgets: the image stays put while messages change."""

import subprocess
import sys
import textwrap

# Run with the real ipympl backend (`%matplotlib widget`) in a separate process, so the backend
# does not leak into the other tests.
SLICER_LAYOUT = textwrap.dedent(
    """
    import matplotlib
    matplotlib.use("module://ipympl.backend_nbagg")
    import matplotlib.pyplot as plt
    import numpy as np
    import tifffile
    from ipympl.backend_nbagg import _Backend_ipympl
    from spatial_sc_tools.widgets import _ImageSlicer

    plt.ion()  # as in a notebook
    path = {path!r}
    tifffile.imwrite(path, np.zeros((300, 400, 3), np.uint8), photometric="rgb")
    slicer = _ImageSlicer(path)
    children = slicer.ui.children
    # Controls first (mode toggle and box colour on top), then the image, as part of the widget ...
    assert children[0].children == (slicer.mode, slicer.box_color), children
    assert children[-2] is slicer.fig.canvas, children
    # ... and not shown a second time on its own after the cell (below the status box).
    assert _Backend_ipympl._to_show == [], _Backend_ipympl._to_show
    # The status box is last and has a fixed height: messages scroll inside it.
    assert children[-1] is slicer.status
    assert slicer.status.layout.height == "160px"
    assert slicer.status.layout.overflow == "auto"
    # The preview fills the figure (no margins above or below it).
    sp = slicer.fig.subplotpars
    assert (sp.left, sp.right, sp.bottom, sp.top) == (0, 1, 0, 1)

    # Opens in "Define box" (listed first); the slice inputs are not shown.
    assert slicer.mode.options == ("Define box", "Slice") and slicer.mode.value == "Define box"
    assert slicer.inputs_box.layout.display == "none" and slicer.rect_selector is not None
    assert slicer.inputs_box in children and slicer.grid_lines == []
    # "Slice": inputs shown, with the default subdivisions, and the 4 x 4 grid drawn.
    slicer.mode.value = "Slice"
    assert slicer.inputs_box.layout.display is None and slicer.rect_selector is None
    assert slicer.slice_choice.value == "Define subdivisions"
    assert (slicer.nx_widget.value, slicer.ny_widget.value) == (4, 4)
    assert len(slicer._grid_boxes()) == 16
    assert len(slicer.grid_lines[0].get_segments()) == 10  # 5 column and 5 row edges
    slicer.mode.value = "Define box"
    assert slicer.inputs_box.layout.display == "none" and slicer.grid_lines == []
    print("OK")
    """
)


def test_slicer_controls_on_top_status_below(tmp_path):
    code = SLICER_LAYOUT.format(path=str(tmp_path / "plain.tif"))
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.rstrip().endswith("OK")


EDITOR_TOOLBAR = textwrap.dedent(
    """
    import matplotlib
    matplotlib.use("module://ipympl.backend_nbagg")
    import matplotlib.pyplot as plt
    from shapely.geometry import box
    from spatial_sc_tools.widgets import PolygonEditor

    plt.ion()
    with plt.ioff():
        ed = PolygonEditor(polygons=[("A", box(0, 0, 10, 10))], bbox=(0, 0, 100, 100))
    canvas = ed.fig.canvas
    names = [item[3] for item in canvas.toolbar.toolitems]
    assert names[-2:] == ["zoom_in", "zoom_out"], names
    assert "save_figure" not in names and "pan" in names
    assert canvas.capture_scroll is False  # the wheel scrolls the notebook
    width = ed.ax.get_xlim()[1] - ed.ax.get_xlim()[0]
    canvas.handle_toolbar_button({"type": "toolbar_button", "name": "zoom_in"})  # as a click
    zoomed = ed.ax.get_xlim()[1] - ed.ax.get_xlim()[0]
    assert abs(zoomed - width / 2) < 1e-6, (width, zoomed)
    canvas.handle_toolbar_button({"type": "toolbar_button", "name": "zoom_out"})
    assert abs(ed.ax.get_xlim()[1] - ed.ax.get_xlim()[0] - width) < 1e-6
    print("OK")
    """
)


def test_editor_zoom_buttons_in_the_ipympl_toolbar():
    run = subprocess.run([sys.executable, "-c", EDITOR_TOOLBAR], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.rstrip().endswith("OK")
