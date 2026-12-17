"""Messages of the widgets coloured by kind: red errors, amber warnings, blue
notes, plain results."""

import numpy as np
from shapely.geometry import box

from spatial_sc_tools.widgets import MESSAGE_COLORS, PolygonEditor, _message_html


def test_message_html():
    assert (
        _message_html("x", "error")
        == f"<span style='color:{MESSAGE_COLORS['error']}'>&#10007; x</span>"
    )
    assert _message_html("x", "warning").startswith(
        f"<span style='color:{MESSAGE_COLORS['warning']}'>&#9888;"
    )
    assert MESSAGE_COLORS["note"] in _message_html("x", "note")
    assert _message_html("x") == "x"  # a plain result: no colour


def test_editor_results_plain_refusals_red():
    ed = PolygonEditor(polygons=[("a", box(0, 0, 10, 10))], img=np.zeros((50, 50, 3), np.uint8))
    ed._undo_step()  # nothing to undo: refused
    assert MESSAGE_COLORS["error"] in ed._help.value
    ed._selected = 0
    ed._delete_selected()  # done: a plain result
    assert "Deleted 'a'" in ed._help.value and "color:" not in ed._help.value
