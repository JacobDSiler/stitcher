"""Draws the outline being drawn, and the piece on its way to the body."""

import bpy
import numpy as np

from .. import flat
from .sew_indicators import HOVER, NEON, SECOND

INK = (1.0, 0.85, 0.2, 1.0)
BAD = (1.0, 0.25, 0.2, 1.0)
ghost = {}  # points, tris, label of the piece over the body
_handles = []


def _lines(coords, color, width):
    import gpu
    from gpu_extras.batch import batch_for_shader

    if not len(coords):
        return
    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    line.bind()
    line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    line.uniform_float("lineWidth", width)
    line.uniform_float("color", color)
    batch_for_shader(line, "LINES", {"pos": np.asarray(coords, np.float32)}).draw(line)


def _pairs(line):
    line = np.asarray(line) / flat.frame()
    p = np.c_[line, np.zeros(len(line))]
    return np.stack([p[:-1], p[1:]], 1).reshape(-1, 3)


def _dots(points, color, size):
    import gpu
    from gpu_extras.batch import batch_for_shader

    if not len(points):
        return
    p = np.asarray(points) / flat.frame()
    plain = gpu.shader.from_builtin("UNIFORM_COLOR")
    plain.bind()
    plain.uniform_float("color", color)
    gpu.state.point_size_set(size)
    batch_for_shader(plain, "POINTS", {"pos": np.c_[p, np.zeros(len(p))].astype(np.float32)}).draw(plain)
    gpu.state.point_size_set(1.0)


def _draw_sheet():
    from .pattern_window import tool

    show = tool.get("draft")
    if not show or not flat.is_window(bpy.context.area):
        return
    import gpu

    gpu.state.blend_set("ALPHA")
    x0, y0 = bpy.context.region.view2d.region_to_view(0, 0)
    x1, y1 = bpy.context.region.view2d.region_to_view(bpy.context.region.width, bpy.context.region.height)
    unit = flat.frame()
    if "fold" in show:
        x = show["fold"]
        step = (y1 - y0) * unit / 60
        ends = y0 * unit + np.arange(60) * step
        _lines(np.concatenate([_pairs(np.array([[x, y], [x, y + step * 0.6]])) for y in ends]), SECOND, 1.5)
    for start, axis, at in show["guides"]:
        end = np.array([start[0], at[1]]) if axis == 0 else np.array([at[0], start[1]])
        _lines(_pairs(np.stack([start, end])), (*SECOND[:3], 0.7), 1.2)
    ink = BAD if show["bad"] else INK
    for line in show["faint"]:
        _lines(_pairs(line), (*ink[:3], 0.35), 1.5)
    for line in show.get("images", ()):  # what changes along, on linked pieces
        _lines(_pairs(line), (0.05, 0.05, 0.06, 0.45), 3.5)
        _lines(_pairs(line), (*ink[:3], 0.6), 1.5)
    for line in show["lines"]:
        _lines(_pairs(line), (0.05, 0.05, 0.06, 0.55), 5.0)  # seen on light cloth too
    for line in show["lines"]:
        _lines(_pairs(line), ink, 2.5)
    for line in show["handles"]:
        _lines(_pairs(line), (1, 1, 1, 0.5), 1.0)
        _dots(line, (1, 1, 1, 0.8), 5)
    _dots(show["nodes"], (0.05, 0.05, 0.06, 1), 10)
    _dots(show["nodes"], HOVER, 6.5)
    if len(show["nodes"]):
        _dots(show["nodes"][:1], NEON, 6.5)  # where it closes
    if "cursor" in show:
        _dots([show["cursor"]], ink, 7)
    gpu.state.blend_set("NONE")


def _draw_ghost():
    if not ghost or bpy.app.is_job_running("OBJECT_BAKE"):
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    pos, tris = ghost["points"].astype(np.float32), ghost["tris"]
    plain = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    plain.bind()
    plain.uniform_float("color", (*INK[:3], 0.45))
    batch_for_shader(plain, "TRIS", {"pos": pos}, indices=tris.astype(np.int32)).draw(plain)
    e = np.sort(np.concatenate([tris[:, :2], tris[:, 1:], tris[:, ::2]]), 1)
    _, first, times = np.unique(e[:, 0].astype(np.int64) * len(pos) + e[:, 1], return_index=True, return_counts=True)
    _lines(pos[e[first[times == 1]]].reshape(-1, 3), INK, 2.5)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def register_draw_handler():
    if _handles or bpy.app.background:
        return
    for space, function in ((bpy.types.SpaceImageEditor, _draw_sheet), (bpy.types.SpaceView3D, _draw_ghost)):
        _handles.append((space, space.draw_handler_add(function, (), "WINDOW", "POST_VIEW")))


def unregister_draw_handler():
    ghost.clear()
    while _handles:
        space, handle = _handles.pop()
        space.draw_handler_remove(handle, "WINDOW")
