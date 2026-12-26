"""Threads between sewn segments, and highlights for the sewing tools."""

import bpy

from . import SEAM_COLORS, draw_lines, draw_points, version

_handle = None
_cache = {"key": None, "threads": []}

# Set by the running tool: lists of polylines / points in world space.
live = {"hover": [], "side_a": [], "side_b": [], "points": []}


def clear_live():
    for value in live.values():
        value.clear()


def _build_threads(scene):
    from ..stitching import oriented_groups

    out = {}
    for pair in scene.sew_pairs:
        if pair.is_sewn:
            continue
        sides = oriented_groups(scene.stitcher, pair)
        if sides is None:
            continue
        a, b = ([v for run in side for v in run] for side in sides)
        if not a or not b:
            continue
        color = SEAM_COLORS[resolve_color(scene.stitcher, pair) % len(SEAM_COLORS)]
        count = min(12, max(len(a), len(b)))
        lines = out.setdefault(color, [])
        for k in range(count):
            t = k / max(1, count - 1)
            lines.append(tuple(a[round(t * (len(a) - 1))].world_co))
            lines.append(tuple(b[round(t * (len(b) - 1))].world_co))
    return list(out.items())


def resolve_color(props, pair):
    from ..properties import resolve_segment_ref

    seg = resolve_segment_ref(props, pair.group_a[0].segment_id) if pair.group_a else None
    return seg.color_index if seg else 0


def _draw():
    from . import line_pairs

    scene = bpy.context.scene
    props = getattr(scene, "stitcher", None)
    if props is None or not props.show_overlays:
        return
    if props.show_seams and len(scene.sew_pairs):
        key = (version(), scene.name, len(scene.sew_pairs))
        if _cache["key"] != key:
            _cache["threads"] = _build_threads(scene)
            _cache["key"] = key
        for color, coords in _cache["threads"]:
            draw_lines(coords, (*color, 0.6 * props.overlay_opacity), 1.0)
    for name, color, width in (
        ("hover", (1.0, 1.0, 1.0, 0.9), 2.0),
        ("side_a", (1.0, 0.85, 0.1, 1.0), 2.2),
        ("side_b", (0.1, 0.95, 1.0, 1.0), 2.2),
    ):
        for polyline in live[name]:
            draw_lines(line_pairs(polyline), color, props.line_width * width)
    draw_points(live["points"], (1.0, 1.0, 1.0, 1.0), props.line_width * 3.5)


def register_draw_handler():
    global _handle
    if _handle is None and not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def unregister_draw_handler():
    global _handle
    clear_live()
    _cache["key"], _cache["threads"] = None, []
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
