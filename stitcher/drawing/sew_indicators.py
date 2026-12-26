"""Threads between sewn segments, and live feedback for the sewing tools."""

import bpy

from . import SEAM_COLORS, draw_lines, draw_points, version, visible_objects

_handles = []
_cache = {"key": None, "threads": []}

NEON = (0.35, 1.0, 0.35, 1.0)
SECOND = (0.1, 0.95, 1.0, 1.0)
HOVER = (1.0, 1.0, 1.0, 0.95)
GUIDE = (0.2, 0.55, 1.0, 1.0)
WARN = (1.0, 0.3, 0.25, 1.0)

# Set by the running tool. Lines are polylines in world space, in sewing
# direction: each gets a notch near its start.
live = {
    "hover": [], "side_a": [], "side_b": [], "plain": [],
    "points": [], "guide": [], "label": [],
}


def clear_live():
    for value in live.values():
        value.clear()


def _build_threads(scene, visible):
    from ..stitching import oriented_groups

    hidden = {s.segment_id for s in scene.stitcher.seam_segments if s.object_name not in visible}
    out = {}
    for pair in scene.sew_pairs:
        if pair.is_sewn or any(r.segment_id in hidden for g in (pair.group_a, pair.group_b) for r in g):
            continue
        sides = oriented_groups(scene.stitcher, pair)
        if sides is None:
            continue
        a, b = ([v for run in side for v in run] for side in sides)
        if not a or not b:
            continue
        color = SEAM_COLORS[resolve_color(scene.stitcher, pair) % len(SEAM_COLORS)]
        lines, starts = out.setdefault(color, ([], []))
        for k in range(12):
            lines += (_at(a, k / 11), _at(b, k / 11))
        starts += [[tuple(v.world_co) for v in side] for side in (a, b)]
    return list(out.items())


def _at(refs, t):
    """The point a share ``t`` along a run, by length."""
    from mathutils import Vector

    points = [Vector(r.world_co) for r in refs]
    steps = [(b - a).length for a, b in zip(points, points[1:])]
    left = t * sum(steps)
    for a, b, step in zip(points, points[1:], steps):
        if left <= step and step > 0:
            return tuple(a.lerp(b, left / step))
        left -= step
    return tuple(points[-1])


def resolve_color(props, pair):
    from ..properties import resolve_segment_ref

    seg = resolve_segment_ref(props, pair.group_a[0].segment_id) if pair.group_a else None
    return seg.color_index if seg else 0


def _notches(polylines, pixels):
    """Arrow heads near the start of each line, facing the viewer."""
    from mathutils import Vector

    rv3d = bpy.context.region_data
    region = bpy.context.region
    if rv3d is None:
        return []
    out = []
    view = rv3d.view_rotation @ Vector((0, 0, 1))
    for line in polylines:
        points = [Vector(p) for p in line]
        total = sum((b - a).length for a, b in zip(points, points[1:]))
        if total <= 0:
            continue
        w = (rv3d.perspective_matrix @ points[0].to_4d()).w
        size = pixels * 2 * abs(w) / (region.width * rv3d.window_matrix[0][0])
        size = min(size, total * 0.4)
        left = min(size * 1.6, total * 0.5)
        for a, b in zip(points, points[1:]):
            step = (b - a).length
            if left <= step and step > 0:
                along = (b - a) / step
                tip = a + along * left
                side = along.cross(view)
                if side.length > 1e-6:
                    side.normalize()
                    for s in (side, -side):
                        out += (tuple(tip), tuple(tip - along * size + s * size * 0.6))
                break
            left -= step
    return out


def _draw():
    from . import line_pairs

    scene = bpy.context.scene
    props = getattr(scene, "stitcher", None)
    if props is None or not props.show_overlays:
        return
    if props.show_seams and len(scene.sew_pairs):
        visible = visible_objects(scene)
        key = (version(), scene.name, len(scene.sew_pairs), visible)
        if _cache["key"] != key:
            _cache["threads"] = _build_threads(scene, visible)
            _cache["key"] = key
        for color, (coords, starts) in _cache["threads"]:
            draw_lines(coords, (*color, 0.6 * props.overlay_opacity), 1.0)
            draw_lines(_notches(starts, 9), (*color, props.overlay_opacity), props.line_width)
    for name, color, width in (
        ("plain", HOVER, 1.2), ("hover", HOVER, 2.0), ("side_a", NEON, 2.2), ("side_b", SECOND, 2.2),
    ):
        for polyline in live[name]:
            draw_lines(line_pairs(polyline), color, props.line_width * width)
        if name != "plain":
            draw_lines(_notches(live[name], 13), color, props.line_width * 1.3)
    draw_points(live["points"], (1.0, 1.0, 1.0, 1.0), props.line_width * 3.5)
    draw_points(live["guide"], GUIDE, props.line_width * 4.5)


def _draw_label():
    """Length beside the cursor: (text, is_warning, x, y) in region pixels."""
    if not live["label"]:
        return
    import blf

    text, warn, x, y, region = live["label"][0]
    if bpy.context.region.as_pointer() != region:
        return
    blf.size(0, 15 * bpy.context.preferences.system.ui_scale)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0, 0, 0, 0.9)
    blf.color(0, *(WARN if warn else (0.55, 0.8, 1.0, 1.0)))
    blf.position(0, x + 18, y + 14, 0)
    blf.draw(0, text)
    blf.disable(0, blf.SHADOW)


def register_draw_handler():
    if not _handles and not bpy.app.background:
        add = bpy.types.SpaceView3D.draw_handler_add
        _handles.append(add(_draw, (), "WINDOW", "POST_VIEW"))
        _handles.append(add(_draw_label, (), "WINDOW", "POST_PIXEL"))


def unregister_draw_handler():
    clear_live()
    _cache["key"], _cache["threads"] = None, []
    while _handles:
        bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), "WINDOW")
