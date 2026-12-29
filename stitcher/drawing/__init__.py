"""Viewport overlays: pattern outlines, segments, segment points."""

import bpy

BOUNDARY_COLORS = [
    (0.45, 0.62, 0.78), (0.62, 0.55, 0.78), (0.50, 0.70, 0.60), (0.75, 0.62, 0.48),
]

SEAM_COLORS = [
    (0.95, 0.26, 0.21), (0.13, 0.59, 0.95), (0.30, 0.78, 0.31), (1.00, 0.76, 0.03),
    (0.80, 0.30, 0.90), (0.00, 0.80, 0.83), (1.00, 0.50, 0.10), (0.96, 0.45, 0.70),
    (0.60, 0.80, 0.20), (0.45, 0.45, 1.00),
]
_SEAM_NAMES = [
    "Red", "Blue", "Green", "Yellow", "Purple", "Cyan", "Orange", "Pink", "Lime", "Indigo",
]

PLAIN_COLOR = (0.82, 0.86, 0.90)

_handle = None
_version = 0
_built_version = -1
_batches = {"lines": [], "points": []}


def _seam_color_name(index):
    return _SEAM_NAMES[index % len(_SEAM_NAMES)]


def paired_segments(scene):
    return {r.segment_id for p in scene.sew_pairs for g in (p.group_a, p.group_b) for r in g}


def visible_objects(scene):
    """Names of garments on screen. Hidden ones are not drawn or picked."""
    from .. import drape

    layer = bpy.context.view_layer
    names = set()
    for bounds in scene.stitcher.object_boundaries:
        obj = scene.objects.get(bounds.object_name)
        if obj is not None and obj.name not in drape.running and obj.visible_get(view_layer=layer):
            names.add(obj.name)
    return frozenset(names)


def version():
    """Changes whenever stored segments or outlines change."""
    return _version


def tag_dirty():
    global _version
    _version += 1
    redraw()


_status = {"text": None}


def set_status(context, text):
    """Show a tool's hint in the status bar (None: Blender's own)."""
    _status["text"] = text
    context.workspace.status_text_set(text)


def refresh_status():
    """Redraw the status bar and panels, keeping any hint that is showing."""
    workspace = bpy.context.workspace
    if workspace is not None:
        workspace.status_text_set(_status["text"])
    redraw()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                for region in area.regions:
                    region.tag_redraw()


def wanted(context):
    """Both Stitcher's own switch and Blender's overlay button are on."""
    props = getattr(context.scene, "stitcher", None)
    space = context.space_data
    return props is not None and props.show_overlays and (
        space is None or space.type != "VIEW_3D" or space.overlay.show_overlays)


def redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type in {"VIEW_3D", "IMAGE_EDITOR"}:
                area.tag_redraw()


@bpy.app.handlers.persistent
def _on_history(*_args):
    from .. import flat

    flat.forget()
    tag_dirty()


def line_pairs(points, closed=False):
    out = []
    for a, b in zip(points, points[1:]):
        out += (a, b)
    if closed and len(points) > 2:
        out += (points[-1], points[0])
    return out


def draw_lines(coords, color, width):
    """Lines seen through cloth are faint, lines in front are solid."""
    import gpu
    from gpu_extras.batch import batch_for_shader

    if not coords:
        return
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    _draw_line_batch(shader, batch_for_shader(shader, "LINES", {"pos": coords}), color, width)


def _draw_line_batch(shader, batch, color, width):
    import gpu

    shader.bind()
    shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    shader.uniform_float("lineWidth", width)
    gpu.state.blend_set("ALPHA")
    for depth, alpha in (("NONE", color[3] * 0.3), ("LESS_EQUAL", color[3])):
        gpu.state.depth_test_set(depth)
        shader.uniform_float("color", (*color[:3], alpha))
        batch.draw(shader)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def draw_points(coords, color, size):
    import gpu
    from gpu_extras.batch import batch_for_shader

    if not coords:
        return
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(shader, "POINTS", {"pos": coords})
    shader.bind()
    shader.uniform_float("color", color)
    gpu.state.blend_set("ALPHA")
    gpu.state.point_size_set(size)
    batch.draw(shader)
    gpu.state.point_size_set(1.0)
    gpu.state.blend_set("NONE")


def _rebuild(props, visible):
    import gpu
    from gpu_extras.batch import batch_for_shader

    lines = {}
    if props.show_boundaries:
        k = 0
        for bounds in props.object_boundaries:
            if bounds.object_name not in visible:
                continue
            for loop in bounds.loops:
                color = BOUNDARY_COLORS[k % len(BOUNDARY_COLORS)]
                k += 1
                points = [tuple(v.world_co) for v in loop.vertices if v.vertex_index >= 0]
                lines.setdefault((color, 0.5), []).extend(line_pairs(points, loop.is_closed))
    if props.show_seams:
        # As in MD: only sewn-together segments are coloured.
        paired = paired_segments(bpy.context.scene)
        for seg in props.seam_segments:
            if seg.object_name not in visible:
                continue
            sewn = seg.segment_id in paired
            color = SEAM_COLORS[seg.color_index % len(SEAM_COLORS)] if sewn else PLAIN_COLOR
            points = [tuple(v.world_co) for v in seg.vertices if v.vertex_index >= 0]
            lines.setdefault((color, 1.0 if sewn else 0.6), []).extend(line_pairs(points))
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    _batches["lines"] = [
        (batch_for_shader(shader, "LINES", {"pos": coords}), color, scale)
        for (color, scale), coords in lines.items() if coords
    ]
    _batches["points"] = (
        [tuple(p.world_co) for p in props.seam_points if p.object_name in visible]
        if props.show_seam_points else []
    )


def _draw():
    global _built_version
    props = getattr(bpy.context.scene, "stitcher", None)
    if not wanted(bpy.context) or not props.has_detection_data:
        return
    visible = visible_objects(bpy.context.scene)
    key = (_version, bpy.context.scene.name, visible)
    if _built_version != key:
        _rebuild(props, visible)
        _built_version = key
    import gpu

    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    for batch, color, scale in _batches["lines"]:
        _draw_line_batch(shader, batch, (*color, props.overlay_opacity), props.line_width * scale)
    draw_points(_batches["points"], (1.0, 1.0, 1.0, props.overlay_opacity), props.line_width * 2.2)


_HISTORY = ("undo_post", "redo_post", "load_post")


def register_draw_handler():
    global _handle
    if _handle is None and not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")
    for name in _HISTORY:
        handlers = getattr(bpy.app.handlers, name)
        if _on_history not in handlers:
            handlers.append(_on_history)


def unregister_draw_handler():
    global _handle, _built_version
    for name in _HISTORY:
        handlers = getattr(bpy.app.handlers, name)
        if _on_history in handlers:
            handlers.remove(_on_history)
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    _batches["lines"], _batches["points"] = [], []
    _built_version = -1
