"""Draws the 2D pattern window: cloth, outlines, sewing, names."""

import bpy
import numpy as np

from .. import flat
from . import PLAIN_COLOR, SEAM_COLORS, paired_segments, version
from . import sew_indicators
from .sew_indicators import GUIDE, HOVER, NEON, SECOND

SELECTED = (1.0, 0.85, 0.2)
OUTLINE = (0.08, 0.09, 0.11, 1.0)

_handles = []
_cloth = {}  # object name -> (garment, [(pattern, batch, texture, color)], outline batches)
_seams = {"key": None, "lines": []}
_highlight = {"key": None, "batch": None}
_shaders = {}


def _cloth_shader():
    """Repeats a texture at any scale, without a visible line at each repeat."""
    import gpu

    if "cloth" not in _shaders:
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("VEC4", "tint")
        info.sampler(0, "FLOAT_2D", "image")
        info.vertex_in(0, "VEC2", "pos")
        info.vertex_in(1, "VEC2", "uv")
        face = gpu.types.GPUStageInterfaceInfo("stitcher_cloth")
        face.smooth("VEC2", "place")
        info.vertex_out(face)
        info.fragment_out(0, "VEC4", "color")
        info.vertex_source(
            "void main(){ place = uv; gl_Position = ModelViewProjectionMatrix * vec4(pos, 0.0, 1.0); }")
        info.fragment_source(
            "void main(){ vec4 c = textureGrad(image, fract(place), dFdx(place), dFdy(place));"
            " color = vec4(mix(vec3(0.07), c.rgb * tint.rgb, c.a), tint.a); }")  # linear, as the window expects
        _shaders["cloth"] = gpu.shader.create_from_info(info)
    return _shaders["cloth"]


def _to_screen(rgb):
    return tuple(max(c, 0.0) ** (1 / 2.2) for c in rgb)


def _look(material):
    """(image or None, its mapping node, tint) of a fabric. The tint is for the
    screen, or linear when there is an image."""
    if material is None:
        return None, None, (0.75, 0.75, 0.78)
    if material.use_nodes:
        for node in material.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.label == "Color" and node.image:
                place = node.inputs["Vector"].links[0].from_node if node.inputs["Vector"].is_linked else None
                tint = tuple(material.diffuse_color[:3])
                return node.image, place if place and place.type == "MAPPING" else None, tint
    return None, None, _to_screen(material.diffuse_color[:3])


def _build_cloth(obj, garment):
    import gpu
    from gpu_extras.batch import batch_for_shader

    from ..fabrics import UV_NAME

    me = obj.data
    plain = gpu.shader.from_builtin("UNIFORM_COLOR")
    fabric = None
    if UV_NAME in me.uv_layers:
        fabric = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[UV_NAME].data.foreach_get("uv", fabric)
        fabric = fabric.reshape(-1, 2)
    slots = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", slots)
    face_of = np.empty(len(me.loop_triangles), np.int32)
    me.loop_triangles.foreach_get("polygon_index", face_of)
    looks = {}
    parts = []
    order = np.argsort(garment.tri_owner, kind="stable")
    starts = np.searchsorted(garment.tri_owner[order], np.arange(garment.count + 1))
    for p in range(garment.count):
        mine = order[starts[p]:starts[p + 1]]
        if not len(mine):
            continue
        slot = int(slots[face_of[mine[0]]])
        if slot not in looks:
            looks[slot] = _look(me.materials[slot] if slot < len(me.materials) else None)
        image, place, tint = looks[slot]
        pos = garment.local[garment.tris[mine].reshape(-1)].astype(np.float32)
        if image is not None and fabric is not None and image.size[0]:
            uv = fabric[garment.tri_corner[mine].reshape(-1)].astype(np.float64)
            if place is not None:
                a = place.inputs["Rotation"].default_value[2]
                turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                uv = (uv - np.array(place.inputs["Location"].default_value[:2])) @ turn.T
                uv = uv / np.array(place.inputs["Scale"].default_value[:2])
            uv -= np.floor(uv.min(0))
            shader = _cloth_shader()
            batch = batch_for_shader(shader, "TRIS", {"pos": pos, "uv": uv.astype(np.float32)})
            parts.append((p, batch, image.name, tint))
        else:
            parts.append((p, batch_for_shader(plain, "TRIS", {"pos": pos}), None, tint))
    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    edges = garment.outline_edges()
    owner = garment.owner[edges[:, 0]]
    borders = {}
    for p in np.unique(owner).tolist():
        pts = garment.local[edges[owner == p].reshape(-1)]
        borders[p] = batch_for_shader(line, "LINES", {"pos": np.c_[pts, np.zeros(len(pts))].astype(np.float32)})
    return garment, parts, borders


def _build_seams(scene, garments):
    """Colored sewing, per garment and pattern: [(name, pattern, color, width, batch)]."""
    import gpu
    from gpu_extras.batch import batch_for_shader

    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    paired = paired_segments(scene)
    joined = {r.segment_id for p in scene.sew_pairs if p.is_sewn for r in p.group_a}
    twins = {r.segment_id for p in scene.sew_pairs if p.is_sewn for r in p.group_b}
    groups = {}
    for seg in scene.stitcher.seam_segments:
        g = garments.get(seg.object_name)
        if g is None or seg.segment_id in twins:
            continue  # a joined seam is one line in 3D: its first side draws both
        sewn = seg.segment_id in paired
        color = SEAM_COLORS[seg.color_index % len(SEAM_COLORS)] if sewn else PLAIN_COLOR
        vertices = [v.vertex_index for v in seg.vertices]
        for run in g.runs(vertices) if seg.segment_id in joined else [g.run(vertices)]:
            run = run[run >= 0]
            if len(run) < 2:
                continue
            pts = g.local[run]
            key = (seg.object_name, int(g.owner[run[0]]), color, 1.0 if sewn else 0.45)
            groups.setdefault(key, []).append(np.stack([pts[:-1], pts[1:]], 1).reshape(-1, 2))
            if sewn:
                groups[key].append(_notch(pts))
    out = []
    for (name, p, color, width), parts in groups.items():
        pts = np.concatenate(parts)
        batch = batch_for_shader(shader, "LINES", {"pos": np.c_[pts, np.zeros(len(pts))].astype(np.float32)})
        out.append((name, p, color, width, batch))
    return out


def _notch(pts, size=0.008):
    """A small tick across the line near its start, as MD draws them."""
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = step.sum()
    if total <= 0:
        return np.zeros((0, 2))
    left = min(0.12 * total, 0.03)
    i = int(np.searchsorted(np.cumsum(step), left))
    i = min(i, len(step) - 1)
    along = (pts[i + 1] - pts[i]) / max(step[i], 1e-9)
    at = pts[i] + along * (left - (np.cumsum(step)[i] - step[i]))
    across = np.array([-along[1], along[0]]) * min(size, 0.2 * total)
    return np.stack([at - across, at + across])


def _matrix(turn, shift):
    from mathutils import Matrix

    return Matrix((
        (turn[0, 0], turn[0, 1], 0, shift[0]), (turn[1, 0], turn[1, 1], 0, shift[1]), (0, 0, 1, 0), (0, 0, 0, 1),
    ))


def _draw_sheet():
    if not flat.is_window(bpy.context.area) or bpy.context.mode != "OBJECT":
        return
    import gpu

    scene = bpy.context.scene
    props = scene.stitcher
    garments = flat.sheet(scene)
    for name in [n for n in _cloth if n not in garments]:
        del _cloth[name]
    gpu.state.blend_set("ALPHA")
    plain = gpu.shader.from_builtin("UNIFORM_COLOR")
    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    size = gpu.state.viewport_get()[2:]
    places = {}
    for name, g in garments.items():
        if name not in _cloth or _cloth[name][0] is not g:
            _cloth[name] = _build_cloth(scene.objects[name], g)
        turn, shift = g.matrices()
        places[name] = [_matrix(turn[p], shift[p]) for p in range(g.count)]
        for p, batch, image, tint in _cloth[name][1]:
            chosen = (name, p) in flat.selected
            if p in g.hidden and not chosen:
                continue
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(places[name][p])
                texture = bpy.data.images.get(image) if image else None
                if texture is not None:
                    shader = _cloth_shader()
                    shader.bind()
                    shader.uniform_float("ModelViewProjectionMatrix",
                                         gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
                    shader.uniform_float("tint", (*tint, 1.0))
                    shader.uniform_sampler("image", gpu.texture.from_image(texture))
                    batch.draw(shader)
                else:
                    plain.bind()
                    plain.uniform_float("color", (*tint, 1.0))
                    batch.draw(plain)
                line.bind()
                line.uniform_float("viewportSize", size)
                line.uniform_float("lineWidth", 4.0 if chosen else 1.6)
                line.uniform_float("color", (*SELECTED, 1.0) if chosen else OUTLINE)
                if p in _cloth[name][2]:
                    _cloth[name][2][p].draw(line)
    if props.show_overlays and props.show_seams:
        key = (version(), scene.name, tuple(id(g) for g in garments.values()))
        if _seams["key"] != key:
            _seams["lines"], _seams["key"] = _build_seams(scene, garments), key
        for name, p, color, width, batch in _seams["lines"]:
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(places[name][p])
                line.bind()
                line.uniform_float("viewportSize", size)
                line.uniform_float("lineWidth", props.line_width * width)
                line.uniform_float("color", (*color, props.overlay_opacity))
                batch.draw(line)
    _draw_live(props)
    gpu.state.blend_set("NONE")


def _draw_live(props):
    """What the running tool is showing, on the sheet."""
    import gpu
    from gpu_extras.batch import batch_for_shader

    live = sew_indicators.live
    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    for name, color, width in (
        ("plain", HOVER, 1.2), ("hover", HOVER, 2.0), ("side_a", NEON, 2.2), ("side_b", SECOND, 2.2),
    ):
        for polyline in live[name]:
            pts = getattr(polyline, "flat", None)
            if pts is None or len(pts) < 2:
                continue
            pts = np.asarray(pts, dtype=np.float64)
            pts = pts[np.isfinite(pts).all(1)]
            if len(pts) < 2:
                continue
            pairs = np.stack([pts[:-1], pts[1:]], 1).reshape(-1, 3).astype(np.float32)
            shader.bind()
            shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
            shader.uniform_float("lineWidth", props.line_width * width)
            shader.uniform_float("color", color)
            batch_for_shader(shader, "LINES", {"pos": pairs}).draw(shader)
    point = gpu.shader.from_builtin("UNIFORM_COLOR")
    for name, color, width in (("points", (1, 1, 1, 1), 3.5), ("guide", GUIDE, 4.5)):
        spots = [p.flat for p in live[name] if getattr(p, "flat", None) is not None]
        spots = [tuple(map(float, s)) for s in spots if np.isfinite(s).all()]
        if spots:
            point.bind()
            point.uniform_float("color", color)
            gpu.state.point_size_set(props.line_width * width)
            batch_for_shader(point, "POINTS", {"pos": spots}).draw(point)
            gpu.state.point_size_set(1.0)


def _draw_names():
    """Pattern names, where there is room for them."""
    area = bpy.context.area
    if not flat.is_window(area) or bpy.context.mode != "OBJECT":
        return
    import blf

    region = bpy.context.region
    scale = bpy.context.preferences.system.ui_scale
    garments = flat.sheet()
    blf.size(0, 12 * scale)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0, 0, 0, 0.9)
    drawn = []  # where names already are: stacked patterns would write over each other
    for name, g in garments.items():
        _turn, shift = g.matrices()
        for p in sorted(np.nonzero(g.used)[0].tolist(), key=lambda p: (name, p) not in flat.selected):
            x0, y0 = region.view2d.view_to_region(*shift[p], clip=False)
            x1, _y = region.view2d.view_to_region(shift[p][0] + (g.high[p] - g.low[p])[0] / g.unit, shift[p][1], clip=False)
            chosen = (name, p) in flat.selected
            width, height = blf.dimensions(0, g.names[p])
            if not chosen and (width > x1 - x0 or p in g.hidden):
                continue
            if not chosen and any(abs(x0 - x) < (width + w) / 2 and abs(y0 - y) < 1.3 * height for x, y, w in drawn):
                continue
            drawn.append((x0, y0, width))
            blf.color(0, *((*SELECTED, 1.0) if chosen else (1, 1, 1, 0.85)))
            blf.position(0, x0 - width / 2, y0 - height / 2, 0)
            blf.draw(0, g.names[p])
    if not garments:
        blf.color(0, 1, 1, 1, 0.7)
        text = "Import or select a garment to see its patterns here"
        blf.position(0, (region.width - blf.dimensions(0, text)[0]) / 2, region.height / 2, 0)
        blf.draw(0, text)
    blf.disable(0, blf.SHADOW)


def _draw_chosen():
    """In the 3D view: the patterns picked on the sheet, or here."""
    if not flat.selected:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    scene = bpy.context.scene
    garments = flat.sheet(scene)
    key = (frozenset(flat.selected), tuple(id(g) for g in garments.values()))
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    if _highlight["key"] != key:
        batches = []
        for name in {n for n, _p in flat.selected}:
            g, obj = garments.get(name), scene.objects.get(name)
            if g is None or obj is None:
                continue
            me = obj.data
            mine = [p for n, p in flat.selected if n == name]
            tri = g.place_of[g.tris[np.isin(g.tri_owner, mine)]]
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            pos = co.reshape(-1, 3)[tri]
            across = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
            across *= 0.001 / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
            # A millimetre off the cloth on both sides, or the two would flicker
            pos = np.concatenate([pos + across[:, None], pos - across[:, None]]).reshape(-1, 3)
            batches.append((name, batch_for_shader(shader, "TRIS", {"pos": pos.astype(np.float32)})))
        _highlight["key"], _highlight["batch"] = key, batches
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("LESS_EQUAL")
    for name, batch in _highlight["batch"]:
        obj = scene.objects.get(name)
        if obj is None:
            continue
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(obj.matrix_world)
            shader.bind()
            shader.uniform_float("color", (*SELECTED, 0.35))
            batch.draw(shader)
    gpu.state.depth_test_set("NONE")
    gpu.state.blend_set("NONE")


def register_draw_handler():
    if _handles or bpy.app.background:
        return
    sheet, view = bpy.types.SpaceImageEditor, bpy.types.SpaceView3D
    for space, function, when in (
        (sheet, _draw_sheet, "POST_VIEW"), (sheet, _draw_names, "POST_PIXEL"),
        (sheet, sew_indicators._draw_label, "POST_PIXEL"), (view, _draw_chosen, "POST_VIEW"),
    ):
        _handles.append((space, space.draw_handler_add(function, (), "WINDOW", when)))


def unregister_draw_handler():
    while _handles:
        space, handle = _handles.pop()
        space.draw_handler_remove(handle, "WINDOW")
    _cloth.clear()
    _shaders.clear()
    _seams["key"], _highlight["key"] = None, None
    flat.forget()
