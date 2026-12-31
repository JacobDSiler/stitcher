"""Draws the 2D pattern window: cloth, outlines, sewing, names."""

import bpy
import numpy as np

from .. import drape, flat, mirror, sides
from . import PLAIN_COLOR, SEAM_COLORS, paired_segments, version, wanted
from . import sew_indicators, sides_view
from .sew_indicators import GUIDE, HOVER, NEON, SECOND

SELECTED = (1.0, 0.85, 0.2)
OUTLINE = (0.08, 0.09, 0.11, 1.0)

_handles = []
_cloth = {}  # object name -> _Cloth
_seams = {"key": None, "lines": [], "shapes": {}}
_highlight = {"key": None, "batch": None}
_shaders = {}
tool = {}  # what Edit Pattern, or a drawing tool, is showing
owner = [None]  # the tool started last; an earlier one stops when it sees that
BAD = (1.0, 0.25, 0.2, 1.0)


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


class _Cloth:
    """Batches of one garment, made anew only for patterns that change shape."""

    def __init__(self, obj, garment):
        from ..fabrics import UV_NAME

        me = obj.data
        self.garment = garment
        self.fabric = None
        if UV_NAME in me.uv_layers:
            fabric = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers[UV_NAME].data.foreach_get("uv", fabric)
            self.fabric = fabric.reshape(-1, 2)
        slots = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("material_index", slots)
        face_of = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get("polygon_index", face_of)
        order = np.argsort(garment.tri_owner, kind="stable")
        starts = np.searchsorted(garment.tri_owner[order], np.arange(garment.count + 1))
        self.rows = [order[starts[p]:starts[p + 1]] for p in range(garment.count)]
        looks = {}
        self.looks = {}
        for p, mine in enumerate(self.rows):
            if len(mine):
                slot = int(slots[face_of[mine[0]]])
                if slot not in looks:
                    looks[slot] = _look(me.materials[slot] if slot < len(me.materials) else None)
                self.looks[p] = looks[slot]
        edges = garment.outline_edges()
        owner = garment.owner[edges[:, 0]]
        self.edges = {p: edges[owner == p].reshape(-1) for p in np.unique(owner).tolist()}
        self.shapes = np.full(garment.count, -1)
        self.parts, self.borders = {}, {}
        self.wrong = set()  # patterns that lie with their wrong side up

    def update(self):
        g = self.garment
        if g.print is not None:
            self.fabric = g.print.astype(np.float32)
        for p in np.nonzero(self.shapes != g.shape)[0].tolist():
            if p in self.looks:
                self._build(p)
            self.shapes[p] = g.shape[p]

    def _build(self, p):
        import gpu
        from gpu_extras.batch import batch_for_shader

        g, mine = self.garment, self.rows[p]
        image, place, tint = self.looks[p]
        pos = g.local[g.tris[mine].reshape(-1)].astype(np.float32)
        a, b = pos[1::3] - pos[::3], pos[2::3] - pos[::3]
        (self.wrong.add if (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() < 0 else self.wrong.discard)(p)
        if image is not None and self.fabric is not None and image.size[0]:
            uv = self.fabric[g.tri_corner[mine].reshape(-1)].astype(np.float64)
            if place is not None:
                a = place.inputs["Rotation"].default_value[2]
                turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                uv = (uv - np.array(place.inputs["Location"].default_value[:2])) @ turn.T
                uv = uv / np.array(place.inputs["Scale"].default_value[:2])
            uv -= np.floor(uv.min(0))
            batch = batch_for_shader(_cloth_shader(), "TRIS", {"pos": pos, "uv": uv.astype(np.float32)})
            self.parts[p] = batch, image.name, tint
        else:
            batch = batch_for_shader(gpu.shader.from_builtin("UNIFORM_COLOR"), "TRIS", {"pos": pos})
            self.parts[p] = batch, None, tint
        if p in self.edges:
            pts = g.local[self.edges[p]]
            self.borders[p] = batch_for_shader(
                gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR"), "LINES",
                {"pos": np.c_[pts, np.zeros(len(pts))].astype(np.float32)})


def _find_seams(scene, garments):
    """Colored sewing, per garment and pattern:
    {(name, pattern, color, width): [(places, sewn)]}."""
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
            if len(run) > 1:
                key = (seg.object_name, int(g.owner[run[0]]), color, 1.0 if sewn else 0.45)
                groups.setdefault(key, []).append((run, sewn))
    return groups


def _build_seams(garments):
    """[(name, pattern, color, width, batch)], keeping what has not changed."""
    import gpu
    from gpu_extras.batch import batch_for_shader

    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    out = []
    for key, runs in _seams["runs"].items():
        g = garments[key[0]]
        shape = int(g.shape[key[1]])
        kept = _seams["shapes"].get(key)
        if kept is None or kept[0] != shape:
            parts = []
            for run, sewn in runs:
                pts = g.local[run]
                parts.append(np.stack([pts[:-1], pts[1:]], 1).reshape(-1, 2))
                if sewn:
                    parts.append(_notch(pts))
            pts = np.concatenate(parts)
            kept = shape, batch_for_shader(shader, "LINES", {"pos": np.c_[pts, np.zeros(len(pts))].astype(np.float32)})
            _seams["shapes"][key] = kept
        out.append((*key, kept[1]))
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
        if name not in _cloth or _cloth[name].garment is not g:
            _cloth[name] = _Cloth(scene.objects[name], g)
        _cloth[name].update()
        turn, shift = g.matrices()
        places[name] = [_matrix(turn[p], shift[p]) for p in range(g.count)]
        known = sides.known(scene.objects.get(name)) if props.show_sides else []
        for p, (batch, image, tint) in sorted(_cloth[name].parts.items()):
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
                if props.show_sides and (p in known or p in _cloth[name].wrong):
                    batch.draw(sides_view.use(2, sides_view.ALARM if p in known else sides_view.INSIDE))
                line.bind()
                line.uniform_float("viewportSize", size)
                line.uniform_float("lineWidth", 4.0 if chosen else 1.6)
                line.uniform_float("color", (*SELECTED, 1.0) if chosen else OUTLINE)
                if p in _cloth[name].borders:
                    _cloth[name].borders[p].draw(line)
    if props.show_overlays and props.show_seams:
        key = (version(), scene.name, tuple(id(g) for g in garments.values()))
        if _seams["key"] != key:
            _seams["runs"], _seams["shapes"], _seams["key"] = _find_seams(scene, garments), {}, key
        for name, p, color, width, batch in _build_seams(garments):
            with gpu.matrix.push_pop():
                gpu.matrix.multiply_matrix(places[name][p])
                line.bind()
                line.uniform_float("viewportSize", size)
                line.uniform_float("lineWidth", props.line_width * width)
                line.uniform_float("color", (*color, props.overlay_opacity))
                batch.draw(line)
    _draw_mirrors(scene, garments)
    _draw_tool(props)
    _draw_live(props)
    gpu.state.blend_set("NONE")


def _draw_mirrors(scene, garments):
    """A dashed line where the two halves of a pattern are linked, as on paper patterns."""
    import gpu
    from gpu_extras.batch import batch_for_shader

    lines = []
    for name, g in garments.items():
        obj = scene.objects.get(name)
        for k in mirror.links_of(obj) if obj is not None and mirror.LINKS in obj else ():
            if k.a != k.b or k.a >= g.count or not g.used[k.a]:
                continue
            normal = mirror.normal_of(k.turn)
            along = np.array([-normal[1], normal[0]])
            foot = normal * float(k.shift @ normal) / 2 - g.centre[k.a]
            mine = g.local[g.owner == k.a]
            near = mine[np.abs((mine - foot) @ normal) < 0.03]
            at = (near if len(near) else mine) @ along
            low, high = at.min() - 0.012, at.max() + 0.012
            base = foot - along * (foot @ along)
            cuts = np.arange(low, high, 0.012)
            ends = np.stack([cuts, np.minimum(cuts + 0.007, high)], 1).reshape(-1, 1)
            turn, shift = g.matrices()
            lines.append((base + ends * along) @ turn[k.a].T + shift[k.a])
    if not lines:
        return
    pts = np.concatenate(lines)
    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    line.bind()
    line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
    line.uniform_float("lineWidth", 2.0)
    line.uniform_float("color", (*SECOND[:3], 1.0))
    batch_for_shader(line, "LINES", {"pos": np.c_[pts, np.zeros(len(pts))].astype(np.float32)}).draw(line)


def _draw_tool(props):
    """Points and edges of Edit Pattern."""
    if not tool:
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    def spots(items):
        pts = [g.on_sheet(places) for g, places in items if len(places)]
        pts = np.concatenate(pts) if pts else np.zeros((0, 2))
        return np.c_[pts, np.zeros(len(pts))].astype(np.float32)

    line = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    for g, places in tool.get("edges", ()):
        pts = spots([(g, places)])
        line.bind()
        line.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        line.uniform_float("lineWidth", props.line_width * 2.2)
        line.uniform_float("color", BAD if tool.get("bad") else HOVER)
        batch_for_shader(line, "LINES", {"pos": np.stack([pts[:-1], pts[1:]], 1).reshape(-1, 3)}).draw(line)
    plain = gpu.shader.from_builtin("UNIFORM_COLOR")
    for items, color, size in (
        (tool.get("points", ()), (0.05, 0.05, 0.06, 1), 5.5), (tool.get("points", ()), (1, 1, 1, 1), 3.7),
        (tool.get("bright", ()), BAD if tool.get("bad") else HOVER, 5.5),
    ):
        pts = spots(items)
        if len(pts):
            plain.bind()
            plain.uniform_float("color", color)
            gpu.state.point_size_set(props.line_width * size)
            batch_for_shader(plain, "POINTS", {"pos": pts}).draw(plain)
    if tool.get("new"):  # where a click would put a point
        g, (a, b, share) = tool["new"]
        ends = spots([(g, np.array([a, b]))])
        plain.bind()
        plain.uniform_float("color", HOVER)
        gpu.state.point_size_set(props.line_width * 5.5)
        batch_for_shader(plain, "POINTS", {"pos": ends[:1] * (1 - share) + ends[1:] * share}).draw(plain)
    gpu.state.point_size_set(1.0)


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
    if not garments and not tool:
        blf.color(0, 1, 1, 1, 0.7)
        text = "Press H to draw a pattern, S for a rectangle, E for an ellipse. Or import a garment"
        blf.position(0, (region.width - blf.dimensions(0, text)[0]) / 2, region.height / 2, 0)
        blf.draw(0, text)
    blf.disable(0, blf.SHADOW)


def _draw_chosen():
    """In the 3D view: the patterns picked on the sheet, or here."""
    if not flat.selected or not wanted(bpy.context) or bpy.app.is_job_running("OBJECT_BAKE"):
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    scene = bpy.context.scene
    garments = flat.sheet(scene)
    key = (frozenset(flat.selected), version(), tuple(id(g) for g in garments.values()),
           tuple(sides_view.stamp(n) for n in sorted({n for n, _p in flat.selected} - set(garments))))
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    if _highlight["key"] != key:
        batches = []
        for name in {n for n, _p in flat.selected}:
            g, obj = garments.get(name), scene.objects.get(name)
            if obj is None:
                continue
            me = obj.data
            mine = [p for n, p in flat.selected if n == name]
            if g is not None and not np.isin(g.tri_owner, mine).any():  # gone, after an undo
                continue
            if g is None:  # a retopo
                found = sides_view.triangles(obj, bpy.context.view_layer.depsgraph)
                if found is None:
                    continue
                pos = found[0][found[1][np.isin(found[2], mine)]]
            else:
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
        if obj is None or name in drape.running:  # it is moving away from under it
            continue
        with gpu.matrix.push_pop():
            gpu.matrix.multiply_matrix(obj.matrix_world)
            shader.bind()
            shader.uniform_float("color", (*SELECTED, 0.12 if tool else 0.35))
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
