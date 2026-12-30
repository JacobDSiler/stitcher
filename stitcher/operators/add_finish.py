"""The Finish modifier: thickness, sewn edges and an inside for the thin garment.

``finish.build`` works out the finished mesh. It is kept as a hidden template, and a
small node group puts its points on the garment as that stands: with an armature, a
shape key or a simulation before it, the finish follows. Changing a setting builds a
new template.
"""

import json
import math
import time
import zlib

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)

from .. import drawing, finish, sides
from ..reg import safe_register_classes, safe_unregister_classes

MODIFIER = "Finish"
GROUP = "Stitcher Finish"
VERSION = 2
TINY = 0.03  # metres: a gap between stitches, not an opening to hem
SHOW_FOR = 3.0  # seconds that a picked opening is shown
OPENING = "stitcher_opening"  # edge attribute: number of its opening, from 1
BACK = "stitcher_back"  # face attribute: sewn on turned over
INNER_UV = "stitcher_inner_uv"  # corner attribute: the inside's own UVs

EDGES = [
    ("RAW", "Raw Cut", "Cut straight through. Cheapest", "", finish.RAW),
    ("SOFT", "Soft Edge", "Rounded, like felt, leather or a bagged-out lining", "", finish.SOFT),
    ("HEM", "Turned Hem", "The cloth is turned to the inside and sewn down. Width is the depth of the hem", "",
     finish.HEM),
    ("ROLLED", "Rolled Hem", "Rolled into a thin cord, like a silk scarf. Width is the size of the roll", "",
     finish.ROLLED),
    ("BOUND", "Bound", "A tape folded round the edge. Width is how far the tape reaches in", "", finish.BOUND),
    ("PIPED", "Piped", "A cord along the edge. Width is the size of the cord", "", finish.PIPED),
]
KIND = {e[0]: e[4] for e in EDGES}
SIDED = {"HEM", "ROLLED"}
TITLE = {e[0]: e[1] for e in EDGES}
WIDTH = {"RAW": 0, "SOFT": 0, "HEM": 20, "ROLLED": 3, "BOUND": 8, "PIPED": 4}  # mm


# ---------------------------------------------------------------------------
# reading the garment
# ---------------------------------------------------------------------------


def _get(items, name, count, width=1, kind=np.float32):
    out = np.zeros(count * width, kind)
    items.foreach_get(name, out)
    return out.reshape(count, width) if width > 1 else out


def unit(obj):
    """Metres per unit of the object's own space."""
    size = float(np.mean(np.abs(obj.matrix_world.to_scale()))) or 1.0
    return size * (bpy.context.scene.unit_settings.scale_length or 1.0)


def read(obj):
    me = obj.data
    patterns = np.zeros(len(me.polygons), np.int32)
    if "md_pattern" in me.attributes:
        me.attributes["md_pattern"].data.foreach_get("value", patterns)
    size = unit(obj)
    return finish.one_way(
        _get(me.vertices, "co", len(me.vertices), 3).astype(float) * size,
        _get(me.loops, "vertex_index", len(me.loops), kind=np.int32).astype(np.int64),
        _get(me.polygons, "loop_start", len(me.polygons), kind=np.int32).astype(np.int64),
        _get(me.polygons, "loop_total", len(me.polygons), kind=np.int32).astype(np.int64),
        _get(me.uv_layers.active.data, "uv", len(me.loops), 2).astype(float),
        np.maximum(patterns, 0).astype(np.int64))


def _signature(obj):
    me = obj.data
    layer = me.uv_layers.active
    uv = _get(layer.data, "uv", len(me.loops), 2) if layer is not None else np.zeros(0, np.float32)
    corner = _get(me.loops, "vertex_index", len(me.loops), kind=np.int32)
    return f"{len(me.vertices)}.{len(me.loops)}.{zlib.crc32(uv.tobytes())}.{zlib.crc32(corner.tobytes())}"


# ---------------------------------------------------------------------------
# openings
# ---------------------------------------------------------------------------


def _edge_of_corner(me, thin):
    return _get(me.loops, "edge_index", len(me.loops), kind=np.int32)[thin.loop]


def _stored(me):
    out = np.zeros(len(me.edges), np.int32)
    layer = me.attributes.get(OPENING)
    if layer is not None and layer.domain == "EDGE" and len(layer.data) == len(out):
        layer.data.foreach_get("value", out)
    return out


def _store(me, value):
    layer = me.attributes.get(OPENING)
    if layer is not None and layer.domain != "EDGE":
        me.attributes.remove(layer)
        layer = None
    if layer is None:
        layer = me.attributes.new(OPENING, "INT", "EDGE")
    layer.data.foreach_set("value", value.astype(np.int32))


def _where(thin, runs):
    """A name for each opening from where it is on the garment."""
    low, high = thin.co.min(0), thin.co.max(0)
    size = np.maximum(high - low, 1e-9)
    names, seen = [], {}
    for run, _long in runs:
        at = (thin.co[thin.corner[run]].mean(0) - low) / size
        name = "Bottom" if at[2] < 0.2 else "Top" if at[2] > 0.85 else ""
        if not name:
            aside = at[0] - 0.5
            name = "Left" if aside > 0.25 else "Right" if aside < -0.25 else "Front" if at[1] < 0.5 else "Back"
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name} {seen[name]}")
    return names


def find_openings(obj, thin=None):
    """List the garment's open edges. Openings that were there keep their finish."""
    me, settings = obj.data, obj.stitcher_finish
    thin = thin or read(obj)
    edge, was = _edge_of_corner(me, thin), _stored(me)
    old = [(o.finish, o.width, o.side) for o in settings.openings]
    runs = finish.openings(thin)
    now = np.zeros(len(me.edges), np.int32)
    settings["busy"] = True
    settings.openings.clear()
    for number, ((run, long), name) in enumerate(zip(runs, _where(thin, runs)), 1):
        ids = edge[run]
        now[ids] = number
        item = settings.openings.add()
        item.name, item.length = name, long
        votes = np.bincount(was[ids], minlength=len(old) + 1)
        best = int(votes[1:len(old) + 1].argmax()) if votes[1:len(old) + 1].any() else -1
        edge_kind = "RAW" if long < TINY else settings.edge
        item.finish, item.width, item.side = old[best] if best >= 0 else (edge_kind, WIDTH[edge_kind], "AUTO")
        item["was"] = item.finish
    settings.active = min(settings.active, max(len(runs) - 1, 0))
    settings["busy"] = False
    _store(me, now)
    return len(runs)


_folds = {}


def _detail(obj):
    """The garment a retopo was made from, in the same place and in metres."""
    source = bpy.data.objects.get(obj.get("stitcher_source", ""))
    if source is None or source.type != "MESH" or "md_pattern" not in source.data.attributes:
        return None
    me = source.data
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    tris = _get(me.loop_triangles, "vertices", count, 3, np.int32).astype(np.int64)
    face = _get(me.loop_triangles, "polygon_index", count, kind=np.int32)
    owner = _get(me.attributes["md_pattern"].data, "value", len(me.polygons), kind=np.int32)[face]
    m = np.array(obj.matrix_world.inverted() @ source.matrix_world)
    co = _get(me.vertices, "co", len(me.vertices), 3).astype(float) @ m[:3, :3].T + m[:3, 3]
    return co * unit(obj), tris, owner


def folded(obj, thin):
    """Faces that are folded back. Kept until the garment changes."""
    key = zlib.crc32(thin.co.tobytes()), zlib.crc32(thin.corner.tobytes()), zlib.crc32(thin.back.tobytes())
    if _folds.get("key") != key:
        _folds.update(key=key, faces=finish.folded_back(thin, _detail(obj)))
    return _folds["faces"]


def _styles(obj, thin):
    """(kind, width in metres) per corner. A kind is negative if it is turned to the
    right side of its cloth."""
    settings = obj.stitcher_finish
    number = _stored(obj.data)
    if (number[_edge_of_corner(obj.data, thin)[thin.free]] == 0).any() or number.max(initial=0) > len(settings.openings):
        find_openings(obj, thin)
        number = _stored(obj.data)
    kinds = np.array([KIND["RAW"]] + [KIND[o.finish] for o in settings.openings])
    widths = np.array([0.0] + [o.width * 0.001 for o in settings.openings])
    at = number[_edge_of_corner(obj.data, thin)]
    choice = np.array(["INSIDE"] + [o.side if o.finish in SIDED else "INSIDE" for o in settings.openings])[at]
    way = np.where(choice == "OUTSIDE", -1, 1)
    if (choice[thin.free] == "AUTO").any():
        way = np.where(choice == "AUTO", finish.sides_of(thin, finish.openings(thin), folded(obj, thin)), way)
    return kinds[at] * way, widths[at]


def look_of(obj):
    s = obj.stitcher_finish
    return finish.Look(thickness=s.thickness * 0.001, segments=s.segments, rows=s.rows, inside=s.inside,
                       band=s.band * 0.01, edge_uv=s.edge_uv, limit=s.limit)


# ---------------------------------------------------------------------------
# the node group
# ---------------------------------------------------------------------------


def node_group():
    group = bpy.data.node_groups.get(GROUP)
    if group is not None and group.get("stitcher_version") == VERSION:
        return group
    group = bpy.data.node_groups.new(GROUP, "GeometryNodeTree")
    group["stitcher_version"] = VERSION
    if hasattr(group, "is_modifier"):
        group.is_modifier = True
    face = group.interface

    def socket(name, kind, output=False, hidden=False, **values):
        s = face.new_socket(name, in_out="OUTPUT" if output else "INPUT", socket_type=kind)
        for key, value in values.items():
            setattr(s, key, value)
        if hidden and hasattr(s, "hide_in_modifier"):
            s.hide_in_modifier = True

    socket("Geometry", "NodeSocketGeometry", output=True)
    socket("Geometry", "NodeSocketGeometry")
    socket("Thickness (mm)", "NodeSocketFloat", default_value=2.0, min_value=0.05, max_value=50.0)
    socket("Offset", "NodeSocketFloat", default_value=0.0, min_value=-1.0, max_value=1.0,
           description="-1: the garment is the outside. 1: it is the inside. 0: it is in the middle")
    socket("Template", "NodeSocketObject", hidden=True)
    socket("Built For (mm)", "NodeSocketFloat", hidden=True, default_value=2.0)
    socket("Points", "NodeSocketInt", hidden=True)
    socket("Unit", "NodeSocketFloat", hidden=True, default_value=0.001)

    nodes, links = group.nodes, group.links
    column = [0]

    def node(kind, *inputs, **values):
        n = nodes.new(kind)
        for key, value in values.items():
            setattr(n, key, value)
        column[0] += 1
        n.location = (column[0] % 14 * 190 - 1300, 500 - column[0] // 14 * 260)
        sockets = [i for i in n.inputs if i.enabled]
        for target, value in zip(sockets, inputs):
            if isinstance(value, bpy.types.NodeSocket):
                links.new(value, target)
            elif value is not None:
                target.default_value = value
        return next(o for o in n.outputs if o.enabled)

    def attribute(name, kind):
        n = nodes.new("GeometryNodeInputNamedAttribute")
        n.data_type = kind
        n.inputs[0].default_value = name
        column[0] += 1
        n.location = (column[0] % 14 * 190 - 1300, 500 - column[0] // 14 * 260)
        return next(o for o in n.outputs if o.enabled)

    def math_(operation, a, b=None):
        return node("ShaderNodeMath", a, b, operation=operation)

    def vector(operation, a, b=None):
        n = nodes.new("ShaderNodeVectorMath")
        n.operation = operation
        column[0] += 1
        n.location = (column[0] % 14 * 190 - 1300, 500 - column[0] // 14 * 260)
        links.new(a, n.inputs[0])
        if b is not None:
            links.new(b, n.inputs["Scale"] if operation == "SCALE" else n.inputs[1])
        return n.outputs["Value"] if operation == "DOT_PRODUCT" else n.outputs["Vector"]

    enter = nodes.new("NodeGroupInput")
    enter.location = (-1700, 500)
    leave = nodes.new("NodeGroupOutput")
    leave.location = (1500, 500)
    thin, thickness, offset, template, built, points, size = [enter.outputs[k] for k in range(7)]

    # A pattern sewn on turned over has its normals the other way; here all need to agree
    turn = nodes.new("GeometryNodeFlipFaces")
    turn.location = (-1500, 700)
    links.new(thin, turn.inputs[0])
    links.new(attribute(BACK, "BOOLEAN"), turn.inputs[1])
    level = turn.outputs[0]

    def sample(field, index):
        n = nodes.new("GeometryNodeSampleIndex")
        n.data_type, n.domain = "FLOAT_VECTOR", "POINT"
        column[0] += 1
        n.location = (column[0] % 14 * 190 - 1300, 500 - column[0] // 14 * 260)
        links.new(level, n.inputs[0])
        links.new(field, next(i for i in n.inputs[1:] if i.enabled and i.name == "Value"))
        links.new(index, n.inputs["Index"])
        return next(o for o in n.outputs if o.enabled)

    position, normal = node("GeometryNodeInputPosition"), node("GeometryNodeInputNormal")

    def mixed(field, name):
        total = None
        for k in range(3):
            part = vector("SCALE", sample(field, attribute(f"{name}{k}", "INT")), attribute(f"{name}_share{k}", "FLOAT"))
            total = part if total is None else vector("ADD", total, part)
        return total

    n = vector("NORMALIZE", mixed(normal, "fin_on"))
    at = mixed(position, "fin_on")
    way = vector("SUBTRACT", at, mixed(position, "fin_by"))
    way = vector("SUBTRACT", way, vector("SCALE", n, vector("DOT_PRODUCT", way, n)))
    way = vector("NORMALIZE", way)
    grow = math_("DIVIDE", thickness, built)
    move = math_("MULTIPLY", math_("MULTIPLY", offset, thickness), math_("MULTIPLY", size, 0.5))
    up = math_("ADD", math_("MULTIPLY", attribute("fin_up", "FLOAT"), grow), move)
    out = math_("MULTIPLY", attribute("fin_out", "FLOAT"), grow)
    at = vector("ADD", vector("ADD", at, vector("SCALE", n, up)), vector("SCALE", way, out))

    info = nodes.new("GeometryNodeObjectInfo")
    links.new(template, next(i for i in info.inputs if i.type == "OBJECT"))
    move_to = nodes.new("GeometryNodeSetPosition")
    links.new(info.outputs["Geometry"], move_to.inputs["Geometry"])
    links.new(at, move_to.inputs["Position"])
    # Until the template fits the garment again, show the garment as it is
    count = nodes.new("GeometryNodeAttributeDomainSize")
    links.new(thin, count.inputs[0])
    fits = nodes.new("FunctionNodeCompare")
    fits.data_type, fits.operation = "INT", "EQUAL"
    pair = [i for i in fits.inputs if i.enabled]
    links.new(count.outputs["Point Count"], pair[0])
    links.new(points, pair[1])
    switch = nodes.new("GeometryNodeSwitch")
    switch.input_type = "GEOMETRY"
    ports = [i for i in switch.inputs if i.enabled]
    links.new(next(o for o in fits.outputs if o.enabled), ports[0])
    links.new(thin, ports[1])
    links.new(move_to.outputs[0], ports[2])
    links.new(next(o for o in switch.outputs if o.enabled), leave.inputs[0])
    for k, n in enumerate((info, move_to, count, fits, switch)):
        n.location = (300 + 220 * k, 800)
    return group


def modifier_of(obj):
    if obj is None or obj.type != "MESH":
        return None
    return next((m for m in obj.modifiers if m.type == "NODES" and m.node_group is not None
                 and m.node_group.name.startswith(GROUP)), None)


def _inputs(modifier):
    return {s.name: s.identifier for s in modifier.node_group.interface.items_tree
            if s.item_type == "SOCKET" and s.in_out == "INPUT"}


def _value(modifier, name):
    key = _inputs(modifier).get(name)
    if hasattr(modifier, "properties"):  # Blender 5
        return getattr(getattr(modifier.properties.inputs, key, None), "value", None)
    return modifier.get(key)


def _set(modifier, name, value):
    if _value(modifier, name) == value:
        return
    key = _inputs(modifier)[name]
    if hasattr(modifier, "properties"):
        getattr(modifier.properties.inputs, key).value = value
    else:
        modifier[key] = value


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------


def _own_inside(obj):
    """The inside's own UVs, if it is to have them and they have been laid out."""
    settings, me = obj.stitcher_finish, obj.data
    layer = me.attributes.get(INNER_UV)
    if settings.inside_uv != "OWN" or layer is None or len(layer.data) != len(me.loops):
        return None
    return _get(layer.data, "vector", len(me.loops), 2).astype(float)


def work_out(obj, look=None, inner_uv=None):
    """(thin garment, finish)."""
    thin = read(obj)
    kind, width = _styles(obj, thin)
    look = look or look_of(obj)
    if inner_uv is not None:
        inner_uv = inner_uv[thin.loop]
    done = finish.build(thin, look, kind, width, inner_uv, None if look.inside == "FULL" else folded(obj, thin))
    group = obj.vertex_groups.get("Thickness")
    if group is not None:  # painted: 1 is the full thickness
        amount = np.zeros(len(obj.data.vertices))
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group == group.index:
                    amount[v.index] = g.weight
        amount = np.maximum((amount[done.on] * done.share).sum(1), 0.02)
        done.up, done.out = done.up * amount, done.out * amount
    return thin, done


def _fill(me, thin, done, points, source):
    """Write a finish into a mesh."""
    me.clear_geometry()
    me.from_pydata(points.tolist(), [], done.faces)
    if hasattr(me, "use_auto_smooth"):
        me.use_auto_smooth, me.auto_smooth_angle = True, math.pi
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", done.uv.astype(np.float32).reshape(-1))
    if done.sharp:
        n = len(points) + 1
        ends = np.sort(_get(me.edges, "vertices", len(me.edges), 2, np.int32).astype(np.int64), 1)
        hard = np.array(sorted(done.sharp), np.int64)
        me.edges.foreach_set("use_edge_sharp", np.isin(ends[:, 0] * n + ends[:, 1], hard[:, 0] * n + hard[:, 1]))
    index = _get(source.polygons, "material_index", len(source.polygons), kind=np.int32)[done.source]
    me.polygons.foreach_set("material_index", index)
    me.materials.clear()
    for material in source.materials:
        me.materials.append(material)

    def attribute(name, kind, domain, value):
        me.attributes.new(name, kind, domain).data.foreach_set("value", value)

    attribute("md_pattern", "INT", "FACE", thin.pattern[done.source].astype(np.int32))
    attribute("stitcher_part", "INT", "FACE", done.part.astype(np.int32))
    if "md_garment" in source.attributes:
        owner = _get(source.attributes["md_garment"].data, "value", len(source.polygons), kind=np.int32)
        attribute("md_garment", "INT", "FACE", owner[done.source])
    return attribute


def _state(obj):
    """All that a template depends on, but for the mesh itself."""
    s = obj.stitcher_finish
    return json.dumps([round(s.thickness, 4), s.segments, s.rows, s.inside, round(s.band, 3), s.edge_uv, s.inside_uv,
                       s.limit, [[o.finish, round(o.width, 3), o.side] for o in s.openings]])


def refresh(obj):
    """Build the finish anew and hand it to the modifier."""
    modifier = modifier_of(obj)
    if modifier is None or not len(obj.data.polygons):
        return None
    if modifier.node_group.get("stitcher_version") != VERSION:
        modifier.node_group = node_group()
    settings = obj.stitcher_finish
    size = unit(obj)
    thin, done = work_out(obj, inner_uv=_own_inside(obj))
    name = f"{obj.name} Finish"
    template = _value(modifier, "Template")
    if template is None or template.get("stitcher_finish_of") != obj.name_full:
        template = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        template["stitcher_finish_of"] = obj.name_full
    layer = obj.data.attributes.get(BACK)
    if layer is not None and layer.domain != "FACE":
        obj.data.attributes.remove(layer)
        layer = None
    layer = layer or obj.data.attributes.new(BACK, "BOOLEAN", "FACE")
    layer.data.foreach_set("value", thin.back)
    points = finish.place(done, thin.co, thin.normal) / size
    attribute = _fill(template.data, thin, done, points, obj.data)
    for k in range(3):
        for title, on, share in (("fin_on", done.on, done.share), ("fin_by", done.by, done.by_share)):
            attribute(f"{title}{k}", "INT", "POINT", on[:, k].astype(np.int32))
            attribute(f"{title}_share{k}", "FLOAT", "POINT", share[:, k].astype(np.float32))
    attribute("fin_up", "FLOAT", "POINT", (done.up / size).astype(np.float32))
    attribute("fin_out", "FLOAT", "POINT", (done.out / size).astype(np.float32))
    template.data.update()
    _set(modifier, "Template", template)
    _set(modifier, "Built For (mm)", settings.thickness)
    _set(modifier, "Thickness (mm)", settings.thickness)
    _set(modifier, "Offset", OFFSET[settings.offset])
    _set(modifier, "Points", len(obj.data.vertices))
    _set(modifier, "Unit", 0.001 / size)
    settings["signature"] = _signature(obj)
    template["stitcher_state"] = _state(obj)
    settings["faces"] = len(done.faces)
    settings["tris"] = int(sum(len(f) - 2 for f in done.faces))
    obj.data.update()
    obj.update_tag()
    return template


OFFSET = {"INWARD": -1.0, "CENTERED": 0.0, "OUTWARD": 1.0}
_waiting = {}
_shown = {"until": 0.0}


def _soon():
    now = time.time()
    for name, when in list(_waiting.items()):
        if when > now:
            continue
        del _waiting[name]
        obj = bpy.data.objects.get(name)
        if obj is not None and modifier_of(obj) is not None and obj.mode == "OBJECT":
            refresh(obj)
    return 0.05 if _waiting else None


def later(obj):
    """Refresh once the user holds still for a moment."""
    if bpy.app.background:
        refresh(obj)
        return
    _waiting[obj.name] = time.time() + 0.12
    if not bpy.app.timers.is_registered(_soon):
        bpy.app.timers.register(_soon, first_interval=0.05)


def _changed(settings, _context):
    if not settings.get("busy") and modifier_of(settings.id_data) is not None:
        later(settings.id_data)


def _thickness_changed(settings, context):
    modifier = modifier_of(settings.id_data)
    if modifier is not None and not settings.get("busy"):
        _set(modifier, "Thickness (mm)", settings.thickness)  # at once
        settings.id_data.update_tag()
        later(settings.id_data)


def _offset_changed(settings, _context):
    modifier = modifier_of(settings.id_data)
    if modifier is not None:
        _set(modifier, "Offset", OFFSET[settings.offset])
        settings.id_data.update_tag()


def _fabric_changed(settings, _context):
    from .thickness import PRESET_MM

    if settings.fabric in PRESET_MM and not settings.get("busy"):
        settings.thickness = PRESET_MM[settings.fabric]


def _edge_changed(settings, _context):
    """One choice for all openings."""
    settings["busy"] = True
    for o in settings.openings:
        if 0 < o.length < TINY:
            continue
        o.finish, o.width = settings.edge, WIDTH[settings.edge]
        o["was"] = o.finish
    settings["busy"] = False
    _changed(settings, _context)


def _point_out(_settings=None, _context=None):
    """Show the opening in the 3D view for a moment."""
    _shown["until"] = time.time() + SHOW_FOR
    drawing.redraw()
    if not bpy.app.background and not bpy.app.timers.is_registered(_point_away):
        bpy.app.timers.register(_point_away, first_interval=SHOW_FOR + 0.05)


def _point_away():
    left = _shown["until"] - time.time()
    if left > 0:
        return left + 0.05
    drawing.redraw()
    return None


def _opening_changed(opening, context):
    settings = opening.id_data.stitcher_finish
    if settings.get("busy"):
        return
    _point_out()
    settings["busy"] = True
    if opening.get("was") != opening.finish:  # another finish, not another width
        opening.width = WIDTH[opening.finish]
    opening["was"] = opening.finish
    settings["busy"] = False
    _changed(settings, context)


@bpy.app.handlers.persistent
def _after_undo(*_args):
    """A step back brings the settings back, and perhaps not the template built for them."""
    for obj in bpy.data.objects:
        modifier = modifier_of(obj)
        if modifier is None:
            continue
        template = _value(modifier, "Template")
        if template is None or template.get("stitcher_state") != _state(obj) \
                or obj.stitcher_finish.get("signature") != _signature(obj):
            later(obj)


@bpy.app.handlers.persistent
def _keep_up(_scene, depsgraph):
    """The garment was changed by something else, or the modifier's own sliders."""
    for update in depsgraph.updates:
        if not isinstance(update.id, bpy.types.Object):
            continue
        obj = bpy.data.objects.get(update.id.name)
        modifier = modifier_of(obj)
        if modifier is None or obj.name in _waiting or obj.mode != "OBJECT":
            continue
        settings = obj.stitcher_finish
        value = _value(modifier, "Thickness (mm)")
        if value is not None and abs(value - settings.thickness) > 1e-5:
            settings["busy"] = True
            settings.fabric, settings.thickness = "CUSTOM", value
            settings["busy"] = False
            later(obj)
        elif update.is_updated_geometry and settings.get("signature") != _signature(obj):
            later(obj)


# ---------------------------------------------------------------------------
# UVs
# ---------------------------------------------------------------------------


def uv_wish(obj):
    """What the UV layout has to make room for."""
    s = obj.stitcher_finish
    edges = [[o.finish, round(o.width, 2)] for o in s.openings] if s.edge_uv == "OWN" else []
    inside = [s.inside, s.inside_uv, round(s.inside_scale, 3), round(s.band, 2)] if s.inside != "NONE" \
        and s.inside_uv == "OWN" else []
    return json.dumps([round(s.thickness, 3) if edges else 0, edges, inside])


def needs_layout(obj):
    return modifier_of(obj) is not None and obj.stitcher_finish.laid_out_for != uv_wish(obj)


def room(obj):
    """For the UV packer: ({pattern: [quads of its edges]}, faces the inside has or None,
    the inside's size per pattern). In the garment's present UVs."""
    s = obj.stitcher_finish
    look = look_of(obj)
    look.edge_uv, whole, smaller = "OWN", None, {}
    strips = {}
    thin = None
    if s.edge_uv == "OWN":
        thin, done = work_out(obj, look)
        ends = np.cumsum([len(f) for f in done.faces])
        for f in np.nonzero(done.part >= finish.EDGE)[0].tolist():
            strips.setdefault(int(thin.pattern[done.source[f]]), []).append(
                done.uv[ends[f] - len(done.faces[f]):ends[f]])
    if s.inside != "NONE" and s.inside_uv == "OWN":
        thin = thin or read(obj)
        back = folded(obj, thin)
        whole = finish.inside_faces(thin, look) | back
        # Where the inside is what one sees, it is as large as the outside
        area = _get(obj.data.polygons, "area", len(back))
        seen, all_ = np.bincount(thin.pattern, area * back), np.bincount(thin.pattern, area)
        smaller = {p: 1.0 if seen[p] > 0.25 * all_[p] else s.inside_scale for p in range(len(all_))}
    return strips, whole, smaller


def write_inside(obj, uv):
    me = obj.data
    layer = me.attributes.get(INNER_UV)
    if layer is not None:
        me.attributes.remove(layer)
    me.attributes.new(INNER_UV, "FLOAT2", "CORNER").data.foreach_set("vector", uv.astype(np.float32).reshape(-1))


# ---------------------------------------------------------------------------
# a mesh of its own
# ---------------------------------------------------------------------------


def realise(obj, name=None):
    """The finished garment as a plain mesh, for export: one UV map, materials, vertex
    groups and shape keys kept."""
    settings, size = obj.stitcher_finish, unit(obj)
    thin, done = work_out(obj, inner_uv=_own_inside(obj))
    offset, thickness = OFFSET[settings.offset], settings.thickness * 0.001
    points = finish.place(done, thin.co, thin.normal, offset, thickness) / size
    name = name or obj.name + "_Finished"
    old = bpy.data.objects.get(name)
    if old is not None:
        mesh = old.data
        bpy.data.objects.remove(old, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    me = bpy.data.meshes.new(name)
    _fill(me, thin, done, points, obj.data)
    new = bpy.data.objects.new(name, me)
    for collection in obj.users_collection or [bpy.context.scene.collection]:
        collection.objects.link(new)
    new.parent, new.matrix_parent_inverse = obj.parent, obj.matrix_parent_inverse.copy()
    new.matrix_world = obj.matrix_world.copy()
    for key in ("stitcher_udim_tiles", "stitcher_uv_res", "stitcher_maps"):
        if key in obj:
            new[key] = obj[key]
    new["stitcher_finished"] = obj.name
    skip = {"Thickness"}
    groups = {g.index: new.vertex_groups.new(name=g.name) for g in obj.vertex_groups if g.name not in skip}
    if groups:
        weight = np.zeros((len(obj.data.vertices), max(groups) + 1))
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group in groups:
                    weight[v.index, g.group] = g.weight
        weight = (weight[done.on] * done.share[:, :, None]).sum(1)
        for index, group in groups.items():
            for v in np.nonzero(weight[:, index] > 1e-4)[0].tolist():
                group.add([v], float(weight[v, index]), "REPLACE")
    keys = obj.data.shape_keys
    if keys is not None:
        for block in keys.key_blocks:
            co = _get(block.data, "co", len(obj.data.vertices), 3).astype(float) * size
            made = new.shape_key_add(name=block.name, from_mix=False)
            made.value = block.value
            made.data.foreach_set("co", (finish.place(
                done, co, finish.normals_of(thin, co), offset, thickness) / size).astype(np.float32).reshape(-1))
    for m in obj.modifiers:
        if m.type == "ARMATURE":
            copy = new.modifiers.new(m.name, "ARMATURE")
            copy.object = m.object
    me.update()
    return new


# ---------------------------------------------------------------------------
# settings and buttons
# ---------------------------------------------------------------------------


def _fabrics():
    from .thickness import FABRIC_PRESETS
    return [(*f, "", i) for i, f in enumerate(FABRIC_PRESETS)]


class STITCHER_Opening(bpy.types.PropertyGroup):
    """An open edge of the garment"""

    name: StringProperty(name="Name")
    length: FloatProperty(name="Length", unit="LENGTH")
    finish: EnumProperty(name="Finish", items=EDGES, default="RAW", update=_opening_changed)
    width: FloatProperty(name="Width (mm)", min=0.0, soft_max=60, max=300, precision=1, step=50,
                         update=_opening_changed)


    side: EnumProperty(
        name="Turned", default="AUTO", update=_opening_changed,
        items=[("AUTO", "Auto", "To the side one does not see. It changes over where a lapel or collar folds back"),
               ("INSIDE", "Inside", "To the wrong side of the cloth"),
               ("OUTSIDE", "Outside", "To the right side of the cloth, like a turn-up")])


class STITCHER_FinishSettings(bpy.types.PropertyGroup):
    """The finish of a garment"""

    fabric: EnumProperty(name="Fabric", items=_fabrics(), default="CUSTOM", update=_fabric_changed)
    thickness: FloatProperty(name="Thickness (mm)", default=1.0, min=0.05, max=50, soft_max=10, precision=2,
                             step=10, update=_thickness_changed, description="Of one layer of cloth")
    offset: EnumProperty(
        name="Garment Is", default="CENTERED", update=_offset_changed,
        items=[("INWARD", "Outside", "The thickness goes in, towards the body"),
               ("CENTERED", "Middle", "Half the thickness on each side"),
               ("OUTWARD", "Inside", "The thickness goes out, away from the body")])
    edge: EnumProperty(name="All Edges", items=EDGES, default="SOFT", update=_edge_changed)
    openings: CollectionProperty(type=STITCHER_Opening)
    active: IntProperty(name="Opening", default=0, update=_point_out)
    segments: IntProperty(name="Roundness", default=3, min=2, max=12, update=_changed,
                          description="Faces round a fold")
    rows: IntProperty(name="Hem Rows", default=2, min=1, max=12, update=_changed,
                      description="Faces across the depth of a hem")
    inside: EnumProperty(
        name="Inside", default="FULL", update=_changed,
        items=[("FULL", "Everywhere", "A closed garment"),
               ("BAND", "Near Openings", "Only as far in as one can see. Saves faces and texture"),
               ("NONE", "None", "The edges only")])
    band: FloatProperty(name="Reach (cm)", default=8, min=1, soft_max=40, max=300, precision=1, update=_changed)
    edge_uv: EnumProperty(
        name="Edge UVs", default="OWN", update=_changed,
        items=[("OWN", "Own Strip", "Edges continue their pattern in the UVs, at the same scale"),
               ("SHARED", "Share Pattern", "Edges fold back over their pattern's texture. Takes no room")])
    inside_uv: EnumProperty(
        name="Inside UVs", default="OWN", update=_changed,
        items=[("OWN", "Own Islands", "Nothing overlaps: the inside can have its own look"),
               ("SHARED", "Share Outside", "The inside uses the outside's texture. Takes no room")])
    inside_scale: FloatProperty(name="Inside Size", default=0.5, min=0.1, max=1.0, subtype="FACTOR",
                                description="How large the inside is in the texture, against the outside")
    limit: BoolProperty(name="Thinner in Tight Folds", default=True, update=_changed,
                        description="So that the two sides do not cut through each other")
    laid_out_for: StringProperty(options={"HIDDEN"})


def _target(context):
    obj = context.active_object
    if obj is None or obj.type != "MESH":
        return None
    return obj if "md_pattern" in obj.data.attributes and obj.data.uv_layers.active is not None else None


def add_finish(obj, thickness=None, edge=None):
    """Put the modifier on a garment."""
    settings = obj.stitcher_finish
    modifier = modifier_of(obj)
    if modifier is None:
        modifier = obj.modifiers.new(MODIFIER, "NODES")
        modifier.node_group = node_group()
    settings["busy"] = True
    if edge is not None:
        settings.edge = edge
    if thickness is not None:
        settings.thickness = thickness
    settings["busy"] = False
    find_openings(obj)
    refresh(obj)
    return modifier


class STITCHER_OT_add_finish(bpy.types.Operator):
    """Give the garment thickness and sewn edges, as a modifier that can be changed at any time"""

    bl_idname = "stitcher.add_finish"
    bl_label = "Add Finish"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and _target(context) is not None

    def execute(self, context):
        from .production import fabric_thickness

        obj = _target(context)
        add_finish(obj, fabric_thickness(obj))
        settings = obj.stitcher_finish
        self.report({"INFO"}, f"{settings.thickness:.1f} mm thick, {len(settings.openings)} openings. "
                              "Pick a finish for each of them")
        return {"FINISHED"}


class STITCHER_OT_remove_finish(bpy.types.Operator):
    """Take the finish off again. The garment itself was never changed"""

    bl_idname = "stitcher.remove_finish"
    bl_label = "Remove Finish"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return modifier_of(context.active_object) is not None

    def execute(self, context):
        obj = context.active_object
        modifier = modifier_of(obj)
        template = _value(modifier, "Template")
        obj.modifiers.remove(modifier)
        if template is not None:
            mesh = template.data
            bpy.data.objects.remove(template)
            bpy.data.meshes.remove(mesh)
        obj.stitcher_finish.laid_out_for = ""
        return {"FINISHED"}


class STITCHER_OT_find_openings(bpy.types.Operator):
    """Look for the garment's open edges again. In Edit Mode, the selected open edges become an opening of their own"""

    bl_idname = "stitcher.find_openings"
    bl_label = "Find Openings"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return modifier_of(context.active_object) is not None

    def execute(self, context):
        obj = context.active_object
        settings = obj.stitcher_finish
        if obj.mode != "EDIT":
            count = find_openings(obj)
            refresh(obj)
            self.report({"INFO"}, f"{count} openings")
            return {"FINISHED"}
        bpy.ops.object.mode_set(mode="OBJECT")
        try:
            me, thin = obj.data, read(obj)
            edge = _edge_of_corner(me, thin)
            picked = _get(me.edges, "select", len(me.edges), kind=bool)
            mine = np.nonzero(thin.free & picked[edge])[0]
            if not len(mine):
                self.report({"WARNING"}, "Select some open edges of the garment first")
                return {"CANCELLED"}
            number = _stored(me)
            settings["busy"] = True
            item = settings.openings.add()
            item.name = "Picked"
            item.length = float(np.linalg.norm(
                thin.co[thin.corner[thin.next[mine]]] - thin.co[thin.corner[mine]], axis=1).sum())
            item.finish, item.width = settings.edge, WIDTH[settings.edge]
            item["was"] = item.finish
            settings.active = len(settings.openings) - 1
            settings["busy"] = False
            number[edge[mine]] = len(settings.openings)
            _store(me, number)
            refresh(obj)
        finally:
            bpy.ops.object.mode_set(mode="EDIT")
        return {"FINISHED"}


class STITCHER_OT_fit_finish_uvs(bpy.types.Operator):
    """Lay out the UVs again with room for the edges and the inside. Bake afterwards"""

    bl_idname = "stitcher.fit_finish_uvs"
    bl_label = "Fit UVs"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and modifier_of(context.active_object) is not None

    def execute(self, context):
        from .. import jobs

        obj = context.active_object
        config = json.loads(obj["stitcher_pack_cfg"]) if "stitcher_pack_cfg" in obj else dict(
            mode="SINGLE", res=2048, density_cm=10.0, detail_boost=1.5, padding=8, fill="TIGHT", rotation="FLIP")
        return jobs.start(context, "UVs", self._steps(obj, config), self.report)

    @staticmethod
    def _steps(obj, config):
        from .. import jobs
        from . import uv_pack

        wish = uv_wish(obj)
        data = uv_pack.read_islands([obj], config["detail_boost"])
        plan = yield jobs.Work("Laying out UVs", 0.0, 1.0, lambda _progress: uv_pack.plan_layout(
            data, config["mode"], config["res"], config["density_cm"], False, config["padding"], True,
            config["fill"], config.get("rotation", "FLIP")))
        if uv_wish(obj) != wish:
            return {"WARNING"}, "The finish was changed meanwhile. Press Fit UVs again"
        report = uv_pack.write_layout([obj], data, plan, config["res"], config["detail_boost"])
        obj["stitcher_pack_cfg"] = json.dumps(config)
        return {"INFO"}, (f"{report['px_per_cm']:.1f} pixels per cm at {config['res']} px, "
                          f"{report['coverage'] * 100:.0f}% of the texture used")


class STITCHER_OT_apply_finish(bpy.types.Operator):
    """Make a plain mesh of the finished garment, ready to export. The garment with its modifier stays, hidden"""

    bl_idname = "stitcher.apply_finish"
    bl_label = "Make Final Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT" and modifier_of(context.active_object) is not None

    def execute(self, context):
        obj = context.active_object
        new = realise(obj)
        for o in context.selected_objects:
            o.select_set(False)
        obj.hide_set(True)
        obj.hide_render = True
        new.select_set(True)
        context.view_layer.objects.active = new
        source = context.view_layer.objects.get(obj.get("stitcher_source", ""))
        if source is not None:  # it lies just beneath and would show through
            source.hide_set(True)
            source.hide_render = True
        self.report({"INFO"}, f"{new.name}: {len(new.data.polygons):,} faces" + (
            "" if any(new.data.materials) else ". White until it is baked: Bake and Texture, under Retopo & Finish"))
        return {"FINISHED"}


class STITCHER_UL_openings(bpy.types.UIList):
    bl_idname = "STITCHER_UL_openings"

    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active, _index=0, _flag=0):
        row = layout.split(factor=0.62)
        row.label(text=f"{item.name}, {item.length * 100:.0f} cm")
        row.label(text=TITLE[item.finish])


class STITCHER_PT_finish(bpy.types.Panel):
    """Thickness, edges and UVs of the finished garment."""

    bl_label = "Finish"
    bl_idname = "STITCHER_PT_finish"
    bl_order = 1
    bl_parent_id = "STITCHER_PT_retopo"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stitcher"

    @classmethod
    def poll(cls, context):
        return _target(context) is not None and "stitcher_finished" not in context.active_object

    def draw(self, context):
        layout, obj = self.layout, context.active_object
        if modifier_of(obj) is None:
            col = layout.column()
            col.scale_y = 1.4
            col.operator("stitcher.add_finish", icon="MOD_SOLIDIFY")
            return
        s = obj.stitcher_finish
        col = layout.column(align=True)
        col.prop(s, "fabric", text="")
        col.prop(s, "thickness")
        layout.row().prop(s, "offset", expand=True)
        layout.prop(s, "edge")
        layout.template_list("STITCHER_UL_openings", "", s, "openings", s, "active", rows=min(6, max(3, len(s.openings))))
        if s.active < len(s.openings):
            item = s.openings[s.active]
            col = layout.column(align=True)
            col.prop(item, "finish", text="")
            if WIDTH[item.finish]:
                col.prop(item, "width")
            if item.finish in SIDED:
                layout.row().prop(item, "side", expand=True)
        layout.operator("stitcher.find_openings", icon="VIEWZOOM",
                        text="New Opening from Selected Edges" if obj.mode == "EDIT" else "Find Openings Again")
        col = layout.column(align=True)
        col.prop(s, "segments")
        col.prop(s, "rows")
        layout.prop(s, "inside")
        if s.inside == "BAND":
            layout.prop(s, "band")
        layout.prop(s, "limit")
        col = layout.column(align=True)
        col.label(text="UVs", icon="UV")
        col.prop(s, "edge_uv")
        if s.inside != "NONE":
            col.prop(s, "inside_uv")
            if s.inside_uv == "OWN":
                col.prop(s, "inside_scale")
        if needs_layout(obj):
            box = layout.box()
            box.label(text="UVs need fitting", icon="INFO")
            box.operator("stitcher.fit_finish_uvs", icon="UV")
        layout.label(text=f"{s.get('faces', 0):,} faces, {s.get('tris', 0):,} triangles")
        row = layout.row(align=True)
        row.operator("stitcher.apply_finish", icon="CHECKMARK")
        row.operator("stitcher.remove_finish", text="", icon="X")


# ---------------------------------------------------------------------------
# showing the active opening
# ---------------------------------------------------------------------------

_handle = None
_drawn = {"key": None, "batch": None}


def _draw():
    context = bpy.context
    obj = context.active_object
    if time.time() > _shown["until"] or not drawing.wanted(context) or modifier_of(obj) is None or obj.mode != "OBJECT" \
            or not obj.visible_get():
        return
    s = obj.stitcher_finish
    if not len(s.openings):
        return
    import gpu
    from gpu_extras.batch import batch_for_shader

    shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
    key = obj.name, s.active, s.get("signature"), len(s.openings)
    if _drawn["key"] != key:
        me = obj.data
        ends = _get(me.edges, "vertices", len(me.edges), 2, np.int32)[_stored(me) == s.active + 1]
        co = _get(me.vertices, "co", len(me.vertices), 3)
        _drawn["key"] = key
        _drawn["batch"] = batch_for_shader(shader, "LINES", {"pos": co[ends.reshape(-1)]}) if len(ends) else None
    if _drawn["batch"] is None:
        return
    with gpu.matrix.push_pop():
        gpu.matrix.multiply_matrix(obj.matrix_world)
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 4.0)
        shader.uniform_float("color", (1.0, 0.55, 0.1, 1.0))
        _drawn["batch"].draw(shader)


classes = (STITCHER_Opening, STITCHER_FinishSettings, STITCHER_OT_add_finish, STITCHER_OT_remove_finish,
           STITCHER_OT_find_openings, STITCHER_OT_fit_finish_uvs, STITCHER_OT_apply_finish, STITCHER_UL_openings,
           STITCHER_PT_finish)


def _listen(on):
    wanted = [("depsgraph_update_post", _keep_up), ("undo_post", _after_undo), ("redo_post", _after_undo),
              ("load_post", _after_undo)]
    for name, function in wanted:
        handlers = getattr(bpy.app.handlers, name)
        for old in [h for h in handlers if h.__name__ == function.__name__]:
            handlers.remove(old)
        if on:
            handlers.append(function)


def register():
    global _handle
    safe_register_classes(classes)
    bpy.types.Object.stitcher_finish = PointerProperty(type=STITCHER_FinishSettings)
    _listen(True)
    if not bpy.app.background and _handle is None:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), "WINDOW", "POST_VIEW")


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    _listen(False)
    for timer in (_soon, _point_away):
        if bpy.app.timers.is_registered(timer):
            bpy.app.timers.unregister(timer)
    if hasattr(bpy.types.Object, "stitcher_finish"):
        del bpy.types.Object.stitcher_finish
    safe_unregister_classes(classes)
