"""Between Blender and the cloth solver: garment, seams, fabrics and body in,
moved vertices out."""

import json

import bpy
import numpy as np
from mathutils import Matrix

from . import flat, properties, reshape, stitching
from .cloth import pieces, solver

# Fabric values are kept as MD writes them: stretch in g/s2 (1e-3 N/m), bending in
# g mm2/s2 (1e-9 N m), density in g/mm2 (1e3 kg/m2), thickness in mm.
STRETCH, BEND, DENSITY, THICKNESS = 1e-3, 1e-9, 1e3, 1e-3
BODY = "stitcher_avatar"  # marks avatars we made
running = set()  # names of garments being simulated now


def _preset(stretch_weft, stretch_warp, shear, bend_weft, bend_warp, bend_bias, gsm, thickness):
    return {
        "stretch_weft": stretch_weft, "stretch_warp": stretch_warp, "shear": shear,
        "bend_weft": bend_weft, "bend_warp": bend_warp, "bend_bias": bend_bias,
        "density": gsm * 1e-6, "friction": 0.03, "thickness": thickness, "damping": 1e-4,
    }


# Our own round figures for typical cloth, not MD's preset library
PRESETS = {
    "Cotton": _preset(150000, 180000, 20000, 1200, 1800, 700, 140, 0.3),
    "Linen": _preset(200000, 220000, 15000, 3000, 3500, 1200, 180, 0.4),
    "Silk": _preset(90000, 110000, 4000, 80, 120, 50, 70, 0.15),
    "Satin": _preset(110000, 130000, 6000, 250, 350, 150, 120, 0.25),
    "Chiffon": _preset(50000, 60000, 1500, 30, 40, 20, 40, 0.15),
    "Velvet": _preset(100000, 120000, 12000, 1500, 2000, 900, 280, 1.0),
    "Denim": _preset(400000, 500000, 80000, 15000, 25000, 9000, 400, 0.8),
    "Wool Coating": _preset(150000, 170000, 30000, 12000, 15000, 7000, 420, 1.5),
    "Leather": _preset(500000, 500000, 250000, 40000, 40000, 35000, 700, 1.2),
    "Jersey Knit": _preset(20000, 30000, 9000, 200, 300, 150, 180, 0.5),
}


def physics_of(material):
    """A fabric's values, from MD or picked here. Cotton when it has none."""
    values = dict(PRESETS["Cotton"])
    if material is not None and "md_physics" in material:
        try:
            values.update(json.loads(material["md_physics"]))
        except (TypeError, ValueError):
            pass
    return values


def _row(values):
    return [
        max(values["stretch_weft"], 100) * STRETCH, max(values["stretch_warp"], 100) * STRETCH,
        max(values["shear"], 10) * STRETCH,
        max(values["bend_weft"], 0) * BEND, max(values["bend_warp"], 0) * BEND, max(values["bend_bias"], 0) * BEND,
        max(values["density"], 1e-6) * DENSITY, max(values["thickness"], 0.05) * THICKNESS,
    ]


def fabric_table(obj):
    """One row per material slot, numbered in the last column."""
    rows = [_row(physics_of(m)) for m in obj.data.materials] or [_row(PRESETS["Cotton"])]
    return np.column_stack([rows, np.arange(len(rows))])


def world_points(obj, further=None):
    """Where the vertices are in the world, or in the space ``further`` leads to."""
    co = flat._get(obj.data.vertices, "co", len(obj.data.vertices), 3, np.float32).astype(np.float64)
    m = np.array(obj.matrix_world if further is None else further @ obj.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def meant(context):
    """The mesh the user has in mind: the garment, also when one of its buttons is
    selected; or the only garment there is, when the avatar or nothing is."""
    obj = context.active_object
    above = obj
    while above is not None:
        if above.type == "MESH" and flat.is_garment(above):
            return above
        above = above.parent
    if obj is None or obj.type != "MESH" or BODY in obj or obj is context.scene.stitcher_body:
        garments = [o for o in context.visible_objects if o.type == "MESH" and "md_layout_scale" in o]
        return garments[0] if len(garments) == 1 else None
    return obj


def lay_flat(obj):
    """Give patterns drawn in Blender their flat shape, before they are draped.

    A piece that is flat now is its own pattern. Anything else needs a UV map.
    The shape is kept in a UV map of its own, in metres."""
    from .operators.retopo_prep import weld_ids

    me = obj.data
    if "md_pattern" in me.attributes or flat.PATTERN in me.uv_layers:
        flat.scale_of(obj)
        return
    x = world_points(obj)
    ends = flat._get(me.edges, "vertices", len(me.edges), 2)
    piece = weld_ids(len(x), [(ends[:, 0], ends[:, 1])])
    me.calc_loop_triangles()
    t = flat._get(me.loop_triangles, "vertices", len(me.loop_triangles), 3)
    normal = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])
    uv, edge = np.zeros((len(x), 2)), 0.0
    for p in np.unique(piece[t[:, 0]]):
        own, faces = np.nonzero(piece == p)[0], piece[t[:, 0]] == p
        n = normal[faces].sum(0)
        long = np.linalg.norm(n)
        points = x[own] - x[own].mean(0)
        size = np.abs(points).max()
        if long < 1e-12 or np.abs(points @ (n / long)).max() > 0.01 * size:
            if len(me.uv_layers):
                flat.scale_of(obj)
                return  # its UV map is the pattern
            raise ValueError(f"{obj.name} is neither flat nor unwrapped, so its pattern shape is unknown")
        n /= long
        up = np.array([0.0, 0, 1]) if abs(n[2]) < 0.9 else np.array([0.0, 1, 0])
        up = up - n * (up @ n)
        up /= np.linalg.norm(up)
        flat2 = np.column_stack([points @ np.cross(up, n), points @ up])
        flat2 -= flat2.min(0)
        uv[own] = flat2 + (edge, 0)
        edge += flat2[:, 0].max() + 0.05
    active = me.uv_layers.active
    active = active.name if active else None
    layer = me.uv_layers.new(name=flat.PATTERN, do_init=False)
    if layer is None:
        raise ValueError(f"{obj.name} has no room for another UV map")
    corner = flat._get(me.loops, "vertex_index", len(me.loops))
    layer.data.foreach_set("uv", uv[corner].astype(np.float32).ravel())
    if active:
        me.uv_layers.active = me.uv_layers[active]
    obj["md_layout_scale"] = 1.0
    flat.touch()


def gather(scene, obj):
    """The garment as the cloth code wants it."""
    lay_flat(obj)
    g = flat.FlatGarment(obj)
    me = obj.data
    props = scene.stitcher
    place = np.full(len(me.vertices), -1)
    if g.places_first is None:
        place = np.arange(len(me.vertices))
    seams = []
    for pair in scene.sew_pairs:
        if pair.is_sewn:
            continue
        sides = stitching.oriented_groups(props, pair)
        if sides is None:
            continue
        segments = [properties.resolve_segment_ref(props, r.segment_id) for r in (*pair.group_a, *pair.group_b)]
        if any(s.object_name != obj.name for s in segments):
            continue
        runs = [[g.run([v.vertex_index for v in run]) for run in side] for side in sides]
        if len(runs[0]) == len(runs[1]) == 1:
            seams.append((runs[0][0], runs[1][0]))
        else:
            seams += _split_runs(g, runs)
    per_face = fabric_table(obj)
    slot = flat._get(me.polygons, "material_index", len(me.polygons))
    face = flat._get(me.loop_triangles, "polygon_index", len(me.loop_triangles))
    fabric = per_face[np.minimum(slot[face], len(per_face) - 1)]
    vertex = g.place_of if g.places_first is not None else place
    where, cut = g.local + g.centre[g.owner], None
    worn = reshape.get_worn(obj)
    if worn is not None:  # edited since: the cloth still has its old shape
        where, cut = where.copy(), where
        where[g.corners] = worn
    mesh = pieces.Mesh(world_points(obj), vertex, g.owner, where, g.tris, g.tri_owner, seams, fabric, g.hidden, cut)
    mesh.corners = flat.corners_of(g)  # to read later edits
    return mesh


def _split_runs(g, runs):
    """Sewings of several segments, cut so each part is one run against one run."""
    where = g.local
    sides = []
    for side in runs:
        side = [r[r >= 0] for r in side]
        side = [r for r in side if len(r) > 1]
        if not side:
            return []
        long = np.array([np.linalg.norm(np.diff(where[r], axis=0), axis=1).sum() for r in side])
        if long.sum() <= 0:
            return []
        sides.append((side, np.concatenate([[0], np.cumsum(long)]) / long.sum()))
    marks = np.unique(np.round(np.concatenate([sides[0][1], sides[1][1]]), 6))
    out = []
    for low, high in zip(marks, marks[1:]):
        if high - low < 1e-3:
            continue
        cut = []
        for side, ends in sides:
            k = int(np.clip(np.searchsorted(ends, (low + high) / 2) - 1, 0, len(side) - 1))
            r = side[k]
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(where[r], axis=0), axis=1))])
            arc = ends[k] + (ends[k + 1] - ends[k]) * arc / max(arc[-1], 1e-12)
            a, b = int(np.abs(arc - low).argmin()), int(np.abs(arc - high).argmin())
            cut.append(r[a:b + 1])
        if min(len(c) for c in cut) > 1:
            out.append(tuple(cut))
    return out


def with_partners(context, obj):
    """The garment, made one object with whatever it is to be sewn to."""
    scene = context.scene
    props = scene.stitcher
    group = {obj.name}
    grown = True
    while grown:
        grown = False
        for pair in scene.sew_pairs:
            if pair.is_sewn:
                continue
            names = {
                s.object_name for g in (pair.group_a, pair.group_b) for r in g
                if (s := properties.resolve_segment_ref(props, r.segment_id)) is not None}
            if names & group and not names <= group:
                group |= names
                grown = True
    objects = [obj] + [o for n in sorted(group - {obj.name}) if (o := scene.objects.get(n)) is not None]
    if len(objects) == 1:
        return obj
    for o in objects:
        lay_flat(o)
    return stitching._join_objects(context, objects)


def body_objects(scene):
    """The avatar, and the meshes that belong with it."""
    from .operators.deform_density import is_garment

    body = scene.stitcher_body
    if body is not None and is_garment(body):  # picked by mistake, before that was stopped
        scene.stitcher_body = body = None
    if body is None:
        return []

    objects = [body]
    if body.parent is not None:
        objects += [o for o in body.parent.children_recursive if o.type == "MESH" and o is not body
                    and "stitcher_source" not in o and "md_layout" not in o.data.attributes and not is_garment(o)]
    return objects


def body_parts(scene):
    """World points and triangles of whatever the cloth should rest on."""
    from .operators.deform_density import _world_mesh

    objects = body_objects(scene)
    if not objects:
        return None
    graph = bpy.context.evaluated_depsgraph_get()
    verts, tris, base = [], [], 0
    for o in objects:
        v, f = _world_mesh(o, graph)
        verts.append(np.asarray(v, np.float64))
        tris.append(np.asarray(f, np.int64) + base)
        base += len(v)
    return np.concatenate(verts), np.concatenate(tris)


def put_back(obj, points, matrix=None):
    """Write world positions to the mesh."""
    m = np.array((matrix or obj.matrix_world).inverted())
    local = points @ m[:3, :3].T + m[:3, 3]
    obj.data.vertices.foreach_set("co", local.astype(np.float32).ravel())
    obj.data.update()


def avatar_mesh(parts):
    """All parts of an avatar in one, metres and Z up."""
    verts = np.concatenate([p.verts for p in parts]) * 0.001
    verts = np.column_stack([verts[:, 0], -verts[:, 2], verts[:, 1]]).astype(np.float64)
    base = np.cumsum([0] + [len(p.verts) for p in parts])
    return verts, np.concatenate([p.tris + b for p, b in zip(parts, base)])


def body_mesh(name, verts, faces):
    """A plain grey, smooth mesh. ``faces`` has a row of corners per face."""
    faces = np.asarray(faces)
    sides = faces.shape[1]
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts).astype(np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, sides, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    me.update(calc_edges=True)
    me.validate()
    clay = bpy.data.materials.get("Stitcher Avatar") or bpy.data.materials.new("Stitcher Avatar")
    clay.diffuse_color = (0.35, 0.35, 0.37, 1)
    clay.use_nodes = True
    shader = next((n for n in clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if shader:
        shader.inputs["Base Color"].default_value = (0.35, 0.35, 0.37, 1)
        shader.inputs["Roughness"].default_value = 0.8
    me.materials.append(clay)
    return me


def add_avatar(context, name, parts):
    """The avatar as one plain grey mesh, no skin or hair textures."""
    me = body_mesh(name, *avatar_mesh(parts))
    obj = bpy.data.objects.new(name, me)
    obj[BODY] = True
    context.collection.objects.link(obj)
    obj.matrix_world = Matrix()
    return obj
