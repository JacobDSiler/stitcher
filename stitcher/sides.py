"""The right and the wrong side of the cloth.

Every pattern has a right side: MD shows it in its 2D window, and there its triangles
run anticlockwise. A lapel facing is sewn on turned over, so along that seam the right
side of one pattern meets the wrong side of the other. That is how it should be, and
neighbours must not be made to agree.
"""

import math

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

WRONG = "stitcher_wrong_side"  # on a garment: patterns that show their wrong side
NEAR = 0.06  # cloth folded back lies nearer than this to what it covers, metres
OPEN = 0.6  # nothing within this distance: one can see it


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


def _get(items, name, count, width=1, kind=np.int32):
    out = np.zeros(count * width, kind)
    items.foreach_get(name, out)
    return out.reshape(count, width) if width > 1 else out


def patterns_of(me):
    return _get(me.attributes["md_pattern"].data, "value", len(me.polygons))


def showing_wrong(points, tris, owner, sample=120):
    """Patterns whose wrong side is what one sees: their right side lies on the right side
    of other cloth, and nothing covers their inside. Points in metres.

    Which way a pattern faces from the body says nothing: along a lapel that changes while
    the cloth stays the same."""
    if not len(tris):
        return []
    q = points[tris]
    cross = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    normal, area = _unit(cross), np.linalg.norm(cross, axis=1)
    tree = BVHTree.FromPolygons(points.tolist(), tris.tolist())
    rng = np.random.default_rng(0)
    out = []
    for p in np.unique(owner).tolist():
        mine = np.nonzero((owner == p) & (area > 0))[0]
        if not len(mine):
            continue
        picked = mine if len(mine) <= sample else rng.choice(mine, sample, True, area[mine] / area[mine].sum())
        votes = 0
        for k, t in enumerate(picked.tolist()):
            at, n = q[t].mean(0), normal[t]
            u = _unit(np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0)))
            v = np.cross(n, u)
            covered = seen = 0
            for a, b, c in ((1, 0, 0), (0.8, 0.6, 0), (0.8, -0.6, 0), (0.8, 0, 0.6), (0.8, 0, -0.6)):
                aside = u * b + v * c
                way = n * a + aside
                hit = tree.ray_cast((at + n * 5e-4).tolist(), way.tolist(), NEAR)[2]
                covered += hit is not None and float(normal[hit] @ way) < 0
                seen += tree.ray_cast((at - n * 5e-4).tolist(), (aside - n * a).tolist(), OPEN)[2] is None
            votes += covered >= 3 and seen >= 3
        if votes > 0.5 * len(picked):
            out.append(p)
    return out


def check(obj):
    """Look which patterns show their wrong side, and keep that on the garment."""
    me = obj.data
    if "md_pattern" not in me.attributes:
        return []
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    m = np.array(obj.matrix_world) * (bpy.context.scene.unit_settings.scale_length or 1.0)
    co = _get(me.vertices, "co", len(me.vertices), 3, np.float32).astype(float) @ m[:3, :3].T
    face = _get(me.loop_triangles, "polygon_index", count)
    hidden = set(obj.get("md_hidden_patterns", []))
    found = showing_wrong(co, _get(me.loop_triangles, "vertices", count, 3), patterns_of(me)[face])
    found = [p for p in found if p not in hidden]
    remember(obj, found)
    return found


def remember(obj, found):
    if found:
        obj[WRONG] = [int(p) for p in found]
    elif WRONG in obj:
        del obj[WRONG]


def known(obj):
    """What ``check`` found last. A retopo asks the garment it was made from."""
    if obj is None:
        return []
    source = bpy.data.objects.get(obj.get("stitcher_source", ""))
    return list((source or obj).get(WRONG, []))


def seen_from_behind(obj):
    """Patterns that are turned over against their flat shape."""
    from . import flat

    me = obj.data
    layer = me.uv_layers.get(flat.layer_name(obj)) or me.uv_layers.active
    if layer is None:
        return set()
    me.calc_loop_triangles()
    count = len(me.loop_triangles)
    uv = _get(layer.data, "uv", len(me.loops), 2, np.float32).astype(float)
    q = uv[_get(me.loop_triangles, "loops", count, 3)]
    a, b = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    pattern = patterns_of(me)[_get(me.loop_triangles, "polygon_index", count)]
    total = np.bincount(pattern, a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return set(np.nonzero(total < 0)[0].tolist())


def turned_by_import(obj):
    """Patterns that Stitcher before 2.21 turned over when it read the MD file."""
    source = bpy.data.objects.get(obj.get("stitcher_source", "")) or obj
    if "md_flipped_patterns" not in source or "md_pattern" not in source.data.attributes:
        return []
    names, turned = list(source.get("md_pattern_names", [])), set(source["md_flipped_patterns"])
    return [p for p in sorted(seen_from_behind(source)) if p < len(names) and names[p] in turned]


def _reverse(obj, patterns):
    import bmesh

    pattern = patterns_of(obj.data)
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    mine = np.nonzero(np.isin(pattern, list(patterns)))[0].tolist()
    bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in mine])
    bm.to_mesh(obj.data)
    bm.free()
    sharpen(obj.data)
    obj.data.update()


def family(obj):
    """The garment and what was made from it."""
    source = bpy.data.objects.get(obj.get("stitcher_source", "")) or obj
    made = [o for o in bpy.data.objects if o.type == "MESH" and o.get("stitcher_source") == source.name
            and "md_pattern" in o.data.attributes]
    return [source, *made] if "md_pattern" in source.data.attributes else [obj, *(o for o in made if o != obj)]


def flip(obj, patterns):
    """Turn patterns over, on the garment and its retopo alike. Points, sewing and flat
    shapes stay as they are. Returns the objects that were changed."""
    _reverse(obj, patterns)
    changed, now = [obj], seen_from_behind(obj)
    there = set(patterns_of(obj.data).tolist())
    for other in family(obj):
        if other is not obj:
            differs = (seen_from_behind(other) ^ now) & there & set(patterns_of(other.data).tolist())
            if differs:
                _reverse(other, differs)
                changed.append(other)
    check(family(obj)[0])
    return changed


def disagreeing(me):
    """Edges whose two faces have their right sides on different sides."""
    loops = len(me.loops)
    edge, corner = _get(me.loops, "edge_index", loops), _get(me.loops, "vertex_index", loops)
    ends = _get(me.edges, "vertices", len(me.edges), 2)
    along = corner == ends[edge, 0]
    return (np.bincount(edge, minlength=len(ends)) == 2) & (np.bincount(edge, along, len(ends)) != 1)


def sharpen(me):
    """Shade each side of a seam on its own where the sides change. Else the normals
    would cancel out there, and the seam turn dark."""
    sharp = _get(me.edges, "use_edge_sharp", len(me.edges), kind=bool)
    old = me.attributes.get("stitcher_side_edge")
    was = _get(old.data, "value", len(me.edges), kind=bool) if old is not None and old.domain == "EDGE" else None
    now = disagreeing(me)
    if was is None and not now.any():
        return 0
    if was is not None:
        sharp &= ~was
    me.edges.foreach_set("use_edge_sharp", sharp | now)
    old = me.attributes.get("stitcher_side_edge")
    if old is not None:
        me.attributes.remove(old)
    me.attributes.new("stitcher_side_edge", "BOOLEAN", "EDGE").data.foreach_set("value", now)
    if hasattr(me, "use_auto_smooth") and now.any() and not me.use_auto_smooth:
        me.use_auto_smooth, me.auto_smooth_angle = True, math.pi
    return int(now.sum())
