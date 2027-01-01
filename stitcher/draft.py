"""Patterns made from nothing: outlines to cloth, holes and darts in what is there.

Places here are metres on the flat sheet as a garment counts them (``local + centre``).
A drawn garment has the same attributes as one from MD, so everything after it, from
sewing to baking, is the same.
"""

import math
import re
from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np
from mathutils.geometry import delaunay_2d_cdt

from . import detection, drape, flat, identity, linalg, properties, reshape, stitching
from .cloth.pieces import _where
from .mirror import Refused, layout

ROUND = 0.5522847  # handles of a quarter circle
MOST = 60000  # points in one pattern
STAND = "stitcher_stand"  # on the object: where the sheet stands in the world


@dataclass
class Node:
    """A point of a drawn outline, with its handles as Blender's curves have them."""

    at: np.ndarray
    before: np.ndarray = field(default_factory=lambda: np.zeros(2))
    after: np.ndarray = field(default_factory=lambda: np.zeros(2))

    @property
    def round(self):
        """Is the outline smooth here?"""
        a, b = np.linalg.norm(self.before), np.linalg.norm(self.after)
        return a > 1e-6 and b > 1e-6 and float(self.before @ self.after) < -0.98 * a * b

    def mirrored(self, x):
        """Over an upright line, and passed the other way round."""
        flip = np.array([-1.0, 1.0])
        return Node(self.at * flip + (2 * x, 0), self.after * flip, self.before * flip)


def rectangle(a, b):
    (x0, y0), (x1, y1) = np.minimum(a, b), np.maximum(a, b)
    return [Node(np.array(p, float)) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def ellipse(a, b):
    middle, half = (np.asarray(a) + b) / 2, np.abs(np.asarray(b, float) - a) / 2
    out = []
    for way in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        along = np.array([-way[1], way[0]]) * half * ROUND
        out.append(Node(middle + np.array(way) * half, -along, along))
    return out


def whole(nodes, x):
    """Half an outline, from the fold line at ``x`` and back to it, made whole."""
    first, last = nodes[0], nodes[-1]
    flip = np.array([-1.0, 1.0])
    ends = (Node(np.array([x, first.at[1]]), first.after * flip, first.after),
            Node(np.array([x, last.at[1]]), last.before, last.before * flip))
    return [ends[0], *nodes[1:-1], ends[1], *(n.mirrored(x) for n in nodes[-2:0:-1])]


def needed(nodes):
    """The nodes without those in the middle of a straight line."""
    out = []
    for before, n, after in zip([nodes[-1], *nodes[:-1]], nodes, [*nodes[1:], nodes[0]]):
        bent = any(np.any(h) for h in (before.after, n.before, n.after, after.before))
        a, b = n.at - before.at, after.at - n.at
        if bent or abs(a[0] * b[1] - a[1] * b[0]) > 1e-3 * np.linalg.norm(a) * np.linalg.norm(b) or a @ b < 0:
            out.append(n)
    return out


def stretch(a, b, spacing=None):
    """Points from one node to the next, both included."""
    if not (np.any(a.after) or np.any(b.before)):
        fine = np.stack([a.at, b.at])
    else:
        t = np.linspace(0, 1, 65)[:, None]
        p = a.at, a.at + a.after, b.at + b.before, b.at
        fine = (1 - t) ** 3 * p[0] + 3 * t * (1 - t) ** 2 * p[1] + 3 * t ** 2 * (1 - t) * p[2] + t ** 3 * p[3]
    if spacing is None:
        return fine
    return evenly(fine, spacing)


def evenly(line, spacing):
    """A line again, as steps of about this length."""
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.linspace(0, arc[-1], max(1, round(arc[-1] / spacing)) + 1)
    return np.stack([np.interp(at, arc, line[:, k]) for k in (0, 1)], 1)


def outline(nodes, spacing=None):
    """A closed outline: (points, which of them are the nodes)."""
    parts, ends = [], []
    for a, b in zip(nodes, nodes[1:] + nodes[:1]):
        ends.append(sum(len(p) for p in parts))
        parts.append(stretch(a, b, spacing)[:-1])
    return np.concatenate(parts), np.array(ends)


def area(points):
    q = np.roll(points, -1, 0)
    return float((points[:, 0] * q[:, 1] - q[:, 0] * points[:, 1]).sum()) / 2


def crosses(points, closed=True):
    """Does a line cut through itself?"""
    a = points if closed else points[:-1]
    b = np.roll(points, -1, 0) if closed else points[1:]
    n = len(a)
    if n < 3:
        return False
    d = b - a

    def side(k):  # of every edge, for an end of every other
        p = (a, b)[k]
        return d[:, None, 0] * (p[None, :, 1] - a[:, None, 1]) - d[:, None, 1] * (p[None, :, 0] - a[:, None, 0])

    apart = side(0) * side(1) < -1e-18
    both = apart & apart.T
    i = np.arange(n)
    both[i, i] = False
    both[i[:-1], i[1:]] = both[i[1:], i[:-1]] = False
    if closed:
        both[0, -1] = both[-1, 0] = False
    return bool(both.any())


def inside(points, loops):
    """Which points are inside outlines, holes left out."""
    out = np.zeros(len(points), bool)
    for ring in loops:
        a, b = ring, np.roll(ring, -1, 0)
        for part in np.array_split(np.arange(len(points)), max(1, len(points) * len(ring) // 4_000_000)):
            p = points[part]
            over = (a[None, :, 1] > p[:, None, 1]) != (b[None, :, 1] > p[:, None, 1])
            step = b[:, 1] - a[:, 1]
            x = a[:, 0] + (p[:, None, 1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(step == 0, 1, step)
            out[part] ^= (over & (p[:, None, 0] < x)).sum(1) % 2 == 1
    return out


def _clear_of(points, ring, least):
    """Which points are at least so far from a closed line."""
    out = np.ones(len(points), bool)
    a, d = ring, np.roll(ring, -1, 0) - ring
    long = np.maximum((d * d).sum(1), 1e-18)
    for part in np.array_split(np.arange(len(points)), max(1, len(points) * len(ring) // 2_000_000)):
        v = points[part][:, None] - a
        t = np.clip((v * d).sum(2) / long, 0, 1)
        out[part] = (((v - d * t[..., None]) ** 2).sum(2) >= least * least).all(1)
    return out


def fill(loops, spacing, fixed=None, creases=()):
    """Even cloth inside outlines: (points, triangles against the clock). The points of
    the outlines come first, in order, and then the ``fixed`` ones inside; ``creases``
    are pairs of those that must stay edges."""
    border = np.concatenate(loops)
    many = abs(area(loops[0])) / (spacing * spacing * 0.866)
    if many > MOST:
        raise Refused(f"That is a very large piece for cloth this fine ({many / 1000:.0f} thousand points). "
                      "Raise Mesh Size")
    edges, at = [], 0
    for ring in loops:
        i = np.arange(len(ring))
        edges.append(np.column_stack([at + i, at + (i + 1) % len(ring)]))
        at += len(ring)
    known = border if fixed is None or not len(fixed) else np.concatenate([border, fixed])
    if len(creases):
        edges.append(np.asarray(creases))
    low, high = loops[0].min(0), loops[0].max(0)
    rows = np.arange(low[1] + spacing * 0.5, high[1], spacing * 0.866)
    cols = np.arange(low[0] - spacing, high[0] + spacing, spacing)
    # Every other row half a step along, counted from the middle: symmetrical pieces get
    # symmetrical cloth
    cols = cols - cols.mean() + (low[0] + high[0]) / 2
    grid = np.stack([(cols[None] + (np.arange(len(rows))[:, None] % 2) * spacing / 2).ravel(),
                     np.repeat(rows, len(cols))], 1)
    grid = grid[inside(grid, loops)]
    for ring in loops:
        grid = grid[_clear_of(grid, ring, spacing * 0.6)]
    if fixed is not None and len(fixed):
        grid = grid[(np.linalg.norm(grid[:, None] - fixed[None], axis=2) > spacing * 0.6).all(1)]
    points = np.concatenate([known, grid])
    verts, _e, faces, was, _oe, _of = delaunay_2d_cdt(
        [tuple(p) for p in points.tolist()], np.concatenate(edges).tolist(), [], 0, 1e-7)
    if len(verts) > len(points) or any(len(w) > 1 for w in was):
        raise Refused("The outline crosses or touches itself")
    back = np.full(len(verts), -1)
    for k, w in enumerate(was):
        if w:
            back[k] = w[0]
    tris = back[np.array(faces, np.int64).reshape(-1, 3)]
    p = points[tris]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    tris = np.where(signed[:, None] < 0, tris[:, [0, 2, 1]], tris)
    return points, _within(points, tris, np.concatenate(edges[:len(loops)]), loops)


def _within(points, tris, border, loops):
    """The triangles inside outlines. Along an almost straight outline lie hair-thin ones,
    whose own place says nothing, but the inside is one stretch of cloth. The thin ones are
    then shared out with their neighbours."""
    from .operators.retopo_prep import weld_ids

    n = len(points)
    e = np.sort(np.concatenate([tris[:, :2], tris[:, 1:], tris[:, ::2]]), 1)
    key = e[:, 0] * n + e[:, 1]
    walls = np.sort(border, 1)
    walls = walls[:, 0] * n + walls[:, 1]
    whose = np.tile(np.arange(len(tris)), 3)
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    free = ~np.isin(key[order][1:], walls)
    a, b = whose[order][1:][same & free], whose[order][:-1][same & free]
    part = weld_ids(len(tris), [(a, b)])
    p = points[tris]
    size = np.abs((p[:, 1] - p[:, 0])[:, 0] * (p[:, 2] - p[:, 0])[:, 1] - (p[:, 1] - p[:, 0])[:, 1] * (p[:, 2] - p[:, 0])[:, 0])
    within = np.bincount(part, size * inside(p.mean(1), loops))
    tris = tris[part == int(within.argmax())]  # the inside hangs together, holes or not
    e = np.sort(np.concatenate([tris[:, :2], tris[:, 1:], tris[:, ::2]]), 1)
    key, times = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    if not np.array_equal(key[times == 1], np.unique(walls)):
        raise Refused("The cloth can't be laid out to this edge. Try another Mesh Size")
    p = points

    def high(t):
        a, b, c = (p[k] for k in t)
        long = max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c))
        return float((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]) / max(long * long, 1e-18)

    kept = tris.tolist()
    sides = points[tris]
    long = np.max([((sides[:, k] - sides[:, k - 1]) ** 2).sum(1) for k in range(3)], 0)
    a, b = sides[:, 1] - sides[:, 0], sides[:, 2] - sides[:, 0]
    thin = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 0.005 * long
    for t in [kept[k] for k in np.nonzero(thin)[0]]:
        if t not in kept:
            continue
        k = max(range(3), key=lambda k: np.linalg.norm(p[t[(k + 1) % 3]] - p[t[k]]))
        a, c, b = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
        other = next((u for u in kept if u is not t and a in u and c in u), None)
        if other is None:
            continue
        x = next(v for v in other if v not in (a, c))
        new = [[a, x, b], [x, c, b]]
        new = [n if high(n) > 0 else [n[0], n[2], n[1]] for n in new]
        if min(high(n) for n in new) > abs(high(t)):
            kept.remove(t)
            kept.remove(other)
            kept += new
    return np.array(kept)


# -- cloth in the scene ------------------------------------------------------


def new_garment(context):
    """An empty garment, with all that one from MD has."""
    me = bpy.data.meshes.new("Garment")
    me.uv_layers.new(name="UVMap")
    me.uv_layers.new(name="Fabric")
    for name in ("md_pattern", "md_garment"):
        me.attributes.new(name, "INT", "FACE")
    me.attributes.new("md_weld", "INT", "POINT")
    me.attributes.new("md_layout", "FLOAT_VECTOR", "POINT")
    obj = bpy.data.objects.new("Garment", me)
    context.scene.collection.objects.link(obj)
    obj["md_pattern_names"], obj["md_layout_scale"] = [], 1.0
    obj["stitcher_sides"], obj["stitcher_drawn"] = "MD", True
    cloth = bpy.data.materials.new("Cotton")
    cloth.diffuse_color = (0.55, 0.62, 0.72, 1)
    cloth.use_nodes = True
    shader = next((n for n in cloth.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if shader is not None:
        shader.inputs["Base Color"].default_value = cloth.diffuse_color
        shader.inputs["Roughness"].default_value = 0.85
    me.materials.append(cloth)
    return obj


def _weave(obj, garment, number, points, world, tris, reuse=None, faces=None, like=None, moved=()):
    """Write one pattern to the mesh: ``points`` flat, ``world`` in the object's space.
    ``reuse`` has {point: mesh vertex} for what is there already, and ``faces`` the ones it
    takes the place of; those ``moved`` go to their new place. ``number`` can be one for every
    triangle. Returns the mesh vertex of every point."""
    me = obj.data
    if me.users > 1:
        me = obj.data = me.copy()
    reuse = reuse or {}
    scale = flat.scale_of(obj)
    names = {a.name for a in me.attributes}
    slot, group = 0, 0
    if faces is not None and len(faces):
        slot = me.polygons[int(faces[0])].material_index
        if "md_garment" in names:
            group = me.attributes["md_garment"].data[int(faces[0])].value
    if like is not None:  # the same cloth as another pattern
        first = me.polygons[int(_faces_of(obj, garment, like)[0])]
        slot = first.material_index
        if "md_garment" in names:
            group = me.attributes["md_garment"].data[first.index].value
    numbers = np.broadcast_to(number, len(tris)).tolist()
    printed = None  # the print lies on this pattern as it did
    if faces is not None and "Fabric" in me.uv_layers:
        mine = np.nonzero(garment.owner[garment.corners] == numbers[0])[0]
        fabric = reshape._uv(me, "Fabric")[mine]
        flats = layout(garment)[garment.corners[mine]]
        printed = linalg.lstsq(np.column_stack([flats, np.ones(len(flats))]), fabric, rcond=None)[0]
    bm = bmesh.new()
    bm.from_mesh(me)
    uid = bm.verts.layers.int.get(identity.UID_ATTR)
    weld, sheet = bm.verts.layers.int.get("md_weld"), bm.verts.layers.float_vector.get("md_layout")
    who, whose = bm.faces.layers.int.get("md_pattern"), bm.faces.layers.int.get("md_garment")
    uv, fabric = bm.loops.layers.uv[flat.layer_name(obj)], bm.loops.layers.uv.get("Fabric")
    worn = bm.loops.layers.float_vector.get(reshape.WORN)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    top = max((v[weld] for v in bm.verts), default=0) + 1 if weld is not None else 0
    before = set()
    if faces is not None:
        old = [bm.faces[int(f)] for f in faces]
        before = {v for f in old for v in f.verts}
        bmesh.ops.delete(bm, geom=old, context="FACES_ONLY")
    verts, known = [], {}
    if reuse:
        bm.verts.ensure_lookup_table()
        known = {k: bm.verts[v] for k, v in reuse.items()}  # before new ones are made
    for k, (p, w) in enumerate(zip(points, world)):
        if k in known:
            v = known[k]
            if k in moved:
                v.co = w
                if sheet is not None:
                    v[sheet] = (p[0], p[1], 0)
            verts.append(v)
            continue
        v = bm.verts.new(w)
        if weld is not None:
            v[weld] = top + k
        if sheet is not None:
            v[sheet] = (p[0], p[1], 0)
        verts.append(v)
    places = points / scale
    prints = points if printed is None else np.column_stack([points, np.ones(len(points))]) @ printed
    for t, mine in zip(tris.tolist(), numbers):
        f = bm.faces.new([verts[k] for k in t])
        f.material_index = slot
        if who is not None:
            f[who] = mine
        if whose is not None:
            f[whose] = group
        for k, x in zip(t, f.loops):
            x[uv].uv = places[k]
            if fabric is not None:
                x[fabric].uv = prints[k]
            if worn is not None:
                x[worn] = (*points[k], 0.0)
    loose = [e for e in {e for v in before for e in v.link_edges} if not e.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="EDGES")
    gone = [v for v in before if v.is_valid and not v.link_faces]
    bmesh.ops.delete(bm, geom=gone, context="VERTS")
    if uid is not None:
        for k, v in enumerate(verts):
            if k not in reuse:
                v[uid] = 0
    bm.verts.index_update()
    index = np.array([v.index for v in verts])
    del verts, known, before, gone, loose
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    obj["stitcher_split"] = True
    if "stitcher_settled" in obj:
        del obj["stitcher_settled"]
    return index


def _known(context, obj, corners):
    """Let the sewing tools know about new edges. ``corners`` are mesh vertices."""
    scene = context.scene
    identity.ensure_uids(scene, [obj])
    if obj.name in properties.tracked_names(scene.stitcher):
        detection.store_loops(scene, [obj])
        properties.refresh_object_caches(scene.stitcher, obj)
        flat.reread_in_place(obj)
        reshape._change_seam_points(scene, obj, [int(v) for v in corners], True)
        detection.rebuild_segments(scene)
    else:
        detection.detect_boundaries(context, [obj])
        flat.reread_in_place(obj)
        reshape._change_seam_points(scene, obj, [int(v) for v in corners], True)


def stands(context, obj, points):
    """Where a new piece stands in the world: beside the body, laid out as on the sheet."""
    if STAND not in obj:
        middle = (points.min(0) + points.max(0)) / 2
        body = drape.body_parts(context.scene)
        if body is None:
            obj[STAND] = [-middle[0], -0.15, 1.15 - middle[1]]
        else:
            low, high = body[0].min(0), body[0].max(0)
            obj[STAND] = [high[0] + 0.12 - points[:, 0].min(), (low[1] + high[1]) / 2,
                          low[2] + 0.68 * (high[2] - low[2]) - middle[1]]
    x, y, z = obj[STAND]
    return np.column_stack([points[:, 0] + x, np.full(len(points), y), points[:, 1] + z])


def _to_object(obj, world):
    m = np.array(obj.matrix_world.inverted())
    return world @ m[:3, :3].T + m[:3, 3]


def _listed(obj, g, number, name, index):
    """Add a new pattern to what is stored about the garment's patterns."""
    names = list(obj.get("md_pattern_names", []))
    if g is not None:
        names += [g.names[k] for k in range(len(names), number)]
        if flat.PLACE in obj:
            stored = np.zeros((number + 1, 3))
            stored[:g.count] = g.places
            obj[flat.PLACE] = stored.reshape(-1).tolist()
    obj["md_pattern_names"] = [*names, name]
    if "md_pattern_origins" in obj:
        obj["md_pattern_origins"] = [*obj["md_pattern_origins"], int(index.min())]
        obj["md_pattern_indices"] = [*obj.get("md_pattern_indices", []), -1]


def add_pattern(context, obj, nodes, spacing, name="", fold=None):
    """Cloth for a drawn outline: a new pattern of ``obj``. ``fold`` is the line x both
    halves are linked over. Returns the number of the pattern."""
    nodes = needed(nodes)
    points, ends = outline(nodes, spacing)
    turned = area(points) < 0
    if turned:  # against the clock: the right side towards you
        points = points[::-1]
        ends = len(points) - 1 - ends
    if crosses(points):
        raise Refused("The outline crosses itself")
    if abs(area(points)) < 1e-4:
        raise Refused("That is too small for a pattern")
    smooth = [int(e) for e, n in zip(ends, nodes) if n.round]
    ends = [int(e) for e, n in zip(ends, nodes) if not n.round]  # a sewing goes on round a curve
    points, tris = fill([points], spacing)
    names = list(obj.get("md_pattern_names", []))
    g = flat.FlatGarment(obj) if len(obj.data.polygons) else None
    number = max(g.count if g else 0, len(names))
    index = _weave(obj, g, number, points, _to_object(obj, stands(context, obj, points)), tris)
    _listed(obj, g, number, name or f"Piece {number + 1}", index)
    _known(context, obj, index[ends])
    if smooth:  # points on a curve can be taken hold of later, like corners
        g = flat.sheet(context.scene).get(obj.name) or flat.FlatGarment(obj)
        at = np.nonzero(np.isin(g.place_of, index[smooth]) & (g.owner == number))[0]
        reshape._mark(obj, g, at, 1)
        flat.reread_in_place(obj)
    if fold is not None:
        from . import mirror

        mirror.add_link(obj, mirror.over(number, (1.0, 0.0), -fold))
    return number


# -- changing the cloth of a pattern -----------------------------------------


def _faces_of(obj, garment, pattern):
    start = flat._get(obj.data.polygons, "loop_start", len(obj.data.polygons))
    at = np.nonzero(garment.owner[garment.corners] == pattern)[0]
    return np.unique(np.searchsorted(start, at, "right") - 1)


def spacing_of(garment, pattern):
    """How fine the cloth of a pattern is: the usual length of its edges."""
    t = garment.tris[garment.tri_owner == pattern]
    p = garment.local[t]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    size = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    return math.sqrt(max(float(np.median(size)), 1e-10) / 0.866)


def remesh(context, obj, garment, pattern, loops, spacing=None):
    """New cloth inside changed outlines, worn where the old was. Each loop has places of
    the garment (kept, with their sewing) and new points (x, y). Returns {(loop, number):
    mesh vertex} for the new ones."""
    rings, = rework(context, obj, garment, pattern, [loops], [pattern], spacing)
    return {(i, k): int(rings[i][k]) for i, loop in enumerate(loops) for k, item in enumerate(loop)
            if not isinstance(item, (int, np.integer))}


def rework(context, obj, garment, pattern, parts, numbers, spacing=None, moved=None):
    """The same for a pattern that falls into ``parts``, each a list of loops, the outer one
    first, with the pattern ``numbers`` they get. ``moved``: {place: where it goes now}.
    Returns the mesh vertex of every loop's points, per part."""
    flats, moved = layout(garment), moved or {}
    line = reshape.Outline(garment, pattern, context.scene.stitcher)
    marks = reshape.marks_of(garment)
    spacing = spacing or spacing_of(garment, pattern)
    old = garment.tris[garment.tri_owner == pattern]
    a, b = flats[old[:, 1]] - flats[old[:, 0]], flats[old[:, 2]] - flats[old[:, 0]]
    turned = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()) < 0  # wrong side up on the sheet
    edges = np.unique(np.sort(np.concatenate([old[:, :2], old[:, 1:], old[:, ::2]]), 1), axis=0)
    inner, left = line.inner, np.ones(len(line.inner), bool)
    points, tris, who, kept, shifted, marked, where, base = [], [], [], {}, set(), {}, [], 0
    for loops, number in zip(parts, numbers):
        rings, starts, at = [], [], base
        for loop in loops:
            ring = []
            for item in loop:
                if isinstance(item, (int, np.integer)):
                    item = int(item)
                    kept[at] = int(garment.place_of[item])
                    if item in moved:
                        shifted.add(at)
                    if marks[item]:
                        marked[at] = float(marks[item])
                    ring.append(moved.get(item, flats[item]))
                else:
                    ring.append(np.asarray(item, float))
                at += 1
            starts.append((at - len(loop), at))
            rings.append(np.array(ring))
        creases, mine = [], inner[:0]
        if len(inner):  # sewing across the piece, such as a pocket: stays as it is
            here = inside(flats[inner], rings)
            mine, left = inner[here], left & ~here
            spot = {int(p): at + k for k, p in enumerate(mine)}
            e = edges[np.isin(edges, mine).all(1)]
            creases = [(spot[int(u)] - base, spot[int(v)] - base) for u, v in e]
            kept.update({spot[int(p)]: int(garment.place_of[p]) for p in mine})
        new, t = fill(rings, spacing, flats[mine] if len(mine) else None, creases)
        points.append(new)
        tris.append(t + base)
        who.append(np.full(len(t), number))
        where.append(starts)
        base += len(new)
    if left.any():
        raise Refused("There is sewing in that place. Delete it first, with Edit Sewing")
    if len(set(kept.values())) != len(kept):
        raise Refused(f"{garment.names[pattern]} is sewn to itself, so its cloth can't be cut now")
    points, tris = np.concatenate(points), np.concatenate(tris)
    if turned:
        tris = tris[:, [0, 2, 1]]
    shared = np.bincount(garment.place_of, minlength=len(obj.data.vertices))
    shifted = {k for k in shifted if shared[kept[k]] == 1}  # what is joined stays with its seam
    co = flat._get(obj.data.vertices, "co", len(obj.data.vertices), 3, np.float32).astype(np.float64)
    which, share, _far = _where(points, flats, old)
    share = np.clip(share, 0, 1)
    share /= share.sum(1, keepdims=True)
    local = np.einsum("ij,ijk->ik", share, co[garment.place_of[old[which]]])
    index = _weave(obj, garment, np.concatenate(who), points, local, tris, kept, _faces_of(obj, garment, pattern),
                   moved=shifted)
    if marked:  # points on curves, and corners taken away
        new = flat.FlatGarment(obj)
        for value in set(marked.values()):
            those = index[[k for k, v in marked.items() if v == value]]
            reshape._mark(obj, new, np.nonzero(np.isin(new.place_of, those) & np.isin(new.owner, numbers))[0], value)
    return [[index[a:b] for a, b in starts] for starts in where]


def _sewn_places(scene, garment, pattern):
    """Places of a pattern where there is sewing."""
    out = set()
    for pair in properties.pairs_of(scene, bpy.data.objects[garment.name]):
        for ref in (*pair.group_a, *pair.group_b):
            seg = properties.resolve_segment_ref(scene.stitcher, ref.segment_id)
            for run in garment.runs([v.vertex_index for v in seg.vertices]) if seg else ():
                run = run[run >= 0]
                if len(run) and garment.owner[run[0]] == pattern:
                    out.update(frozenset(e) for e in zip(run.tolist(), run[1:].tolist()))
    return out


def cut_hole(context, obj, garment, pattern, nodes):
    """An opening inside a pattern."""
    spacing = spacing_of(garment, pattern)
    long = float(np.linalg.norm(np.diff(outline(nodes)[0], axis=0), axis=1).sum())
    points, ends = outline(nodes, min(spacing, long / 12))
    if crosses(points):
        raise Refused("The outline crosses itself")
    line = reshape.Outline(garment, pattern)
    flats = layout(garment)
    rings = [flats[r] for r in line.runs]
    if not (inside(points, rings).all() and all(_clear_of(points, r, spacing * 0.3).all() for r in rings)):
        raise Refused(f"A hole must lie inside {garment.names[pattern]}, clear of its edges. "
                      "To draw a new piece instead, start outside")
    new = remesh(context, obj, garment, pattern, [*_outer_first(garment, line), list(points)])
    last = len(line.runs)
    _known(context, obj, [new[last, int(k)] for k, n in zip(ends, nodes) if not n.round])
    smooth = [new[last, int(k)] for k, n in zip(ends, nodes) if n.round]
    if smooth:
        g = flat.FlatGarment(obj)
        reshape._mark(obj, g, np.nonzero(np.isin(g.place_of, smooth) & (g.owner == pattern))[0], 1)
        flat.reread_in_place(obj)


def _outer_first(garment, line):
    order = sorted(range(len(line.runs)), key=lambda i: -abs(area(garment.local[line.runs[i]])))
    return [line.runs[i].tolist() for i in order]


def dart_at(garment, line, spot, width):
    """Where a dart of this width opens on an edge: (run, its arc, from, to, middle, the
    way in), all in metres along the run. Refuses what does not fit."""
    a, b, t = spot
    flats = layout(garment)
    for i, run in enumerate(line.runs):
        at = np.nonzero(run == a)[0]
        if len(at) and run[(at[0] + 1) % len(run)] == b:
            break
    else:
        raise Refused("Click an edge of a pattern")
    k = int(at[0])
    ring = flats[run]
    step = np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1)
    arc = np.concatenate([[0], np.cumsum(step)])
    here = arc[k] + step[k] * t
    long = arc[-1]
    marks = arc[line.points[i]]
    before = float(((here - marks) % long).min())
    after = float(((marks - here) % long).min())
    if min(before, after) < width / 2 + 0.002:
        raise Refused(f"There is no room for a {width * 100:.1f} cm dart that close to a corner"
                      if before + after > width + 0.004 else f"This edge is shorter than a {width * 100:.1f} cm dart")
    middle = flats[a] + (flats[b] - flats[a]) * t
    along = _on_arc(ring, arc, here + width / 2) - _on_arc(ring, arc, here - width / 2)
    along /= max(np.linalg.norm(along), 1e-12)
    into = np.array([-along[1], along[0]])
    if not inside((middle + into * 1e-3)[None], [flats[r] for r in line.runs])[0]:
        into = -into
    return run, arc, here - width / 2, here + width / 2, middle, into


def _on_arc(ring, arc, s):
    s = s % arc[-1]
    k = min(int(np.searchsorted(arc, s, "right")) - 1, len(ring) - 1)
    t = (s - arc[k]) / max(arc[k + 1] - arc[k], 1e-12)
    return ring[k] + (ring[(k + 1) % len(ring)] - ring[k]) * t


def cut_dart(context, obj, garment, pattern, spot, width, tip, sew=True):
    """Take a wedge out of an edge and sew its two sides together."""
    scene = context.scene
    line = reshape.Outline(garment, pattern, scene.stitcher)
    run, arc, low, high, _middle, _into = dart_at(garment, line, spot, width)
    flats, spacing = layout(garment), spacing_of(garment, pattern)
    ring, long, n = flats[run], arc[-1], len(run)
    ends = _on_arc(ring, arc, low), _on_arc(ring, arc, high)
    tip = np.asarray(tip, float)
    legs = [evenly(np.stack([e, tip]), spacing) for e in ends]
    count = max(len(leg) for leg in legs)  # as many points on both, so they join cleanly
    legs = [e + (tip - e) * np.linspace(0, 1, count)[:, None] for e in ends]
    others = [flats[r] for r in line.runs]
    if not inside(np.concatenate([leg[1:] for leg in legs]), others).all():
        raise Refused("The dart reaches past the pattern")
    # Outline points outside the opening stay; those too near to its ends make way
    s = arc[:-1]
    near = 0.35 * spacing
    keep = ((s - high) % long) < (low - high) % long
    corner = np.zeros(n, bool)
    i = next(i for i, r in enumerate(line.runs) if r is run)
    corner[line.points[i]] = True
    close = np.minimum((s - high) % long, (low - s) % long) < near
    keep &= corner | ~close
    sewn = _sewn_places(scene, garment, pattern)
    lost = np.nonzero(~keep)[0].tolist()
    touched = {frozenset((int(run[k]), int(run[(k + d) % n]))) for k in lost for d in (-1, 1)}
    if not lost:  # it opens between two points
        k = int(np.searchsorted(arc, low % long, "right")) - 1
        touched = {frozenset((int(run[k]), int(run[(k + 1) % n])))}
    if touched & sewn:
        raise Refused("That edge is sewn. Delete the sewing first, with Edit Sewing, and sew again after the dart")
    first = int(np.argmin(np.where(keep, (s - high) % long, np.inf)))
    order = [k % n for k in range(first, first + n) if keep[k % n]]
    loop = [int(run[k]) for k in order]
    start = len(loop)
    loop += [*legs[0], *legs[1][-2::-1]]
    loops = [loop if r is run else r.tolist() for r in line.runs]
    loops.sort(key=lambda r: -abs(area(np.array([flats[x] if isinstance(x, int) else x for x in r]))))
    which = next(k for k, r in enumerate(loops) if r is loop)
    new = remesh(context, obj, garment, pattern, loops)
    one = [new[which, start + k] for k in range(count)]
    two = [new[which, start + 2 * (count - 1) - k] for k in range(count)]
    _known(context, obj, [one[0], one[-1], two[0]])
    if sew:
        uids = identity.read_uids(obj)
        ids = [[properties.add_segment(scene.stitcher, obj, side, uids).segment_id] for side in (one, two)]
        stitching.create_pair(scene, *ids, flips=[[False], [False]])
        detection.rebuild_segments(scene)
        flat.touch()


def set_fineness(context, obj, garment, pattern, spacing):
    """The same pattern, in finer or coarser cloth. Its edges stay, with their sewing."""
    line = reshape.Outline(garment, pattern, context.scene.stitcher)
    remesh(context, obj, garment, pattern, _outer_first(garment, line), spacing)
    _known(context, obj, [])


def duplicate(context, obj, garment, pattern, linked=False):
    """The same pattern again, in a free place on the sheet: a back from a front. ``linked``:
    they change together from now on. Returns its number."""
    from . import mirror

    g = garment
    line = reshape.Outline(g, pattern, context.scene.stitcher)
    mine = np.nonzero(g.owner == pattern)[0]
    here = g.on_sheet(mine) * g.unit - g.offset
    low, high = here.min(0), here.max(0)
    boxes = []
    for p in np.nonzero(g.used)[0]:
        there = g.on_sheet(np.nonzero(g.owner == p)[0]) * g.unit - g.offset
        boxes.append((there.min(0), there.max(0)))
    step = np.array([high[0] - low[0] + 0.04, 0.0])
    while any((low + step < b + 0.02).all() and (high + step > a - 0.02).all() for a, b in boxes):
        step[0] += 0.02
    points = here + step
    tris = np.searchsorted(mine, g.tris[g.tri_owner == pattern])
    ends = np.searchsorted(mine, np.unique(np.concatenate([np.asarray(r)[k] for r, k in zip(line.runs, line.points)])))
    marks = reshape.marks_of(g)[mine]
    ends = ends[marks[ends] == 0]  # a sewing goes on round a curve
    number = max(g.count, len(obj.get("md_pattern_names", [])))
    base, k = re.sub(r" Copy( \d+)?$", "", g.names[pattern]), 1
    while (name := f"{base} Copy" + f" {k}" * (k > 1)) in g.names:
        k += 1
    index = _weave(obj, g, number, points, _to_object(obj, stands(context, obj, points)), tris, like=pattern)
    _listed(obj, g, number, name, index)
    _known(context, obj, index[ends])
    if marks.any():
        new = flat.sheet(context.scene).get(obj.name) or flat.FlatGarment(obj)
        for value in np.unique(marks[marks != 0]):
            reshape._mark(obj, new, np.nonzero(np.isin(new.place_of, index[marks == value]) & (new.owner == number))[0],
                          int(value))
        flat.reread_in_place(obj)
    turn = g.matrices()[0][pattern] * g.unit
    first = layout(g)[mine[0]]
    way = mirror.Link(pattern, number, turn, points[0] - turn @ first)
    for link in mirror.links_of(obj):
        if link.a == link.b == pattern:  # its own halves
            whole = way.back().then(link).then(way)
            mirror.add_link(obj, mirror.Link(number, number, whole.turn, whole.shift))
    if linked:
        mirror.add_link(obj, way)
    return number


def delete_patterns(context, obj, patterns):
    """Take patterns away, with their sewing and links. Returns whether any are left."""
    from . import mirror

    scene = context.scene
    g = flat.FlatGarment(obj)
    props = scene.stitcher
    faces = np.concatenate([_faces_of(obj, g, p) for p in patterns])
    mine = set(g.place_of[np.isin(g.owner, list(patterns))].tolist())
    others = set(g.place_of[~np.isin(g.owner, list(patterns)) & g.used[g.owner]].tolist())
    if not others:
        properties.clear_objects(scene, {obj.name})
        flat.selected.difference_update({(obj.name, p) for p in range(g.count)})
        bpy.data.objects.remove(obj)
        flat.touch()
        return False
    lost = mine - others
    for i in reversed(range(len(scene.sew_pairs))):
        pair = scene.sew_pairs[i]
        segs = [properties.resolve_segment_ref(props, r.segment_id) for r in (*pair.group_a, *pair.group_b)]
        if any(s is not None and s.object_name == obj.name
               and any(v.vertex_index in lost for v in s.vertices) for s in segs):
            scene.sew_pairs.remove(i)
    mirror.unlink(obj, patterns)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[int(f)] for f in faces], context="FACES")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    flat.selected.difference_update({(obj.name, p) for p in patterns})
    if obj.name in properties.tracked_names(props):
        detection.store_loops(scene, [obj])
        properties.refresh_object_caches(props, obj)
        detection.rebuild_segments(scene)
    flat.reread_in_place(obj)
    return True
