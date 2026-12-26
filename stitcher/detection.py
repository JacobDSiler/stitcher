"""Find pattern outlines, their corners, and the segments between them."""

import numpy as np

from . import identity, properties


def _get(collection, name, count, dtype):
    out = np.zeros(count, dtype=dtype)
    collection.foreach_get(name, out)
    return out


def boundary_loops(obj):
    """Trace every open edge of the mesh into ordered outlines.

    Returns dicts: ``verts`` (indices in order), ``closed``, and ``turns``
    (the angle turned at each vertex, in radians). Angles are measured on
    the flat pattern (UVs) when there is one, because a draped edge bends
    where the pattern itself is straight.
    """
    mesh = obj.data
    n_loops = len(mesh.loops)
    if n_loops == 0:
        return []

    loop_edge = _get(mesh.loops, "edge_index", n_loops, np.int32)
    loop_vert = _get(mesh.loops, "vertex_index", n_loops, np.int32)
    starts = _get(mesh.polygons, "loop_start", len(mesh.polygons), np.int32)
    totals = _get(mesh.polygons, "loop_total", len(mesh.polygons), np.int32)
    following = np.arange(1, n_loops + 1, dtype=np.int64)
    following[starts + totals - 1] = starts

    open_loops = np.flatnonzero(
        np.bincount(loop_edge, minlength=len(mesh.edges))[loop_edge] == 1
    )
    if len(open_loops) == 0:
        return []
    ends = following[open_loops]
    va, vb = loop_vert[open_loops].tolist(), loop_vert[ends].tolist()

    flat = None
    layer = mesh.uv_layers.active
    if layer is not None and len(layer.data) == n_loops:
        uv = np.zeros(n_loops * 2, dtype=np.float32)
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2).astype(np.float64)
        if np.ptp(uv, axis=0).min() > 1e-9:
            flat = (uv[open_loops], uv[ends])
    if flat is None:
        co = np.zeros(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)
        flat = (co[va], co[vb])
    pa, pb = flat
    tolerance = 1e-5 * float(np.ptp(pa, axis=0).max() or 1.0)

    at_vertex = {}
    for e, (a, b) in enumerate(zip(va, vb)):
        at_vertex.setdefault(a, []).append(e)
        at_vertex.setdefault(b, []).append(e)

    used = [False] * len(va)

    def walk(edge, vertex):
        """Follow the outline from ``vertex`` along ``edge``."""
        verts, edges = [vertex], []
        while True:
            used[edge] = True
            edges.append(edge)
            vertex = vb[edge] if va[edge] == vertex else va[edge]
            verts.append(vertex)
            around = at_vertex[vertex]
            if vertex == verts[0] or len(around) != 2:
                return verts, edges
            edge = around[0] if around[1] == edge else around[1]
            if used[edge]:
                return verts, edges

    traced = []
    # Outlines that end, or meet others, start at those points...
    for vertex, around in at_vertex.items():
        if len(around) != 2:
            for edge in around:
                if not used[edge]:
                    traced.append(walk(edge, vertex))
    # ...everything left is a simple closed ring.
    for edge in range(len(va)):
        if not used[edge]:
            traced.append(walk(edge, va[edge]))

    out = []
    for verts, edges in traced:
        closed = verts[0] == verts[-1] and len(verts) > 3
        # Follow the winding of the faces, so neighbours run opposite ways.
        if va[edges[0]] != verts[0]:
            verts, edges = verts[::-1], edges[::-1]
        if closed:
            verts = verts[:-1]
        first, last = [], []
        for v, e in zip(verts, edges):
            forward = va[e] == v
            first.append(pa[e] if forward else pb[e])
            last.append(pb[e] if forward else pa[e])
        first, last = np.array(first), np.array(last)
        step = last - first
        step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-12)
        before = np.roll(step, 1, axis=0)
        turns = np.arccos(np.clip((before * step).sum(axis=1), -1.0, 1.0))
        # Moving onto another pattern piece always starts a new segment.
        jump = np.linalg.norm(np.roll(last, 1, axis=0) - first, axis=1) > tolerance
        turns[jump] = np.pi
        if not closed:
            turns = np.append(turns, np.pi)
            turns[0] = np.pi
        out.append({"verts": verts, "closed": closed, "turns": turns})

    out.sort(key=lambda loop: min(loop["verts"]))
    return out


def store_loops(scene, objects):
    """Replace the stored outlines of ``objects``. Segments are untouched."""
    props = scene.stitcher
    names = {o.name for o in objects}
    for i in reversed(range(len(props.object_boundaries))):
        if props.object_boundaries[i].object_name in names:
            props.object_boundaries.remove(i)
    result = {}
    for obj in objects:
        loops = boundary_loops(obj)
        result[obj.name] = loops
        if not loops:
            continue
        uids = identity.read_uids(obj)
        bounds = props.object_boundaries.add()
        bounds.object_name = obj.name
        for k, data in enumerate(loops):
            loop = bounds.loops.add()
            loop.loop_id = k
            loop.is_closed = data["closed"]
            loop.edge_count = len(data["verts"]) - (0 if data["closed"] else 1)
            properties.fill_vertices(loop.vertices, obj, data["verts"], uids)
    props.has_detection_data = len(props.object_boundaries) > 0
    relocate_points(props)
    return result


def relocate_points(props):
    """Re-home segment points after outlines change; drop the ones sewn shut."""
    where = {}
    for bounds in props.object_boundaries:
        for loop in bounds.loops:
            for v in loop.vertices:
                where[(bounds.object_name, v.uid)] = loop.loop_id
    for i in reversed(range(len(props.seam_points))):
        point = props.seam_points[i]
        loop_id = where.get((point.object_name, point.uid))
        if loop_id is None:
            props.seam_points.remove(i)
        else:
            point.loop_id = loop_id


def add_point(props, object_name, loop_id, ref):
    point = props.seam_points.add()
    point.object_name = object_name
    point.loop_id = loop_id
    point.uid = ref.uid
    point.vertex_index = ref.vertex_index
    point.world_co = ref.world_co
    return point


def find_corners(context, objects=None, found=None):
    """Put segment points at the corners of ``objects`` (default: all)."""
    import bpy

    props = context.scene.stitcher
    names = properties.tracked_names(props) if objects is None else {o.name for o in objects}
    for i in reversed(range(len(props.seam_points))):
        if props.seam_points[i].object_name in names:
            props.seam_points.remove(i)
    threshold = props.corner_angle_threshold
    for bounds in props.object_boundaries:
        if bounds.object_name not in names:
            continue
        obj = bpy.data.objects.get(bounds.object_name)
        if obj is None:
            continue
        loops = found[bounds.object_name] if found else boundary_loops(obj)
        for loop, data in zip(bounds.loops, loops):
            for position in np.flatnonzero(data["turns"] > threshold).tolist():
                add_point(props, bounds.object_name, loop.loop_id, loop.vertices[position])
    rebuild_segments(context.scene)


def rebuild_segments(scene):
    """Cut the outlines into segments.

    Outlines are cut at the segment points and at both ends of every sewing.
    So sewing part of a side leaves the rest of that side as its own segment,
    and deleting the sewing makes the side whole again.
    """
    import bpy

    props = scene.stitcher
    keep = {r.segment_id for p in scene.sew_pairs for g in (p.group_a, p.group_b) for r in g}
    for i in reversed(range(len(props.seam_segments))):
        if props.seam_segments[i].segment_id not in keep:
            props.seam_segments.remove(i)
    taken, seam_ends = set(), set()
    for seg in props.seam_segments:
        run = [v.uid for v in seg.vertices]
        taken.update(frozenset(e) for e in zip(run, run[1:]))
        seam_ends.update((run[0], run[-1]) if run else ())

    for bounds in props.object_boundaries:
        obj = bpy.data.objects.get(bounds.object_name)
        if obj is None:
            continue
        uids = identity.read_uids(obj)
        for loop in bounds.loops:
            refs = [(v.uid, v.vertex_index) for v in loop.vertices]
            n = len(refs)
            marked = seam_ends | {
                p.uid for p in props.seam_points
                if p.object_name == bounds.object_name and p.loop_id == loop.loop_id
            }
            cuts = [i for i, (uid, _) in enumerate(refs) if uid in marked]
            if loop.is_closed:
                cuts = cuts or [0]
                spans = [
                    [(a + k) % n for k in range(((b - a) % n or n) + 1)]
                    for a, b in zip(cuts, cuts[1:] + cuts[:1])
                ]
            else:
                cuts = sorted({0, n - 1, *cuts})
                spans = [list(range(a, b + 1)) for a, b in zip(cuts, cuts[1:])]
            for span in spans:
                edges = (frozenset((refs[i][0], refs[j][0])) for i, j in zip(span, span[1:]))
                if all(e in taken for e in edges):
                    continue
                properties.add_segment(
                    props, obj, [refs[i][1] for i in span], uids, loop.loop_id
                )
    from . import drawing

    drawing.tag_dirty()


def detect_boundaries(context, objects):
    """Start fresh for ``objects``. Other garments keep their seams."""
    scene = context.scene
    properties.follow_renames(scene)
    names = {o.name for o in objects}
    deleted = {n for n in properties.tracked_names(scene.stitcher) if scene.objects.get(n) is None}
    properties.clear_objects(scene, names | deleted)
    identity.ensure_uids(scene, objects)
    found = store_loops(scene, objects)
    for obj in objects:
        if found[obj.name]:
            obj["stitcher_name"] = obj.name
    find_corners(context, objects, found)
    return sum(len(loops) for loops in found.values())
