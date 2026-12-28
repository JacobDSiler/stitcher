"""Positions anywhere along an outline, not just at its vertices.

A position is a float: 3.25 is a quarter of the way from vertex 3 to vertex
4. A stretch is a start, plus a signed distance travelled along the outline.
Nothing here changes the mesh until ``materialize`` is called.
"""

from bisect import bisect_right
from dataclasses import dataclass

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from . import detection, identity, properties
from .flat import Line, Spot

# Closer to a vertex than this share of an edge: use the vertex itself.
SNAP_TO_VERTEX = 0.03


class Outline:
    def __init__(self, object_name, loop):
        self.object_name = object_name
        self.loop_id = loop.loop_id
        self.closed = loop.is_closed
        self.points = [Vector(v.world_co) for v in loop.vertices]
        self.uids = [v.uid for v in loop.vertices]
        self.indices = [v.vertex_index for v in loop.vertices]
        self.flat = None  # places on the 2D sheet, filled in by the picker
        self.count = len(self.points)
        self.arc = [0.0]
        for i in range(self.count if self.closed else self.count - 1):
            step = (self.points[(i + 1) % self.count] - self.points[i]).length
            self.arc.append(self.arc[-1] + step)
        self.total = self.arc[-1]

    @property
    def key(self):
        return self.object_name, self.loop_id

    def distance(self, position):
        """Length along the outline from vertex 0."""
        i = min(int(position), len(self.arc) - 2)
        return self.arc[i] + (self.arc[i + 1] - self.arc[i]) * (position - i)

    def position(self, distance):
        """The reverse of ``distance``. Wraps on closed outlines."""
        if self.closed and self.total > 0:
            distance %= self.total
        distance = min(max(distance, 0.0), self.total)
        i = min(max(bisect_right(self.arc, distance) - 1, 0), len(self.arc) - 2)
        step = self.arc[i + 1] - self.arc[i]
        return i + ((distance - self.arc[i]) / step if step > 0 else 0.0)

    def point(self, position):
        i = min(int(position), len(self.arc) - 2)
        return self.points[i].lerp(self.points[(i + 1) % self.count], position - i)

    def spot(self, position):
        """``point``, with its place on the 2D sheet."""
        spot = Spot(self.point(position))
        if self.flat is not None:
            i = min(int(position), len(self.arc) - 2)
            a, b = self.flat[i], self.flat[(i + 1) % self.count]
            spot.flat = a + (b - a) * (position - i)
        return spot

    def clamp_travel(self, start, travel):
        """Keep a stretch on the outline, and at most once round it."""
        if self.closed:
            return min(max(travel, -self.total), self.total)
        here = self.distance(start)
        return min(max(travel, -here), self.total - here)

    def follow(self, start, travel, position):
        """Travel after the mouse moved to ``position``.

        Always takes the short way from where the mouse last was, so the
        direction is whichever way the user drags, including back again.
        """
        step = self.distance(position) - self.distance(start) - travel
        if self.closed and self.total > 0:
            step = (step + self.total / 2) % self.total - self.total / 2
        return self.clamp_travel(start, travel + step)

    def polyline(self, start, travel):
        """World points along the stretch, ends included."""
        begin = self.distance(start)
        end = begin + travel
        low, high = min(begin, end), max(begin, end)
        inner = []
        turns = (-1, 0, 1) if self.closed else (0,)
        for turn in turns:
            for i, a in enumerate(self.arc[: self.count]):
                d = a + turn * self.total
                if low + 1e-9 < d < high - 1e-9:
                    inner.append((d, i))
        inner.sort(key=lambda item: item[0], reverse=travel < 0)
        first, last = self.spot(start), self.spot(self.position(end))
        line = Line([self.point(start), *(self.points[i] for _d, i in inner), self.point(self.position(end))])
        if self.flat is not None:
            line.flat = np.array([first.flat, *(self.flat[i] for _d, i in inner), last.flat])
        return line


@dataclass
class Stretch:
    outline: Outline
    start: float
    travel: float

    @property
    def length(self):
        return abs(self.travel)

    @property
    def end(self):
        o = self.outline
        return o.position(o.distance(self.start) + self.travel)

    def polyline(self):
        return self.outline.polyline(self.start, self.travel)


def all_outlines(props):
    return {
        (bounds.object_name, loop.loop_id): Outline(bounds.object_name, loop)
        for bounds in props.object_boundaries
        for loop in bounds.loops
        if len(loop.vertices) > 1
    }


def stretch_of_segment(outlines, segment):
    """Find where an existing segment lies on today's outlines, or None."""
    uids = [v.uid for v in segment.vertices]
    if len(uids) < 2:
        return None
    for outline in outlines.values():
        if outline.object_name != segment.object_name or uids[0] not in outline.uids:
            continue
        i = outline.uids.index(uids[0])
        n = outline.count
        for step in (1, -1):
            walked = [(i + step * k) for k in range(len(uids))]
            if not outline.closed and not all(0 <= w < n for w in walked):
                continue
            if [outline.uids[w % n] for w in walked] == uids:
                length = sum(
                    (outline.points[b % n] - outline.points[a % n]).length
                    for a, b in zip(walked, walked[1:])
                )
                return Stretch(outline, float(i), step * length)
    return None


def _split_edges(scene, obj, splits):
    """Put new vertices on open edges.

    ``splits`` is {(uid_a, uid_b): [fractions from a, rising]}. Returns the
    new uids in the same shape. UVs are interpolated and triangles stay
    triangles.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    layer = bm.verts.layers.int[identity.UID_ATTR]
    by_uid = {v[layer]: v for v in bm.verts}
    created, triangles = {}, set()
    for (ua, ub), fractions in splits.items():
        near, far = by_uid[ua], by_uid[ub]
        done, new = 0.0, []
        for f in fractions:
            edge = bm.edges.get((near, far))
            triangles.update(face for face in edge.link_faces if len(face.verts) == 3)
            _edge, vert = bmesh.utils.edge_split(edge, near, (f - done) / (1.0 - done))
            vert[layer] = identity.reserve(scene, 1)
            new.append(vert[layer])
            near, done = vert, f
        created[(ua, ub)] = new
    faces = [f for f in triangles if f.is_valid and len(f.verts) > 3]
    if faces:
        bmesh.ops.triangulate(bm, faces=faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    obj["stitcher_split"] = True

    # Segments that ran along a split edge now pass through the new vertices.
    props = scene.stitcher
    uids = identity.read_uids(obj)
    index_of = identity.index_map(obj)
    for seg in props.seam_segments:
        if seg.object_name != obj.name:
            continue
        old = [v.uid for v in seg.vertices]
        run = old[:1]
        for a, b in zip(old, old[1:]):
            run += created.get((a, b)) or reversed(created.get((b, a), ()))
            run.append(b)
        if len(run) != len(old):
            seg.vertices.clear()
            properties.fill_vertices(seg.vertices, obj, [index_of[u] for u in run], uids)
    return created


def split_edges(scene, obj, splits):
    """``_split_edges``, with the stored outlines and seams brought up to date."""
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    created = _split_edges(scene, obj, splits)
    if obj.name in properties.tracked_names(scene.stitcher):
        detection.store_loops(scene, [obj])
        properties.refresh_object_caches(scene.stitcher, obj)
    return created


def materialize(context, stretches):
    """Give every stretch real end vertices, splitting edges where needed.

    Returns one list of uids per stretch, in the direction it was drawn.
    """
    scene = context.scene
    cuts = {}  # outline key -> {edge index: set of fractions}
    ends = []
    for s in stretches:
        pair = []
        for position in (s.start, s.end):
            i = int(position)
            f = position - i
            if f < SNAP_TO_VERTEX:
                f = 0.0
            elif f > 1 - SNAP_TO_VERTEX:
                i, f = i + 1, 0.0
            i %= s.outline.count
            if f:
                known = cuts.setdefault(s.outline.key, {}).setdefault(i, [])
                close = [k for k in known if abs(k - f) < SNAP_TO_VERTEX]
                f = close[0] if close else f
                if not close:
                    known.append(f)
            pair.append((i, f))
        ends.append(pair)

    new = {}
    outlines = {s.outline.key: s.outline for s in stretches}
    for name in sorted({key[0] for key in cuts}):
        splits, where = {}, {}
        for key, edges in cuts.items():
            if key[0] != name:
                continue
            o = outlines[key]
            for i, fractions in edges.items():
                pair = (o.uids[i], o.uids[(i + 1) % o.count])
                splits[pair] = sorted(fractions)
                where[pair] = (key, i)
        for pair, uids in split_edges(scene, bpy.data.objects[name], splits).items():
            new[where[pair]] = list(zip(splits[pair], uids))

    result = []
    for s, (start, end) in zip(stretches, ends):
        o = s.outline
        ring, at = [], {}
        for i, uid in enumerate(o.uids):
            for f, u in [(0.0, uid), *new.get((o.key, i), ())]:
                at[(i, f)] = len(ring)
                ring.append(u)
        a, b, n = at[start], at[end], len(ring)
        step = 1 if s.travel >= 0 else -1
        if o.closed:
            steps = ((b - a) * step) % n or n
            result.append([ring[(a + step * k) % n] for k in range(steps + 1)])
        else:
            result.append(ring[a : b + 1] if step == 1 else ring[b : a + 1][::-1])
    return result


def add_segments(context, stretches):
    """Turn drawn stretches into segments. Returns their ids."""
    props = context.scene.stitcher
    ids = []
    for stretch, run in zip(stretches, materialize(context, stretches)):
        obj = bpy.data.objects[stretch.outline.object_name]
        index_of = identity.index_map(obj)
        seg = properties.add_segment(
            props, obj, [index_of[u] for u in run], identity.read_uids(obj), stretch.outline.loop_id
        )
        ids.append(seg.segment_id)
    return ids
