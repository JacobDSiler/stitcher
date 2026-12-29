"""Sewing: pair definitions in, welded mesh out.

Both sides of a sewing are cut into matching vertices (adding vertices to
the coarser side where the counts differ), then welded. UVs are stored per
face corner, so each pattern piece keeps its own layout.
"""

from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np
from mathutils import Vector

from . import detection, identity, properties, sides as cloth_sides
from .properties import resolve_segment_ref


@dataclass
class Stats:
    pairs: int = 0
    welded: int = 0
    too_far: int = 0
    refused: int = 0
    failed: int = 0
    crowded_edges: int = 0
    notes: list = field(default_factory=list)

    def message(self):
        text = f"Sewed {self.pairs} seam{'s' if self.pairs != 1 else ''} ({self.welded} vertices joined)"
        extras = []
        if self.too_far:
            extras.append(f"{self.too_far} points left open because the sides do not touch there")
        if self.refused:
            extras.append(f"{self.refused} joins skipped to avoid collapsing an edge")
        if self.crowded_edges:
            extras.append(f"{self.crowded_edges} edges now join more than two faces, where cloth is sewn on top of cloth")
        if self.failed:
            extras.append(f"{self.failed} seams could not be sewn")
        return ". ".join([text] + extras)


# ---------------------------------------------------------------------------
# Defining pairs
# ---------------------------------------------------------------------------


def _gap(a, b):
    return (Vector(a.world_co) - Vector(b.world_co)).length


def orient_runs(runs):
    """Turn each run so consecutive ones join end to start where possible."""
    runs = [list(r) for r in runs]
    if len(runs) > 1:
        first, second = runs[0], runs[1]
        to_end = min(_gap(first[-1], second[0]), _gap(first[-1], second[-1]))
        to_start = min(_gap(first[0], second[0]), _gap(first[0], second[-1]))
        if to_start < to_end:
            first.reverse()
        for previous, run in zip(runs, runs[1:]):
            if _gap(previous[-1], run[-1]) < _gap(previous[-1], run[0]):
                run.reverse()
    return runs


def oriented_groups(props, pair):
    """Both sides as lists of vertex runs, matched start to end, or None."""
    sides = []
    for group in (pair.group_a, pair.group_b):
        segments = [resolve_segment_ref(props, r.segment_id) for r in group]
        if not segments or any(s is None or len(s.vertices) < 2 for s in segments):
            return None
        runs = [list(s.vertices) for s in segments]
        if pair.is_directed:
            runs = [run[::-1] if r.is_flipped else run for run, r in zip(runs, group)]
        else:
            runs = orient_runs(runs)
        sides.append(runs)
    if pair.is_reversed:
        sides[1] = [run[::-1] for run in reversed(sides[1])]
    return sides


def guess_reversed(props, ids_a, ids_b):
    """Which way round to sew two groups.

    If the pieces are already in place, the nearer ends belong together.
    Otherwise use the outline direction: neighbouring pieces that face the
    same way run in opposite directions along a shared seam.
    """
    a, b = (
        orient_runs([list(resolve_segment_ref(props, i).vertices) for i in ids])
        for ids in (ids_a, ids_b)
    )
    start_a, end_a, start_b, end_b = a[0][0], a[-1][-1], b[0][0], b[-1][-1]
    same = _gap(start_a, start_b) + _gap(end_a, end_b)
    crossed = _gap(start_a, end_b) + _gap(end_a, start_b)
    if min(same, crossed) < 0.7 * max(same, crossed):
        return crossed < same
    return True


def create_pair(scene, ids_a, ids_b, is_reversed=None, is_md=False, flips=None, color=None):
    """Define a sewing. Returns the pair, or None if it makes no sense.

    ``flips`` is (flags for a, flags for b) when the user has chosen which
    way each segment runs; otherwise the direction is worked out.
    """
    props = scene.stitcher
    ids_a, ids_b = list(ids_a), list(ids_b)
    if not ids_a or not ids_b or set(ids_a) & set(ids_b):
        return None
    if any(resolve_segment_ref(props, i) is None for i in ids_a + ids_b):
        return None
    if flips is not None:
        is_reversed = False
    elif is_reversed is None:
        is_reversed = guess_reversed(props, ids_a, ids_b)
    pair = scene.sew_pairs.add()
    for side, (group, ids) in enumerate(((pair.group_a, ids_a), (pair.group_b, ids_b))):
        for k, i in enumerate(ids):
            ref = group.add()
            ref.segment_id = i
            ref.is_flipped = bool(flips and flips[side][k])
    pair.is_directed = flips is not None
    pair.is_reversed = is_reversed
    pair.is_md = is_md
    if color is None:
        color = next_color(scene)
    for i in ids_a + ids_b:
        resolve_segment_ref(props, i).color_index = color
    from . import drawing

    drawing.tag_dirty()
    return pair


def next_color(scene):
    """The color least used so far, so neighbouring seams look different."""
    from .drawing import SEAM_COLORS

    used = [0] * len(SEAM_COLORS)
    for pair in list(scene.sew_pairs)[:-1]:
        seg = resolve_segment_ref(scene.stitcher, pair.group_a[0].segment_id) if pair.group_a else None
        if seg is not None:
            used[seg.color_index % len(used)] += 1
    return used.index(min(used))


def remove_pair(scene, index):
    """Delete a sewing and make the sides it was cut from whole again."""
    scene.sew_pairs.remove(index)
    detection.rebuild_segments(scene)


def pair_lengths(props, pair):
    out = []
    for group in (pair.group_a, pair.group_b):
        segs = [resolve_segment_ref(props, r.segment_id) for r in group]
        out.append(sum(s.total_length for s in segs if s is not None))
    return out


def length_ratio(props, pair):
    a, b = pair_lengths(props, pair)
    return min(a, b) / max(a, b) if max(a, b) > 0 else 0.0


# ---------------------------------------------------------------------------
# Matching vertices along the two sides
# ---------------------------------------------------------------------------


def _arc(run):
    """Distance travelled along the run at each vertex."""
    out = [0.0]
    for a, b in zip(run, run[1:]):
        out.append(out[-1] + (b.co - a.co).length)
    return out


class _Cutter:
    """Adds vertices to boundary edges, keeping uids and triangles valid."""

    def __init__(self, bm, scene, layer):
        self.bm, self.scene, self.layer = bm, scene, layer
        self.triangles = set()

    def split(self, a, b, factor):
        edge = self.bm.edges.get((a, b))
        if edge is None:
            return None
        self.triangles.update(f for f in edge.link_faces if len(f.verts) == 3)
        _edge, vert = bmesh.utils.edge_split(edge, a, min(max(factor, 0.001), 0.999))
        vert[self.layer] = identity.reserve(self.scene, 1)
        return vert

    def finish(self):
        faces = [f for f in self.triangles if f.is_valid and len(f.verts) > 3]
        if faces:
            bmesh.ops.triangulate(self.bm, faces=faces)


def _cut_group(runs, breaks, cutter):
    """Split a group's runs at the given fractions of its total length."""
    arcs = [_arc(r) for r in runs]
    total = sum(a[-1] for a in arcs) or 1.0
    pieces, base = [], 0.0
    for run, arc in zip(runs, arcs):
        marks = [(base + s) / total for s in arc]
        base += arc[-1]
        current, start = [run[0]], marks[0]
        for k in range(1, len(run)):
            previous, low = run[k - 1], marks[k - 1]
            for t in breaks:
                if marks[k - 1] + 1e-6 < t < marks[k] - 1e-6:
                    vert = cutter.split(previous, run[k], (t - low) / (marks[k] - low))
                    if vert is None:
                        return None
                    current.append(vert)
                    pieces.append((start, t, current))
                    current, start, previous, low = [vert], t, vert, t
            current.append(run[k])
            if any(abs(marks[k] - t) <= 1e-6 for t in breaks) or k == len(run) - 1:
                pieces.append((start, marks[k], current))
                current, start = [run[k]], marks[k]
    return pieces


def _match(a, b, cutter):
    """Match two runs vertex to vertex. Returns the two final runs."""
    if len(a) == len(b):
        return a, b
    swapped = len(a) < len(b)
    rich, poor = (b, a) if swapped else (a, b)
    arc_r, arc_p = _arc(rich), _arc(poor)
    tr = [s / (arc_r[-1] or 1.0) for s in arc_r]
    tp = [s / (arc_p[-1] or 1.0) for s in arc_p]

    # Every vertex on the coarse side takes the nearest free one opposite.
    slots, low = [0], 0
    for j in range(1, len(poor) - 1):
        high = len(rich) - (len(poor) - j)
        low = min(range(low + 1, high + 1), key=lambda i: abs(tr[i] - tp[j]))
        slots.append(low)
    slots.append(len(rich) - 1)

    # The rest get new vertices.
    filled = [poor[0]]
    for j in range(1, len(poor)):
        i0, i1 = slots[j - 1], slots[j]
        previous, at = poor[j - 1], tr[i0]
        for i in range(i0 + 1, i1):
            room = tr[i1] - at
            vert = cutter.split(previous, poor[j], (tr[i] - at) / room if room > 0 else 0.5)
            if vert is None:
                return None
            filled.append(vert)
            previous, at = vert, tr[i]
        filled.append(poor[j])
    return (filled, rich) if swapped else (rich, filled)


# ---------------------------------------------------------------------------
# Welding
# ---------------------------------------------------------------------------


class _Groups:
    """Vertices that will become one, refusing joins that collapse an edge."""

    def __init__(self):
        self.of = {}

    def group(self, v):
        return self.of.setdefault(v, [v])

    def join(self, a, b):
        ga, gb = self.group(a), self.group(b)
        if ga is gb:
            return True
        small, large = (ga, gb) if len(ga) < len(gb) else (gb, ga)
        members = set(large)
        if any(e.other_vert(v) in members for v in small for e in v.link_edges):
            return False
        ga.extend(gb)
        for v in gb:
            self.of[v] = ga
        return True


def md_gap_limit(obj):
    """Sides further apart than this are left open.

    MD leaves up to a couple of centimetres on a draped garment. More than
    this means the garment was saved before its pieces were brought together.
    """
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    low = [min(c[i] for c in corners) for i in range(3)]
    high = [max(c[i] for c in corners) for i in range(3)]
    return 0.03 * (Vector(high) - Vector(low)).length


def _join_objects(context, objects):
    """Sewing two objects together makes them one object."""
    target = objects[0]
    renamed = [o.name for o in objects[1:]]
    with context.temp_override(
        object=target, active_object=target,
        selected_objects=objects, selected_editable_objects=objects,
    ):
        bpy.ops.object.join()
    props = context.scene.stitcher
    for collection in (props.object_boundaries, props.seam_points, props.seam_segments):
        for item in collection:
            if item.object_name in renamed:
                item.object_name = target.name
    # One boundary record per object from here on.
    seen = False
    for i in reversed(range(len(props.object_boundaries))):
        if props.object_boundaries[i].object_name == target.name:
            if seen:
                props.object_boundaries.remove(i)
            seen = True
    properties.refresh_object_caches(props, target)
    return target


def _object_sets(props, pairs):
    """Group pairs by the objects they tie together."""
    sets = []
    for pair in pairs:
        names = set()
        for group in (pair.group_a, pair.group_b):
            for ref in group:
                seg = resolve_segment_ref(props, ref.segment_id)
                if seg is not None:
                    names.add(seg.object_name)
        merged, rest = (names, [pair]), []
        for other_names, other_pairs in sets:
            if other_names & merged[0]:
                merged = (merged[0] | other_names, other_pairs + merged[1])
            else:
                rest.append((other_names, other_pairs))
        sets = rest + [merged]
    return sets


def sew_pairs(context, pairs=None):
    """Weld the given sewings (default: every one not yet sewn)."""
    scene = context.scene
    props = scene.stitcher
    properties.follow_renames(scene)
    if pairs is None:
        pairs = [p for p in scene.sew_pairs if not p.is_sewn]
    stats = Stats()
    for names, members in _object_sets(props, pairs):
        objects = [bpy.data.objects.get(n) for n in sorted(names)]
        if not objects or any(o is None or o.type != "MESH" for o in objects):
            stats.failed += len(members)
            continue
        for obj in objects:
            if obj.mode != "OBJECT":
                with context.temp_override(active_object=obj, object=obj):
                    bpy.ops.object.mode_set(mode="OBJECT")
        active = context.view_layer.objects.active
        if active in objects:
            objects.insert(0, objects.pop(objects.index(active)))
        for obj in objects:
            if obj.data.users > 1:
                obj.data = obj.data.copy()  # never change another object's mesh
        obj = _join_objects(context, objects) if len(objects) > 1 else objects[0]
        _sew_object(context, obj, members, stats)
    detection.rebuild_segments(scene)
    from . import drawing

    drawing.tag_dirty()
    return stats


def _sew_object(context, obj, pairs, stats):
    scene, props = context.scene, context.scene.stitcher
    limit = md_gap_limit(obj)
    matrix = obj.matrix_world.copy()

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    layer = bm.verts.layers.int.get(identity.UID_ATTR)
    if layer is None:
        bm.free()
        stats.failed += len(pairs)
        return
    by_uid = {v[layer]: v for v in bm.verts}
    cutter = _Cutter(bm, scene, layer)
    groups, order, done, final_runs = _Groups(), [], [], {}

    for pair in pairs:
        sides = oriented_groups(props, pair)
        runs = None
        if sides is not None:
            runs = [[[by_uid.get(v.uid) for v in run] for run in side] for side in sides]
            if any(v is None for side in runs for run in side for v in run):
                runs = None
        if runs is None:
            stats.failed += 1
            continue

        if len(runs[0]) == len(runs[1]) == 1:
            pieces = [(runs[0][0], runs[1][0])]
        else:
            def joints(side):
                lengths = [_arc(r)[-1] for r in side]
                return (np.cumsum(lengths)[:-1] / (sum(lengths) or 1.0)).tolist()

            breaks = sorted(joints(runs[0]) + joints(runs[1]))
            cut_a = _cut_group(runs[0], breaks, cutter)
            cut_b = _cut_group(runs[1], breaks, cutter)
            if cut_a is None or cut_b is None or len(cut_a) != len(cut_b):
                stats.failed += 1
                continue
            pieces = [(a[2], b[2]) for a, b in zip(cut_a, cut_b)]

        matched = [_match(a, b, cutter) for a, b in pieces]
        if any(m is None for m in matched):
            stats.failed += 1
            continue
        for a, b in matched:
            for run in (a, b):
                for v0, v1 in zip(run, run[1:]):
                    edge = bm.edges.get((v0, v1))
                    if edge is not None:
                        edge.seam = True
            for va, vb in zip(a, b):
                order.append((va, vb, pair.is_md))
                by_uid[va[layer]], by_uid[vb[layer]] = va, vb
        done.append(pair)
        if len(pair.group_a) == len(pair.group_b) == 1:
            # Store them in the segment's own order, as the pair's flags expect.
            flip_a = pair.is_directed and pair.group_a[0].is_flipped
            flip_b = pair.is_directed and pair.group_b[0].is_flipped
            run_a, run_b = matched[0]
            final_runs[pair.group_a[0].segment_id] = run_a[::-1] if flip_a else run_a
            final_runs[pair.group_b[0].segment_id] = (
                run_b[::-1] if flip_b != pair.is_reversed else run_b
            )

    cutter.finish()

    for va, vb, is_md in order:
        if is_md and (matrix @ va.co - matrix @ vb.co).length > limit:
            stats.too_far += 1
        elif not groups.join(va, vb):
            stats.refused += 1

    first_side = {va for va, _vb, _md in order}
    second_side = {vb for _va, vb, _md in order}
    targets, kept_uid, seen = {}, {}, set()
    for members in groups.of.values():
        if id(members) in seen or len(members) < 2:
            continue
        seen.add(id(members))
        preferred = {
            "FIRST": [v for v in members if v in first_side],
            "SECOND": [v for v in members if v in second_side],
        }.get(props.position_mode) or members
        co = sum((v.co for v in preferred), Vector()) / len(preferred)
        keep = members[0]
        keep.co = co
        for v in members[1:]:
            targets[v] = keep
            kept_uid[v[layer]] = keep[layer]
        stats.welded += len(members) - 1

    runs_by_uid = {k: [v[layer] for v in run] for k, run in final_runs.items()}
    if targets:
        bmesh.ops.weld_verts(bm, targetmap=targets)
    stats.crowded_edges += sum(1 for e in bm.edges if len(e.link_faces) > 2)
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    cloth_sides.sharpen(obj.data)
    obj.data.update()

    # Point everything we remember at the surviving vertices.
    for ref in properties._refs_for_object(props, obj.name):
        ref.uid = kept_uid.get(ref.uid, ref.uid)
    index_of = identity.index_map(obj)
    uids = identity.read_uids(obj)
    for seg_id, run in runs_by_uid.items():
        seg = resolve_segment_ref(props, seg_id)
        seg.vertices.clear()
        indices = [index_of[kept_uid.get(u, u)] for u in run if kept_uid.get(u, u) in index_of]
        properties.fill_vertices(seg.vertices, obj, indices, uids)
    for pair in done:
        pair.is_sewn = True
        stats.pairs += 1
    detection.store_loops(scene, [obj])
    properties.refresh_object_caches(props, obj)
