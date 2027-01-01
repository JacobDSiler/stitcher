"""Cut patterns in two, with their sewing, and take away corners the mesh can't follow.

A cut is a line across the sheet. Where it goes through a pattern, from edge to edge, the
pattern falls apart there. Places are metres as in ``draft``.
"""

import re
from dataclasses import dataclass

import bpy
import numpy as np

from . import detection, draft, flat, identity, mirror, properties, reshape, stitching
from .mirror import Refused, layout

NEAR = 0.005  # a line that ends this close to an edge ends on it
SHORT = 0.005  # cuts shorter than this only nick a corner


@dataclass
class Path:
    """A drawn line: fine points, how far along each is, and where it has corners."""

    points: np.ndarray
    arc: np.ndarray
    corners: list

    @staticmethod
    def of(nodes):
        parts, corners, long = [nodes[0].at[None]], [], 0.0
        for k, (a, b) in enumerate(zip(nodes, nodes[1:])):
            if k and not a.round:
                corners.append(long)
            line = draft.stretch(a, b)
            long += float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
            parts.append(line[1:])
        return Path._new(np.concatenate(parts), corners)

    @staticmethod
    def _new(points, corners):
        step = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return Path(points, np.concatenate([[0], np.cumsum(step)]), corners)

    def moved(self, way):
        return Path(way(self.points), self.arc, self.corners)

    def at(self, s):
        return np.array([np.interp(s, self.arc, self.points[:, k]) for k in (0, 1)])

    def between(self, a, b, spacing=None):
        """The line from one place to another, its corners kept."""
        stops = [a, *(c for c in self.corners if a + 1e-4 < c < b - 1e-4), b]
        out = []
        for s, t in zip(stops, stops[1:]):
            mid = self.arc[(self.arc > s + 1e-9) & (self.arc < t - 1e-9)]
            line = np.array([self.at(x) for x in (s, *mid, t)])
            out.append((draft.evenly(line, spacing) if spacing else line)[:-1])
        return np.concatenate([*out, self.at(b)[None]])

    def longer(self, rings):
        """A little further at both ends, where those lie on an edge."""
        points, corners = self.points, list(self.corners)
        for end in (0, -1):
            if all(draft._clear_of(points[[end]], r, NEAR)[0] for r in rings):
                continue
            far = points[np.linalg.norm(points - points[end], axis=1) > 1e-6]
            if not len(far):
                continue
            way = points[end] - (far[0] if end == 0 else far[-1])
            extra = points[end] + way / np.linalg.norm(way) * 1.5 * NEAR
            if end == 0:
                points = np.concatenate([extra[None], points])
                corners = [c + 1.5 * NEAR for c in corners]
            else:
                points = np.concatenate([points, extra[None]])
        return Path._new(points, corners)


def rings_of(garment, line):
    """The borders of a pattern as places: the outer one first and against the clock, holes
    with it, so that the cloth is always on the left."""
    out = []
    for k, run in enumerate(draft._outer_first(garment, line)):
        against = draft.area(garment.local[run]) > 0
        out.append(run if against == (k == 0) else run[::-1])
    return out


def crossings(rings, path):
    """Where a path goes in and out of a pattern: [((s, ring, edge, share), the same)]."""
    path = path.longer(rings)
    p, q = path.points[:-1], path.points[1:]
    found = []
    for r, ring in enumerate(rings):
        a, b = ring, np.roll(ring, -1, 0)
        d, e = (q - p)[:, None], (b - a)[None]
        # "Above or not" for every end, so a line through a point counts once
        ua = d[..., 0] * (a[None] - p[:, None])[..., 1] - d[..., 1] * (a[None] - p[:, None])[..., 0]
        ub = d[..., 0] * (b[None] - p[:, None])[..., 1] - d[..., 1] * (b[None] - p[:, None])[..., 0]
        vp = e[..., 0] * (p[:, None] - a[None])[..., 1] - e[..., 1] * (p[:, None] - a[None])[..., 0]
        vq = e[..., 0] * (q[:, None] - a[None])[..., 1] - e[..., 1] * (q[:, None] - a[None])[..., 0]
        for i, k in np.argwhere(((ua > 0) != (ub > 0)) & ((vp > 0) != (vq > 0))):
            t = ua[i, k] / (ua[i, k] - ub[i, k])
            u = vp[i, k] / (vp[i, k] - vq[i, k])
            s = path.arc[i] + u * (path.arc[i + 1] - path.arc[i])
            found.append((float(s), r, int(k), float(np.clip(t, 0, 1))))
    found.sort()
    if draft.inside(path.points[:1], rings)[0]:
        found = found[1:]
    pairs = [(a, b) for a, b in zip(found[::2], found[1::2]) if b[0] - a[0] > SHORT]
    return path, pairs


def preview(garment, pattern, path, line=None):
    """What a line would cut: the stretches of it inside a pattern."""
    line = line or reshape.Outline(garment, pattern)
    flats = layout(garment)
    path, pairs = crossings([flats[r] for r in rings_of(garment, line)], path)
    return [path.between(a[0], b[0]) for a, b in pairs]


def _meet(a, b):
    """Do two open lines cross?"""
    p, q, r, s = a[:-1, None], a[1:, None], b[None, :-1], b[None, 1:]

    def side(u, v, w):
        return (v - u)[..., 0] * (w - u)[..., 1] - (v - u)[..., 1] * (w - u)[..., 0]

    return bool(((side(p, q, r) * side(p, q, s) < 0) & (side(r, s, p) * side(r, s, q) < 0)).any())


def cut(context, obj, lines, sew=True, match=True):
    """Cut patterns of a garment: ``lines`` has {pattern: path}. Linked pieces, and with
    ``match`` those cut the same, are cut along. Returns all patterns there are of them now."""
    scene = context.scene
    g = flat.sheet(scene)[obj.name]
    jobs = {p: [path] for p, path in lines.items()}
    for p, path in lines.items():
        for q, turn, shift in reshape.twins_of(obj, g, p, match=match):
            if q != p and q in jobs:
                continue
            here, there = g.centre[p].copy(), g.centre[q].copy()
            jobs.setdefault(q, []).append(
                path.moved(lambda v, t=turn, s=shift, h=here, c=there: (v - h) @ t.T + s + c))
    links, before = mirror.links_of(obj), {p: _outer(g, p) for p in np.nonzero(g.used)[0].tolist()}
    plans = {p: _plan(obj, g, p, paths, scene) for p, paths in jobs.items()}
    if not any(plans[p] for p in lines):
        raise Refused("Draw the line right across a pattern, from edge to edge")
    parts = {}
    for p, plan in plans.items():
        if plan:
            parts[p] = _apply(context, obj, flat.sheet(scene)[obj.name], p, plan, sew)
    now = flat.sheet(scene)[obj.name]
    after = {q: _outer(now, q) for many in parts.values() for q in many}
    mirror.store(obj, [k for k in links if k.a not in parts and k.b not in parts])
    for k in links:
        if k.a not in parts and k.b not in parts:
            continue
        for a in parts.get(k.a, [k.a]):
            for b in parts.get(k.b, [k.b]):
                one, two = after.get(a, before.get(a)), after.get(b, before.get(b))
                there = k(one)
                if reshape._off(there, two) < 0.0015 and reshape._off(two, there) < 0.0015:
                    mirror.add_link(obj, mirror.Link(a, b, k.turn, k.shift))
    detection.rebuild_segments(scene)
    flat.touch()
    return sorted({q for many in parts.values() for q in many})


def _outer(garment, pattern):
    line = reshape.Outline(garment, pattern)
    return layout(garment)[draft._outer_first(garment, line)[0]]


def _plan(obj, garment, pattern, paths, scene):
    """Everything about a cut, before anything is changed: None, or the new loops."""
    g, flats = garment, layout(garment)
    line = reshape.Outline(g, pattern, scene.stitcher)
    rings = rings_of(g, line)
    shapes = [flats[r] for r in rings]
    spacing = draft.spacing_of(g, pattern)
    chords = []
    for n, path in enumerate(paths):
        path, pairs = crossings(shapes, path)
        for a, b in pairs:
            new = a[1:], b[1:], path.between(a[0], b[0], spacing)
            if n:  # the image of a cut in the same piece
                ends = new[2][[0, -1]]
                if any(min(np.abs(old[2][[0, -1]] - e).max() for e in (ends, ends[::-1])) < 0.003 for old in chords):
                    continue  # the line is its own image
                if any(_meet(old[2], new[2]) for old in chords):
                    continue
            chords.append(new)
    if not chords:
        return None
    for i, (_a, _b, c) in enumerate(chords):
        if any(_meet(c, d) for _e, _f, d in chords[:i]):
            raise Refused("The line crosses itself inside the pattern")
    if len(line.inner):
        t = g.tris[g.tri_owner == pattern]
        e = np.unique(np.sort(np.concatenate([t[:, :2], t[:, 1:], t[:, ::2]]), 1), axis=0)
        for u, v in flats[e[np.isin(e, line.inner).all(1)]]:
            if any(_meet(c, np.stack([u, v])) for _a, _b, c in chords):
                raise Refused("Something is sewn onto this piece there, such as a pocket. Delete that sewing first")
    used = np.bincount(g.place_of, minlength=len(obj.data.vertices))[g.place_of]
    # The borders with the ends of the cuts among their points: (place or None, end or None)
    on_edge, at_point, where, seat = {}, {}, {}, {}
    for c, (a, b, _shape) in enumerate(chords):
        for side, (r, k, t) in enumerate((a, b)):
            ring = rings[r]
            u, v = ring[k], ring[(k + 1) % len(ring)]
            if t < 0.2 or t > 0.8:
                place = u if t < 0.5 else v
                if place in at_point:
                    raise Refused("Two cuts end at the same point there")
                at_point[place] = (c, side)
                where[(c, side)] = flats[place]
                joined = used[place] > 1
            else:
                on_edge.setdefault((r, k), []).append((t, (c, side)))
                where[(c, side)] = flats[u] * (1 - t) + flats[v] * t
                joined = used[u] > 1 and used[v] > 1
            if joined:
                raise Refused("That edge is joined already. Undo Sew Garment, cut, and then sew it again")
    full = []
    for r, ring in enumerate(rings):
        row = []
        for k, place in enumerate(ring):
            row.append((place, at_point.get(place)))
            row += [(None, end) for _t, end in sorted(on_edge.get((r, k), []))]
        for m, (_p, end) in enumerate(row):
            if end is not None:
                seat[end] = r, m
        full.append(row)
    loops, steps, sides, taken = [], {}, {}, set()
    for r, row in enumerate(full):
        for m in range(len(row)):
            if (r, m) in steps:
                continue
            loop, here = [], (r, m)
            while here not in steps:
                (q, n), this = here, len(loops)
                place, end = full[q][n]
                loop.append(_item(place, end, flats, where, taken))
                after = (n + 1) % len(full[q])
                steps[here] = this, len(loop) - 1
                place, end = full[q][after]
                if end is None:
                    here = q, after
                    continue
                c, side = end  # along the cut, and on from its other end
                start = len(loop)
                loop.append(_item(place, end, flats, where, taken))
                between = chords[c][2][1:-1]
                loop += list(between if side == 0 else between[::-1])
                sides[end] = this, start, len(between) + 2
                here = seat[(c, 1 - side)]
            loops.append(loop)

    def shape(loop):
        return np.array([flats[x] if isinstance(x, (int, np.integer)) else x for x in loop])

    shapes = [shape(x) for x in loops]
    size = [draft.area(s) for s in shapes]
    outer = sorted((k for k in range(len(loops)) if size[k] > 0), key=lambda k: -size[k])
    if any(size[k] < 1e-4 for k in outer):
        raise Refused("That would leave a scrap too small for a pattern")
    groups = [[k] for k in outer]
    for k in range(len(loops)):
        if size[k] <= 0:
            home = max(groups, key=lambda m: float(draft.inside(shapes[k], [shapes[m[0]]]).mean()))
            home.append(k)
    if len(groups) < 2:
        raise Refused("That leaves it in one piece. Go on with the line to another edge")
    return {"loops": loops, "groups": groups, "full": full, "steps": steps, "sides": sides,
            "cuts": len(chords), "spacing": spacing}


def _item(place, end, flats, where, taken):
    """A point of a new outline. The second piece at a point gets one of its own."""
    if place is None:
        return where[end]
    if place in taken:
        return flats[place].copy()
    taken.add(place)
    return int(place)


def _apply(context, obj, garment, pattern, plan, sew):
    """Cut the cloth. Returns the numbers of the pieces; the largest keeps its own."""
    scene, g = context.scene, garment
    loops, groups = plan["loops"], plan["groups"]
    count = max(g.count, len(obj.get("md_pattern_names", [])))
    numbers = [pattern, *range(count, count + len(groups) - 1)]
    wanted = []  # where each piece lies on the sheet now
    turn, shift = g.matrices()
    for group in groups:
        x = loops[group[0]][0]
        wanted.append((g.local[x] if isinstance(x, int) else x - g.centre[pattern]) @ turn[pattern].T + shift[pattern])
    angle, whole = float(g.places[pattern, 2]), g.centre[pattern].copy()
    runs = _sewn_runs(scene, g, pattern)
    made = draft.rework(context, obj, g, pattern, [[loops[k] for k in group] for group in groups], numbers,
                        plan["spacing"])
    vertex = {k: made[i][j] for i, group in enumerate(groups) for j, k in enumerate(group)}
    _names(obj, g, pattern, numbers, made)
    identity.ensure_uids(scene, [obj])
    if obj.name in properties.tracked_names(scene.stitcher):
        properties.refresh_object_caches(scene.stitcher, obj)
    _resew(scene, obj, plan, vertex, runs)
    pairs = []
    for c in range(plan["cuts"]):
        one, two = (_side(vertex, plan["sides"][(c, k)]) for k in (0, 1))
        pairs.append((one, two[::-1]))
    draft._known(context, obj, [v for one, two in pairs for v in (one[0], one[-1], two[0], two[-1])])
    if sew:
        uids = identity.read_uids(obj)
        for one, two in pairs:
            ids = [[properties.add_segment(scene.stitcher, obj, side, uids).segment_id] for side in (one, two)]
            stitching.create_pair(scene, *ids, flips=[[False], [False]])
        detection.rebuild_segments(scene)
    # On the sheet each stays where it was, but for a small gap
    now = flat.sheet(scene)[obj.name]
    now.places[numbers, 2] = angle
    turn, shift = now.matrices()
    for i, number in enumerate(numbers):
        x = loops[groups[i][0]][0]
        x = layout(g)[x] if isinstance(x, int) else x
        here = (x - now.centre[number]) @ turn[number].T + shift[number]
        apart = (now.centre[number] - whole) @ turn[number].T * now.unit
        apart *= 0.006 / max(float(np.linalg.norm(apart)), 1e-6)
        now.places[number, :2] += (wanted[i] - here) * now.unit + apart
    now.write_places(obj)
    flat.reread_in_place(obj)
    return numbers


def _side(vertex, side):
    loop, start, many = side
    ring = vertex[loop]
    return [int(ring[(start + k) % len(ring)]) for k in range(many)]


def _names(obj, g, pattern, numbers, made):
    """File the new pieces under the garment, as the first one is."""
    names = list(obj.get("md_pattern_names", []))
    names += [g.names[k] for k in range(len(names), g.count)]
    name = g.names[pattern]
    plain = name.startswith("Piece ")
    base = name if plain else re.sub(r"(?<=\D) \d+$", "", name)
    for i, number in enumerate(numbers[1:], 1):
        k = number + 1 if plain else 2
        while (new := f"Piece {k}" if plain else f"{base} {k}") in names:
            k += 1
        draft._listed(obj, g, number, new, np.array([made[i][0].min()]))
        names.append(new)
    for key in ("md_flipped_patterns", "stitcher_placed"):
        if pattern in list(obj.get(key, [])):
            obj[key] = [*obj[key], *numbers[1:]]


def _sewn_runs(scene, garment, pattern):
    """The sewn stretches on a pattern: {segment: its places, in order}."""
    out = {}
    for pair in properties.pairs_of(scene, bpy.data.objects[garment.name]):
        for ref in (*pair.group_a, *pair.group_b):
            seg = properties.resolve_segment_ref(scene.stitcher, ref.segment_id)
            if seg is None or seg.object_name != garment.name:
                continue
            for run in garment.runs([v.vertex_index for v in seg.vertices]):
                if garment.owner[run[0]] == pattern:
                    out[ref.segment_id] = run.tolist()
                    break
    return out


def _resew(scene, obj, plan, vertex, runs):
    """A sewing that ran over the place of a cut goes on over both pieces."""
    full, steps = plan["full"], plan["steps"]
    seat = {place: (r, m) for r, row in enumerate(full) for m, (place, _e) in enumerate(row) if place is not None}

    def step(r, m):
        loop, at = steps[(r, m)]
        ring = vertex[loop]
        return loop, int(ring[at]), int(ring[(at + 1) % len(ring)])

    uids = identity.read_uids(obj)
    new = {}
    for number, run in runs.items():
        if any(p not in seat for p in run):
            continue  # across the piece: it is as it was
        chunks = []
        for u, v in zip(run, run[1:]):
            (r, m), (q, n) = seat[u], seat[v]
            if r != q:
                break
            size = len(full[r])
            ahead = (n - m) % size <= (m - n) % size
            a, b = (m, n) if ahead else (n, m)
            walk = [step(r, (a + k) % size) for k in range((b - a) % size)]
            if not ahead:
                walk = [(loop, y, x) for loop, x, y in walk[::-1]]
            for loop, x, y in walk:
                if chunks and chunks[-1][0] == loop and chunks[-1][1][-1] == x:
                    chunks[-1][1].append(y)
                else:
                    chunks.append((loop, [x, y]))
        seg = properties.resolve_segment_ref(scene.stitcher, number)
        if chunks and (len(chunks) > 1 or chunks[0][1] != [v.vertex_index for v in seg.vertices]):
            color = seg.color_index
            new[number] = [properties.add_segment(scene.stitcher, obj, c, uids, color_index=color).segment_id
                           for _loop, c in chunks]
    for pair in scene.sew_pairs:
        for group in (pair.group_a, pair.group_b):
            refs = [(r.segment_id, r.is_flipped) for r in group]
            if not any(i in new for i, _f in refs):
                continue
            group.clear()
            for i, flipped in refs:
                for k in (new.get(i, [i])[::-1] if flipped else new.get(i, [i])):
                    ref = group.add()
                    ref.segment_id, ref.is_flipped = k, flipped
            if len(group) > 1:
                pair.is_md = False


# -- corners -----------------------------------------------------------------


def straighten(context, obj, garment, outline, i, k, match=True):
    """Lay the border straight past a point, however much cloth that takes away or adds:
    the pattern gets a new mesh. Linked pieces change along. Answers as ``remove_point``."""
    scene, sewn = context.scene, False
    here = garment.local[outline.runs[i][outline.points[i][k]]]
    spots = {outline.pattern: [here]}
    for p, turn, shift in reshape.twins_of(obj, garment, outline.pattern, outline, match):
        spots.setdefault(p, []).append(turn @ here + shift)
    for p, points in spots.items():
        spots[p] = [x + garment.centre[p] for x in points]
    for p, points in spots.items():
        g = flat.sheet(scene)[obj.name]
        line, flats = reshape.Outline(g, p, scene.stitcher), layout(g)
        chosen = {}  # border -> its points to go; halves of a piece go at once, and stay alike
        for point in points:
            far = [(float(np.linalg.norm(flats[r[q]] - point, axis=1).min()), m,
                    int(np.linalg.norm(flats[r[q]] - point, axis=1).argmin()))
                   for m, (r, q) in enumerate(zip(line.runs, line.points))]
            if far and min(far)[0] < 0.004:
                chosen.setdefault(min(far)[1], set()).add(min(far)[2])
        if chosen:
            sewn |= _straight(context, obj, g, line, chosen)
    return "SEWN" if sewn else "GONE"


def _straight(context, obj, g, line, chosen):
    flats, moved, near = layout(g), {}, []
    for i, those in chosen.items():
        run, pts = line.runs[i], line.points[i]
        n = len(pts)
        if n - len(those) < 2:
            raise Refused("A pattern needs at least three points")
        for k in range(n):  # from every point that stays to the next that does
            if k in those or (k + 1) % n not in those:
                continue
            m = k + 1
            while m % n in those:
                m += 1
            a, b = pts[k], pts[m % n]
            at = np.arange(a, b + 1 if b > a else b + len(run) + 1) % len(run)
            old = flats[run[at]]
            arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(old, axis=0), axis=1))])
            new = old[0] + (old[-1] - old[0]) * (arc / max(arc[-1], 1e-12))[:, None]
            moved.update({int(run[j]): p for j, p in zip(at[1:-1], new[1:-1])})
            for q in range(k + 1, m):
                spot = flats[run[pts[q % n]]]
                near += [int(run[j]) for j, p in zip(at[1:-1], old[1:-1]) if np.linalg.norm(p - spot) < 0.02]
    rings = rings_of(g, line)
    shape = [np.array([moved.get(int(x), flats[x]) for x in r]) for r in rings]
    if draft.crosses(shape[0]) or any(not draft.inside(s, [shape[0]]).all() for s in shape[1:]) \
            or abs(draft.area(shape[0])) < 1e-4:
        raise Refused("Without that point the edges would cross")
    made, = draft.rework(context, obj, g, line.pattern, [rings], [line.pattern], moved=moved)
    index = {int(p): int(v) for ring, got in zip(rings, made) for p, v in zip(ring, got)}
    draft._known(context, obj, [])
    sewn = reshape._sewn_ends(context.scene, obj.name)
    gone = [index[p] for p in near if index[p] not in sewn]
    reshape._change_seam_points(context.scene, obj, gone, False)
    now = flat.sheet(context.scene)[obj.name]
    reshape._mark(obj, now, np.nonzero(np.isin(now.place_of, gone) & (now.owner == line.pattern))[0], -1)
    detection.rebuild_segments(context.scene)
    return len(gone) < len(near)
