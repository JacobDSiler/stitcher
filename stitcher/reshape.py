"""Changing the shape of a pattern, with everything on it moving along.

The mesh keeps its points and triangles, so sewing, folds and picked points
survive. Only the flat place of every point changes: the outline follows the
hand, the inside follows the outline. A point added by hand may split an edge. ``WORN`` remembers the flat shape the
3D cloth was last draped from, until a simulation has caught up.
"""

import math

import bpy
import numpy as np

from . import flat, linalg
from .cloth.pieces import _where, loops

WORN = "stitcher_worn"  # corner attribute: the flat place before the edits, metres
POINT = "stitcher_point"  # corner attribute: 1 where a point was added by hand, -1 taken away
CORNER = math.radians(18)
history = []  # edits made while the garment is being simulated


class Outline:
    """The borders of one pattern, with the points one can take hold of."""

    def __init__(self, garment, pattern, props=None):
        self.garment, self.pattern = garment, pattern
        t = garment.tris[garment.tri_owner == pattern].astype(np.int64)
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        key = np.sort(e, 1)
        _, first, times = np.unique(
            key[:, 0] * len(garment.owner) + key[:, 1], return_index=True, return_counts=True)
        ends, inner = set(), []
        for seg in props.seam_segments if props is not None else ():
            if seg.object_name == garment.name and len(seg.vertices) > 1:
                for run in garment.runs([v.vertex_index for v in seg.vertices]):
                    run = run[run >= 0]
                    if len(run) > 1 and garment.owner[run[0]] == pattern:
                        ends.update((int(run[0]), int(run[-1])))
                        inner.append(run)
        border = np.unique(e[first[times == 1]])
        # Sewing across the piece, such as where a pocket sits
        self.inner = np.setdiff1d(np.concatenate(inner), border) if inner else np.zeros(0, np.int64)
        self.runs, self.points = [], []  # places along each border; which of them are points
        marks = marks_of(garment)
        for run in loops(e[first[times == 1]]):
            if len(run) < 4 or run[0] != run[-1]:
                continue
            run = np.array(run[:-1])
            self.runs.append(run)
            self.points.append(self._points(garment.local[run], np.isin(run, list(ends)), marks[run]))

    @staticmethod
    def _points(shape, marked, marks):
        n = len(shape)
        before, after = shape - np.roll(shape, 1, 0), np.roll(shape, -1, 0) - shape
        turn = np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(1)))
        added = marks > 0.99
        out = np.nonzero((turn > CORNER) & (marks > -0.99) | marked | added)[0].tolist()
        # Points almost on top of each other are one: the sharpest
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(after, axis=1))])
        kept = []
        for k in sorted(out, key=lambda k: (not added[k], -turn[k])):
            if all(min(abs(arc[k] - arc[j]), arc[-1] - abs(arc[k] - arc[j])) > 0.004 for j in kept):
                kept.append(k)
        own = [k for k in kept if not added[k]]
        if len(own) < 3:  # a round piece: quarters, unless one was taken away
            start = own[0] if own else 0
            for q in range(4):
                k = int(np.searchsorted(arc, (arc[start] + arc[-1] * q / 4) % arc[-1])) % n
                if marks[k] > -0.99 and all(min(abs(arc[k] - arc[j]), arc[-1] - abs(arc[k] - arc[j])) > 0.004 for j in kept):
                    kept.append(k)
        return np.unique(kept)

    def shape(self, i):
        return self.garment.local[self.runs[i]]

    def edge(self, i, k):
        """Places along the edge that starts at the k-th point of border i."""
        pts, run = self.points[i], self.runs[i]
        a, b = pts[k], pts[(k + 1) % len(pts)]
        return run[np.arange(a, b + 1 if b > a else b + len(run) + 1) % len(run)]

    def length(self, i, k):
        p = self.garment.local[self.edge(i, k)]
        return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())

    def together(self, i, chosen, near):
        """The chosen points and those within ``near`` metres along the border."""
        out, n = set(chosen), len(self.points[i])
        short = {k for k in range(n) if self.length(i, k) < near}
        for _ in short:
            for k in short:
                if k in out or (k + 1) % n in out:
                    out |= {k, (k + 1) % n}
        return out if len(out) < n else set(chosen)

    # -- how much each place on a border follows the hand ----------------

    def follow_points(self, i, chosen):
        """1 at the chosen points, 0 at the others, evenly in between."""
        run, pts = self.runs[i], self.points[i]
        out = np.zeros(len(run))
        value = [1.0 if k in chosen else 0.0 for k in range(len(pts))]
        for k in range(len(pts)):
            a, b = value[k], value[(k + 1) % len(pts)]
            if a or b:
                at, t = self._along(i, k)
                out[at] = a + (b - a) * t
        return out

    def follow_curve(self, i, k, at):
        """A bend in the edge with its top at share ``at``; its ends stay."""
        out = np.zeros(len(self.runs[i]))
        where, t = self._along(i, k)
        at = min(max(at, 0.08), 0.92)
        sharp = 1 / min(at, 1 - at)
        out[where] = (t / at) ** (at * sharp) * ((1 - t) / (1 - at)) ** ((1 - at) * sharp)
        return out

    def find(self, place):
        """Which point a place is: (border, number), or None."""
        for i, (run, pts) in enumerate(zip(self.runs, self.points)):
            at = np.nonzero(run[pts] == place)[0]
            if len(at):
                return i, int(at[0])
        return None

    def spot(self, i, k, share):
        """A place anywhere along an edge: (place, next place, share between them)."""
        at, arc = self._along(i, k)
        j = int(np.clip(np.searchsorted(arc, share, "right") - 1, 0, len(at) - 2))
        t = (share - arc[j]) / max(arc[j + 1] - arc[j], 1e-12)
        return int(self.runs[i][at[j]]), int(self.runs[i][at[j + 1]]), float(np.clip(t, 0, 1))

    def nearest(self, point):
        """The spot of a border nearest to a local place, and how far that is."""
        best = None
        for run in self.runs:
            a = self.garment.local[run]
            along = np.roll(a, -1, 0) - a
            t = np.clip(((point - a) * along).sum(1) / np.maximum((along ** 2).sum(1), 1e-15), 0, 1)
            far = np.linalg.norm(point - a - along * t[:, None], axis=1)
            j = int(far.argmin())
            if best is None or far[j] < best[1]:
                best = (int(run[j]), int(run[(j + 1) % len(run)]), float(t[j])), float(far[j])
        return best

    def _along(self, i, k):
        pts, n = self.points[i], len(self.runs[i])
        a, b = pts[k], pts[(k + 1) % len(pts)]
        at = np.arange(a, b + 1 if b > a else b + n + 1) % n
        step = np.linalg.norm(np.diff(self.garment.local[self.runs[i][at]], axis=0), axis=1)
        arc = np.concatenate([[0], np.cumsum(step)])
        return at, arc / max(arc[-1], 1e-12)


def spread(garment, pattern, places, value, even=0):
    """Carry values on a border smoothly across the pattern.

    Solves for the flattest field that has them (Laplace, cotangent weights).
    Other borders, such as holes, just follow. ``even`` rounds make steep parts
    stiffer, so the change is shared out over all the room there is.
    Returns (places, values)."""
    t = garment.tris[garment.tri_owner == pattern]
    used, t = np.unique(t, return_inverse=True)
    t = t.reshape(-1, 3)
    n, p = len(used), garment.local[used]
    rows, cols, cots = [], [], []
    for k in range(3):
        a, b, c = t[:, k], t[:, (k + 1) % 3], t[:, (k + 2) % 3]
        u, v = p[a] - p[c], p[b] - p[c]
        cot = (u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-12)
        rows.append(a)
        cols.append(b)
        cots.append(np.clip(cot, 0.02, 20) / 2)
    i, j, cots = np.concatenate(rows), np.concatenate(cols), np.concatenate(cots)
    key, back = np.unique(np.minimum(i, j) * n + np.maximum(i, j), return_inverse=True)
    back = back.reshape(-1)
    i, j = key // n, key % n
    fixed, x = np.zeros(n, bool), np.full(n, float(np.mean(value)))
    at = np.searchsorted(used, places)
    fixed[at], x[at] = True, value
    if fixed.all():
        return used, x
    x = _solve(i, j, np.bincount(back, cots), ~fixed, x, 1e-8 if not even else 1e-5)
    for turn in range(even):
        d1, d2 = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
        f1, f2 = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        slope = np.hypot(f1 * d2[:, 1] - f2 * d1[:, 1], f2 * d1[:, 0] - f1 * d2[:, 0]) / np.maximum(np.abs(det), 1e-15)
        stiff = np.clip(slope / max(float(np.percentile(slope, 90)), 1e-12), 0.05, 50) ** 2
        x = _solve(i, j, np.bincount(back, cots * np.tile(stiff, 3)), ~fixed, x, 1e-5 if turn + 1 < even else 1e-7)
    return used, x


def _solve(i, j, w, free, x, stop):
    """Conjugate gradients, for the free ones."""
    n = len(x)
    total = np.bincount(i, w, n) + np.bincount(j, w, n)

    def apply(q):
        flow = w * (q[i] - q[j])
        return (np.bincount(i, flow, n) - np.bincount(j, flow, n)) * free

    r = -apply(x)
    z = r / total
    d, rz = z.copy(), float(r @ z)
    stop *= max(rz, 1e-30)
    for _ in range(4 * int(math.sqrt(n)) + 200):
        if rz <= stop:
            break
        ad = apply(d)
        step = rz / float(d @ ad)
        x = x + step * d
        r = r - step * ad
        z = r / total
        new = float(r @ z)
        d = z + (new / rz) * d
        rz = new
    return x


def _middle(obj, garment, pattern):
    me = obj.data
    v = np.unique(garment.place_of[garment.tris[garment.tri_owner == pattern]])
    co = np.array([me.vertices[int(i)].co for i in v[:: max(1, len(v) // 50)]])
    m = np.array(obj.matrix_world)
    return co.mean(0) @ m[:3, :3].T + m[:3, 3]


def _off(points, closed):
    """How far the worst of the points is from a closed line."""
    along = np.roll(closed, -1, 0) - closed
    d = points[:, None] - closed[None]
    t = np.clip((d * along).sum(2) / np.maximum((along ** 2).sum(1), 1e-15), 0, 1)
    return float(np.sqrt(((d - along * t[:, :, None]) ** 2).sum(2)).min(1).max())


def twins_of(obj, garment, pattern, outline=None, match=True):
    """All that changes along with a pattern: [(pattern, turn, shift)], which take its
    ``local`` places to theirs. What is linked always does, its own other half included;
    with ``match`` so do pieces cut the same."""
    from . import mirror

    out = [(k.b, *mirror.local(garment, k)) for k in mirror.group(obj, pattern)]
    if match and "stitcher_drawn" not in obj:  # pieces drawn here are linked only on purpose
        done = {p for p, *_r in out} | {pattern}
        for p, flip in matching(obj, garment, pattern, outline):
            if p in done:
                continue
            turn = np.diag([-1.0 if flip else 1.0, 1.0])
            out.append((p, turn, np.zeros(2)))
            done.add(p)
            for k in mirror.group(obj, p):  # and what is linked to that
                if k.b not in done or k.b == p:
                    t, s = mirror.local(garment, k)
                    out.append((k.b, t @ turn, s))
                    done.add(k.b)
    return out


def matching(obj, garment, pattern, outline=None):
    """Other patterns cut the same, or mirrored: [(pattern, mirrored)]."""
    outline = outline or Outline(garment, pattern)
    if not outline.runs:
        return []
    size = garment.high - garment.low
    shape = garment.local[max(outline.runs, key=len)]
    here, out = None, []
    for p in np.nonzero(garment.used)[0].tolist():
        if p == pattern or np.abs(size[p] - size[pattern]).max() > 0.004:
            continue
        other = Outline(garment, p)
        if not other.runs or len(other.runs) != len(outline.runs):
            continue
        points = garment.local[max(other.runs, key=len)]
        points = points[:: max(1, len(points) // 80)]
        fits = [flip for flip in (False, True) if _off(points * ((-1, 1) if flip else (1, 1)), shape) < 0.003]
        if not fits:
            continue
        flip = fits[0]
        if len(fits) == 2:  # its shape says nothing, so see where it is worn
            here = _middle(obj, garment, pattern) if here is None else here
            there = _middle(obj, garment, p)
            flip = abs(here[0]) > 0.02 and abs(there[0] + here[0]) < abs(there[0] - here[0])
        out.append((p, bool(flip)))
    return out


def copy_field(garment, pattern, used, value, other, turn, shift):
    """The same field on a pattern that changes along."""
    t = garment.tris[garment.tri_owner == pattern]
    local = np.searchsorted(used, t)
    theirs = np.unique(garment.tris[garment.tri_owner == other])
    points = (garment.local[theirs] - shift) @ linalg.inv(turn).T
    which, share, _off = _where(points, garment.local[used], local)
    share = np.clip(share, 0, 1)
    share /= share.sum(1, keepdims=True)
    return theirs, np.einsum("ij,ij->i", share, value[local[which]])


def _signed(p):
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


class Edit:
    """One change under way: some patterns, each with how its places follow the
    hand. ``move`` shows it, ``keep`` writes it to the mesh."""

    def __init__(self, obj, garment, outline, border, follow, match=True):
        self.name, self.garment = obj.name, garment
        rim, still = outline.runs[border], outline.inner
        twins = twins_of(obj, garment, outline.pattern, outline, match)

        def field(places, value, even=0):
            used, value = spread(garment, outline.pattern, places, value, even)
            parts = [(outline.pattern, used, value, np.eye(2))]
            for p, turn, shift in twins:
                parts.append((p, *copy_field(garment, outline.pattern, used, value, p, turn, shift), turn))
            return parts

        # As in MD, what is sewn inside the pattern stays put. Only when the edge
        # would run into it does it give way
        self.ways = []
        if len(still):
            self.ways.append(field(np.concatenate([rim, still]), np.concatenate([follow, np.zeros(len(still))]), 1))
        self.make_free = lambda: field(rim, follow)
        if not self.ways:
            self.ways.append(self.make_free())
            self.make_free = None
        self.parts = self.ways[0]
        self.start = garment.local.copy()
        self.corners = flat.corners_of(garment)
        self.print = _Print(obj, garment, self.corners, [p for p, *_r in self.parts])
        self.good, self.fits, self.way = np.zeros(2), True, 0
        rows = np.isin(garment.tri_owner, [p for p, *_r in self.parts])
        self.tris = garment.tris[rows]
        self.signs = _signed(self.start[self.tris])

    @property
    def patterns(self):
        return sorted({p for p, *_rest in self.parts})

    def _at(self, step):
        move, much = np.zeros_like(self.start), np.zeros(len(self.start))
        for _p, used, value, turn in self.parts:
            move[used] += value[:, None] * (turn @ np.asarray(step, float))
            much[used] += np.abs(value)
        # On a mirror line both hands pull at the same point
        return self.start + move / np.maximum(much, 1)[:, None]

    def move(self, step):
        """Follow the hand to ``step`` metres from the start. Stops short where the
        pattern would fold over itself."""
        for turn in range(2):
            if turn == len(self.ways):
                if self.make_free is None:
                    break
                self.ways.append(self.make_free())
                self.make_free = None
            self.parts = self.ways[turn]
            local = self._at(step)
            limit = 0.1 if turn + 1 < 2 and (self.make_free or len(self.ways) > 1) else 0.02
            self.fits = bool((_signed(local[self.tris]) * np.sign(self.signs) > limit * np.abs(self.signs)).all())
            if self.fits:
                self.good, self.way = np.array(step, float), turn
                break
        else:
            self.fits = False
        if not self.fits:
            self.parts = self.ways[self.way]
            local = self._at(self.good)
        self.garment.local = local
        self.garment.recut(self.patterns, self.print.at(local))
        return self.fits

    def undo(self):
        self.garment.local = self.start
        self.garment.recut(self.patterns, None)

    def keep(self, obj):
        """Write the new shape to the mesh."""
        g = self.garment
        remember(obj)
        if obj.name not in drape_running():
            history.clear()
        history.append(Record(obj, g, self.start))
        write(obj, g, self.start, g.local, self.print.at(g.local))
        g.settle(obj, self.patterns)


def drape_running():
    from . import drape

    return drape.running


class Record:
    """What an edit replaced, to take it back while simulating."""

    def __init__(self, obj, garment, start):
        self.name = obj.name
        self.local = start + garment.centre[garment.owner]
        me = obj.data
        self.fabric = _uv(me, "Fabric")
        self.marks = _stored_marks(obj)
        self.seams = [(p.loop_id, p.uid) for p in bpy.context.scene.stitcher.seam_points if p.object_name == obj.name]


def take_back(scene):
    """Undo the last edit made during a simulation. Returns the garment's name."""
    while history:
        record = history.pop()
        obj, g = scene.objects.get(record.name), flat.sheet(scene).get(record.name)
        if obj is None or g is None or len(g.owner) != len(record.local):
            continue
        old = g.local
        g.local = record.local - g.centre[g.owner]
        changed = np.unique(g.owner[np.abs(g.local - old).max(1) > 1e-9]).tolist()
        write(obj, g, old, g.local, record.fabric)
        if np.any(_stored_marks(obj) != record.marks):
            _store_marks(obj, record.marks)
            g.marks = None
            _seam_points(scene, obj, record.seams)
        if changed:
            g.recut(changed, None)
            g.settle(obj, changed)
        flat.touch()
        return record.name
    return None


def _uv(me, name):
    layer = me.uv_layers.get(name)
    if layer is None:
        return None
    out = np.empty(len(me.loops) * 2, np.float32)
    layer.data.foreach_get("uv", out)
    return out.reshape(-1, 2).astype(np.float64)


# -- points added and taken away by hand ---------------------------------


def _stored_marks(obj):
    layer = obj.data.attributes.get(POINT)
    out = np.zeros(len(obj.data.loops), np.float32)
    if layer is not None and len(layer.data) == len(out):
        layer.data.foreach_get("value", out)
    return out


def _store_marks(obj, value):
    me = obj.data
    layer = me.attributes.get(POINT)
    if layer is None:
        layer = me.attributes.new(POINT, "FLOAT", "CORNER")
    layer.data.foreach_set("value", value.astype(np.float32))


def marks_of(garment):
    """Per place: 1 for an added point, -1 for one taken away, 0 to go by the shape."""
    if garment.marks is None:
        garment.marks = np.zeros(len(garment.owner))
        obj = bpy.data.objects.get(garment.name)
        if obj is not None and POINT in obj.data.attributes:
            garment.marks[garment.corners] = _stored_marks(obj)
    return garment.marks


def _mark(obj, garment, places, value):
    marks_of(garment)[places] = value
    stored = _stored_marks(obj)
    stored[np.isin(garment.corners, places)] = value
    _store_marks(obj, stored)


def _seam_points(scene, obj, wanted):
    """Segment points of a garment, as (outline, uid): sewing starts at them."""
    from . import detection, properties

    props = scene.stitcher
    if obj.name not in properties.tracked_names(props):
        return
    for n in reversed(range(len(props.seam_points))):
        if props.seam_points[n].object_name == obj.name:
            props.seam_points.remove(n)
    where = {v.uid: (loop.loop_id, v) for b in props.object_boundaries if b.object_name == obj.name
             for loop in b.loops for v in loop.vertices}
    for _loop, uid in wanted:
        if uid in where:
            detection.add_point(props, obj.name, *where[uid])
    detection.rebuild_segments(scene)


def _change_seam_points(scene, obj, vertices, add):
    """Segments begin and end where the pattern has points. What is sewn stays sewn."""
    from . import identity

    uids = identity.read_uids(obj)
    if uids is None:
        return
    mine = {int(uids[v]) for v in vertices}
    now = {p.uid: p.loop_id for p in scene.stitcher.seam_points if p.object_name == obj.name}
    if add:
        now.update({u: 0 for u in mine if u not in now})
    else:
        now = {u: k for u, k in now.items() if u not in mine}
    _seam_points(scene, obj, [(k, u) for u, k in now.items()])


def add_point(scene, obj, garment, outline, spot, match=True):
    """A new point on the border at ``spot`` (see Outline.spot), and on the pieces cut
    the same. The mesh gets a new vertex there, unless there is one within reach or the
    garment is being simulated. Returns the garment as it is then, and the new place."""
    from . import identity, outline as lines

    def local(s):
        return garment.local[s[0]] * (1 - s[2]) + garment.local[s[1]] * s[2]

    spots = [(outline.pattern, spot)]
    for p, turn, shift in twins_of(obj, garment, outline.pattern, outline, match):
        there, far = Outline(garment, p).nearest(turn @ local(spot) + shift)
        new = all(q != p or np.linalg.norm(local(there) - local(other)) > 0.004 for q, other in spots)
        if far < 0.004 and new:
            spots.append((p, there))
    live = obj.name in drape_running()
    if live:
        history.append(Record(obj, garment, garment.local.copy()))
    # In a fine, heavy mesh the nearest vertex is near enough, and seconds faster
    fine = 0.003 if len(obj.data.vertices) > 100000 else 0.0015
    ready, splits = [], {}  # (which spot, vertex); (vertex, vertex) -> (share, which spots)
    for at, (p, (a, b, t)) in enumerate(spots):
        long = float(np.linalg.norm(garment.local[a] - garment.local[b]))
        near = min(t, 1 - t)
        if live or near * long < fine or near < 0.05:
            ready.append((at, int(garment.place_of[a if t < 0.5 else b])))
            continue
        u, v = int(garment.place_of[a]), int(garment.place_of[b])
        if (v, u) in splits:  # the other side of a joined seam
            splits[(v, u)][1].append(at)
        else:
            splits.setdefault((u, v), (t, []))[1].append(at)
    if splits:
        identity.ensure_uids(scene, [obj])
        uids = identity.read_uids(obj)
        known = {at: int(uids[v]) for at, v in ready}
        made = lines.split_edges(scene, obj, {
            (int(uids[u]), int(uids[v])): [t] for (u, v), (t, _at) in splits.items()})
        index = identity.index_map(obj)
        fresh = [index[new] for run in made.values() for new in run]
        ready = [(at, index[u]) for at, u in known.items()]
        for (u, v), (_t, which) in splits.items():
            ready += [(at, index[made[(int(uids[u]), int(uids[v]))][0]]) for at in which]
        # Blender gave the new corners something in between their neighbours'
        stored = _stored_marks(obj)
        stored[np.isin(flat._get(obj.data.loops, "vertex_index", len(obj.data.loops)), fresh)] = 0
        _store_marks(obj, stored)
        garment = flat.sheet(scene)[obj.name]
    first = None
    for at, vertex in ready:
        places = np.nonzero((garment.place_of == vertex) & (garment.owner == spots[at][0]))[0]
        _mark(obj, garment, places, 1)
        if at == 0:
            first = int(places[0])
    _change_seam_points(scene, obj, [v for _at, v in ready], True)
    flat.stamp(obj, garment)
    flat.touch()
    return garment, first


def _sewn_ends(scene, name):
    """Vertices where a sewing starts or ends."""
    used = {r.segment_id for p in scene.sew_pairs for g in (p.group_a, p.group_b) for r in g}
    return {seg.vertices[k].vertex_index for seg in scene.stitcher.seam_segments
            if seg.object_name == name and seg.segment_id in used and len(seg.vertices) for k in (0, -1)}


def _open_corners(scene, obj, garment, corners):
    """A corner cut by a single triangle would be squashed flat with the corner. Another
    vertex on the triangle's inner edge gives it room. True if the mesh changed."""
    from . import identity, outline as lines

    splits = {}
    identity.ensure_uids(scene, [obj])
    uids = identity.read_uids(obj)
    for pattern, place in corners:
        t = garment.tris[garment.tri_owner == pattern]
        t = t[(t == place).any(1)]
        if len(t) == 1:
            a, b = (int(uids[garment.place_of[p]]) for p in t[0] if p != place)
            if (b, a) not in splits:
                splits[(a, b)] = [0.5]
    if splits:
        lines.split_edges(scene, obj, splits)
    return bool(splits)


def remove_point(scene, obj, garment, outline, i, k, match=True):
    """Take a point away: the border runs straight from the point before to the one
    after. A point on a smooth curve just goes. Returns "GONE", or why not: "FEW" points
    would be left, it would "FOLD", or it is "SEWN": then it is on the straight line,
    but stays, as a sewing ends there. The garment may be read anew: ask flat.sheet."""
    pts, run = outline.points[i], outline.runs[i]
    n = len(pts)
    if n <= 3:
        return "FEW"
    here = garment.local[run]
    a, c, b = here[pts[k - 1]], here[pts[k]], here[pts[(k + 1) % n]]
    before, after = outline.length(i, (k - 1) % n), outline.length(i, k)
    goal = a + (b - a) * before / max(before + after, 1e-12)
    # Is it a corner, or does the border bend there no more than next to it?
    step = np.roll(here, -1, 0) - here
    back = np.roll(step, 1, 0)
    turn = np.abs(np.arctan2(back[:, 0] * step[:, 1] - back[:, 1] * step[:, 0], (back * step).sum(1)))
    around = turn[(pts[k] + np.array([-3, -2, 2, 3])) % len(run)]
    corner = turn[pts[k]] > max(math.radians(1), 2.5 * float(np.median(around)))

    # The same point on the pieces cut the same
    twins = []
    for p, turned, shift in twins_of(obj, garment, outline.pattern, outline, match):
        other, there = Outline(garment, p, scene.stitcher), turned @ c + shift
        far = [(float(np.linalg.norm(garment.local[r[q]] - there, axis=1).min()), m,
                int(np.linalg.norm(garment.local[r[q]] - there, axis=1).argmin()))
               for m, (r, q) in enumerate(zip(other.runs, other.points))]
        if far and min(far)[0] < 0.004:
            m, q = min(far)[1:]
            itself = other.runs[m][other.points[m][q]] == run[pts[k]]
            if not itself:
                twins.append((other, m, q))

    if corner and np.linalg.norm(goal - c) > 1e-5:
        place = int(run[pts[k]])
        at = [(outline.pattern, place)] + [(o.pattern, int(o.runs[m][o.points[m][q]])) for o, m, q in twins]
        if obj.name not in drape_running() and _open_corners(scene, obj, garment, at):
            garment = flat.sheet(scene)[obj.name]
            outline = Outline(garment, outline.pattern, scene.stitcher)
            twins = [(Outline(garment, o.pattern, scene.stitcher), p) for (o, _m, _q), (_o, p) in zip(twins, at[1:])]
            twins = [(o, *found) for o, p in twins if (found := o.find(p))]
            i, k = outline.find(place)
        edit = Edit(obj, garment, outline, i, outline.follow_points(i, {k}), match)
        if not edit.move(goal - c):
            edit.undo()
            return "FOLD"
        edit.keep(obj)
    elif obj.name in drape_running():
        history.append(Record(obj, garment, garment.local.copy()))

    sewn, answer, gone = _sewn_ends(scene, obj.name), "GONE", []
    for o, border, at in [(outline, i, k), *twins]:
        r, q = o.runs[border], o.points[border]
        # This one, and what was hidden behind it: a corner is often several places
        first, last = int(q[at - 1]), int(q[(at + 1) % len(q)])
        between = r[np.arange(first + 1, last + (len(r) if last <= first else 0)) % len(r)]
        place = int(r[q[at]])
        if int(garment.place_of[place]) in sewn:
            if o is outline:
                answer = "SEWN"
            continue
        near = np.linalg.norm(garment.local[between] - garment.local[place], axis=1) < 0.02
        hidden = between[near & (marks_of(garment)[between] < 0.99)]
        _mark(obj, garment, np.union1d(hidden, [place]), -1)
        gone += garment.place_of[np.union1d(hidden, [place])].tolist()
    if gone:
        _change_seam_points(scene, obj, gone, False)
    flat.stamp(obj, garment)
    flat.touch()
    return answer


class _Print:
    """The print of the fabric: it stays put on the cloth when the cut changes,
    so a larger piece shows more of it."""

    def __init__(self, obj, garment, corners, patterns):
        self.uv = _uv(obj.data, "Fabric")
        self.corners, self.parts = corners, []
        if self.uv is None:
            return
        for p in patterns:
            mine = np.unique(garment.tri_corner[garment.tri_owner == p])
            place = garment.local[corners[mine]]
            a = np.column_stack([place, np.ones(len(place))])
            fit = linalg.lstsq(a, self.uv[mine], rcond=None)[0]
            self.parts.append((mine, place, fit[:2]))

    def at(self, local):
        if self.uv is None:
            return None
        out = self.uv.copy()
        for mine, was, turn in self.parts:
            out[mine] += (local[self.corners[mine]] - was) @ turn
        return out


def layout(garment, local=None):
    """Flat place of every mesh corner, metres."""
    local = garment.local if local is None else local
    return (local + garment.centre[garment.owner])[flat.corners_of(garment)]


def remember(obj):
    """Before the first edit: keep the shape the cloth was draped from."""
    me = obj.data
    if WORN in me.attributes:
        return
    uv = _uv(me, flat.layer_name(obj)) * flat.scale_of(obj)
    set_worn(obj, uv)


def set_worn(obj, places):
    me = obj.data
    layer = me.attributes.get(WORN)
    if places is None:
        if layer is not None:
            me.attributes.remove(layer)
        return
    if layer is None:
        layer = me.attributes.new(WORN, "FLOAT_VECTOR", "CORNER")
    layer.data.foreach_set("vector", np.column_stack([places, np.zeros(len(places))]).astype(np.float32).ravel())


def progress(tris, owner, before, now, old, new):
    """How far cloth has grown from its old cut to the new one: 0 to 1 per pattern.

    ``before`` and ``now`` are 3D points and ``old`` and ``new`` flat ones, per
    corner of ``tris``. What was stretched or folded before still counts as such."""
    def long(p):
        return np.concatenate([np.linalg.norm(p[tris[:, i]] - p[tris[:, j]], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))])

    a, b, x0, x1 = long(old), long(new), long(before), long(now)
    was, change = x1 * a / np.maximum(x0, 1e-9) - a, b - a
    who = np.tile(owner, 3)
    count = int(owner.max()) + 1
    up, down = np.bincount(who, was * change, count), np.bincount(who, change ** 2, count)
    size = np.bincount(who, a ** 2, count)
    out = np.ones(count)
    cut = down > 1e-8 * np.maximum(size, 1e-15)
    out[cut] = np.clip(up[cut] / down[cut], 0, 1)
    return out


def get_worn(obj):
    layer = obj.data.attributes.get(WORN)
    if layer is None or len(layer.data) != len(obj.data.loops):
        return None
    out = np.empty(len(layer.data) * 3, np.float32)
    layer.data.foreach_get("vector", out)
    return out.reshape(-1, 3)[:, :2].astype(np.float64)


def write(obj, garment, old, new, fabric):
    """Store a new flat shape: the pattern UV map, MD's layout and the print."""
    me = obj.data
    corners = flat.corners_of(garment)
    moved = new - old
    name = flat.layer_name(obj)
    uv = _uv(me, name)
    uv += moved[corners] / flat.scale_of(obj)
    me.uv_layers[name].data.foreach_set("uv", uv.astype(np.float32).ravel())
    if fabric is not None:
        me.uv_layers["Fabric"].data.foreach_set("uv", fabric.astype(np.float32).ravel())
    layer = me.attributes.get("md_layout")
    if layer is not None:  # one place per vertex: a joined one follows the piece it is filed under
        flat3 = np.empty(len(me.vertices) * 3, np.float32)
        layer.data.foreach_get("vector", flat3)
        flat3 = flat3.reshape(-1, 3)
        was = old + garment.centre[garment.owner]
        mine = np.abs(flat3[garment.place_of, :2] - was).max(1) < 2e-4
        flat3[garment.place_of[mine], :2] += moved[mine]
        layer.data.foreach_set("vector", flat3.ravel())
    me.update()
    flat.stamp(obj, garment)


def prepare(obj):
    """Give a garment not from MD a pattern shape of its own to edit."""
    from . import drape

    me = obj.data
    if "md_pattern" in me.attributes or flat.PATTERN in me.uv_layers:
        flat.scale_of(obj)
        return
    try:
        drape.lay_flat(obj)
    except ValueError:
        pass
    if flat.PATTERN not in me.uv_layers:  # as the 2D window shows it now
        g = flat.FlatGarment(obj)
        active = me.uv_layers.active.name
        layer = me.uv_layers.new(name=flat.PATTERN, do_init=False)
        if layer is None:
            raise ValueError(f"{obj.name} has no room for another UV map")
        layer.data.foreach_set("uv", layout(g).astype(np.float32).ravel())
        me.uv_layers.active = me.uv_layers[active]
        obj["md_layout_scale"] = 1.0
    flat.reread(obj.name)

