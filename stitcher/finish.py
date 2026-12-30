"""The finish of a garment: cloth with a thickness, and edges the way they are sewn.

``build`` works out the finished mesh once. Each of its points hangs on the thin
garment: on a place of its surface, so far along the normal and so far out over the
edge. The Finish modifier only has to put the points there, so the finish follows
the garment through poses, simulation and sculpting.

A hem lies where the cloth would lie if it were turned: its depth is measured on
the flat pattern. No bpy in here.
"""

import math
from dataclasses import dataclass, field

import numpy as np
from mathutils.bvhtree import BVHTree

RAW, SOFT, HEM, ROLLED, BOUND, PIPED = range(1, 7)
SIDED = {HEM, ROLLED}  # these lie on one side of the cloth
OUTER, INNER, EDGE, TRIM = range(4)  # parts; a trim is cloth of its own
NEAR = 0.004  # how far from the edge the way outwards is measured, metres
CORNER = math.radians(50)  # an opening ends where its edge turns more than this
FOLDED = 0.06  # cloth folded back lies nearer than this to what it covers, metres
OPEN = 0.6  # nothing within this distance: one can see it
STRIP = 0.25  # how much such a strip counts for the way out over its folds
SETTLE = 0.08  # a hem changes sides only if that is right for more than this length


@dataclass
class Thin:
    """The garment as arrays."""

    co: np.ndarray  # points, metres
    normal: np.ndarray  # and their normals
    corner: np.ndarray  # vertex per corner
    start: np.ndarray  # first corner per face
    total: np.ndarray  # corners per face
    uv: np.ndarray  # per corner
    pattern: np.ndarray  # per face
    back: np.ndarray = None  # per face: its right side is on the other side
    loop: np.ndarray = None  # per corner: which one it is in the mesh

    def __post_init__(self):
        count = len(self.corner)
        if self.back is None:
            self.back = np.zeros(len(self.start), bool)
        if self.loop is None:
            self.loop = np.arange(count)
        self.face = np.repeat(np.arange(len(self.start)), self.total)
        self.next = np.arange(count) + 1
        self.next[self.start + self.total - 1] = self.start
        self.prev = np.empty(count, np.int64)
        self.prev[self.next] = np.arange(count)
        a, b = self.corner, self.corner[self.next]
        n = len(self.co) + 1
        self.edge = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
        _, back, many = np.unique(self.edge, return_inverse=True, return_counts=True)
        back = back.reshape(-1)
        self.free = many[back] == 1
        own = back.astype(np.int64) * (int(self.pattern.max(initial=0)) + 1) + self.pattern[self.face]
        _, back, many = np.unique(own, return_inverse=True, return_counts=True)
        self.rim = many[back.reshape(-1)] == 1  # the pattern ends here, sewn on or not
        # flat places in metres, whatever size the UVs have now
        first = np.repeat(self.start, self.total)
        k = np.arange(count)
        inside = (k != first) & (self.next[k] != first)
        self.tris = np.stack([first[inside], k[inside], self.next[inside]], 1)
        t = self.tris
        p, q = self.co[self.corner[t]], self.uv[t]
        solid = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
        u, v = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
        flat = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        of = self.pattern[self.face[t[:, 0]]]
        size = int(self.pattern.max(initial=0)) + 1
        on, true = np.bincount(of, flat, size), np.bincount(of, solid, size)
        self.scale = np.sqrt(np.maximum(on, 1e-20) / np.maximum(true, 1e-20))  # UV per metre
        self.scale[on <= 1e-14] = 1.0
        self.flat = self.uv / self.scale[self.pattern[self.face]][:, None]


@dataclass
class Look:
    """What the finish should be. Metres."""

    thickness: float = 0.002
    segments: int = 3  # round a fold
    rows: int = 2  # across a hem
    inside: str = "FULL"  # or BAND, NONE
    band: float = 0.05
    edge_uv: str = "OWN"  # or SHARED: folded back over the pattern's own UVs
    limit: bool = True  # thinner where the cloth is folded too tight


@dataclass
class Finished:
    points: int = 0
    on: np.ndarray = None  # three vertices each point lies between, and how much of each
    share: np.ndarray = None
    by: np.ndarray = None  # the same for a place a little further in, to know the way out
    by_share: np.ndarray = None
    up: np.ndarray = None  # along the normal
    out: np.ndarray = None  # over the edge
    faces: list = field(default_factory=list)
    uv: np.ndarray = None  # per corner
    part: np.ndarray = None  # per face
    source: np.ndarray = None  # face of the thin garment, per face
    sharp: set = field(default_factory=set)  # pairs of points


# -- one direction for the whole garment ------------------------------------


def turned_over(corner, start, total, pattern, weight):
    """Faces to reverse so that neighbours agree. Where a lapel facing is sewn on, the right
    side of one pattern meets the wrong side of the other; a thickness needs one direction
    all the same. The larger part of each sewn-together piece keeps its own."""
    count, n = len(corner), int(corner.max(initial=0)) + 1
    face = np.repeat(np.arange(len(start)), total)
    nxt = np.arange(count) + 1
    nxt[start + total - 1] = start
    a, b = corner, corner[nxt]
    key = np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    k, f, up = key[order], face[order], (a < b)[order]
    first = np.nonzero(np.concatenate([[True], k[1:] != k[:-1]]))[0]
    first = first[np.diff(np.concatenate([first, [count]])) == 2]
    f0, f1, same = f[first], f[first + 1], up[first] == up[first + 1]
    if not same.any():
        return np.zeros(len(start), bool)
    # Pattern by pattern: within one, all faces agree
    p, q = pattern[f0], pattern[f1]
    size = int(pattern.max()) + 1
    pair, back = np.unique(np.minimum(p, q) * size + np.maximum(p, q), return_inverse=True)
    votes = np.bincount(back.reshape(-1), np.where(same, -1.0, 1.0))
    parent, odd = list(range(size)), [False] * size

    def find(x):
        flip = False
        while parent[x] != x:
            flip ^= odd[x]
            x = parent[x]
        return x, flip

    for i in np.argsort(-np.abs(votes), kind="stable").tolist():
        x, y = divmod(int(pair[i]), size)
        (rx, fx), (ry, fy) = find(x), find(y)
        if rx != ry and votes[i]:
            parent[ry], odd[ry] = rx, fx ^ fy ^ bool(votes[i] < 0)
    found = [find(x) for x in range(size)]
    root, flip = np.array([x for x, _f in found]), np.array([f for _x, f in found])
    area = np.bincount(pattern, weight, size)
    more = np.bincount(root, np.where(flip, area, -area), size) > 0  # the flipped part is the larger
    return (flip ^ more[root])[pattern]


def one_way(co, corner, start, total, uv, pattern):
    """The garment as arrays, all its faces in one direction."""
    face = np.repeat(np.arange(len(start)), total)
    middle = np.stack([np.bincount(face, co[corner, k], len(start)) for k in range(3)], 1) / total[:, None]
    nxt = np.arange(len(corner)) + 1
    nxt[start + total - 1] = start
    cross = np.cross(co[corner] - middle[face], co[corner[nxt]] - middle[face])
    back = turned_over(corner, start, total, pattern, np.bincount(face, np.linalg.norm(cross, axis=1), len(start)))
    loop = np.arange(len(corner))
    if back.any():
        turn = back[face]
        loop[turn] = (2 * start[face] + total[face] - 1 - loop)[turn]
    thin = Thin(co, None, corner[loop], start, total, uv[loop], pattern, back, loop)
    thin.normal = normals_of(thin, co)
    return thin


def normals_of(thin, co):
    """Vertex normals as Blender has them: each face counts by its angle."""
    p = co[thin.corner]
    cross = np.cross(p, p[thin.next])
    face = np.stack([np.bincount(thin.face, cross[:, k], len(thin.start)) for k in range(3)], 1)
    a, b = _unit(p[thin.next] - p), _unit(p[thin.prev] - p)
    angle = np.arccos(np.clip((a * b).sum(1), -1, 1))
    each = _unit(face)[thin.face] * angle[:, None]
    return _unit(np.stack([np.bincount(thin.corner, each[:, k], len(co)) for k in range(3)], 1))


# -- openings ---------------------------------------------------------------


def openings(thin):
    """The open edges of the garment as runs of corners: neckline, cuffs, hems. A run
    ends at a corner of the cloth, and goes on across a seam. A cuff is no corner however
    few sides it has: what counts is the angle of the cloth itself."""
    todo = np.nonzero(thin.free)[0]
    starts = {}
    for c in todo.tolist():
        starts.setdefault(int(thin.corner[c]), []).append(c)
    along = thin.co[thin.corner[thin.next[todo]]] - thin.co[thin.corner[todo]]
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-12)[:, None]
    way = dict(zip(todo.tolist(), along))
    here = thin.co[thin.corner]
    a, b = _unit(here[thin.next] - here), _unit(here[thin.prev] - here)
    angle = np.bincount(thin.corner, np.arccos(np.clip((a * b).sum(1), -1, 1)), len(thin.co))

    def follow(c):
        options = starts.get(int(thin.corner[thin.next[c]]), ())
        if not options:
            return None, True
        best = max(options, key=lambda o: float(way[c] @ way[o]))
        return best, abs(math.pi - float(angle[thin.corner[best]])) > CORNER

    after = {c: follow(c) for c in todo.tolist()}
    before = {}
    for c, (o, turned) in after.items():
        if o is not None and not turned and o not in before:
            before[o] = c
    runs, seen = [], set()
    for first in sorted(todo.tolist(), key=lambda c: c in before):
        if first in seen:
            continue
        run, c = [], first
        while c is not None and c not in seen:
            seen.add(c)
            run.append(c)
            o, _turned = after[c]
            c = o if o is not None and before.get(o) == c else None
        runs.append(run)

    def length(run):
        a = thin.corner[run]
        return float(np.linalg.norm(thin.co[thin.corner[thin.next[run]]] - thin.co[a], axis=1).sum())

    return sorted(((run, length(run)) for run in runs), key=lambda r: -r[1])


# -- profiles ---------------------------------------------------------------


@dataclass
class Profile:
    """A cut across an edge: from the outside of the cloth, round it, to the inside.
    Rows of (up, out, depth), and where the end of the edge is closed towards."""

    rings: list
    cap: list
    from_shell: bool  # begins at the cloth's own edge
    to_shell: bool  # and ends at the inner one
    part: int = EDGE
    hard: tuple = ()  # rings with a sharp edge


def _arc(count, first, last):
    return [first + (last - first) * k / count for k in range(count + 1)]


def _other_way(cut):
    """The same edge turned to the outside of the cloth."""
    last = len(cut.rings) - 1

    def turn(rows):
        return [(-u, o, d) for u, o, d in reversed(rows)]

    return Profile(turn(cut.rings), turn(cut.cap), cut.to_shell, cut.from_shell, cut.part,
                   tuple(last - k for k in cut.hard))


def profiles(kind, width, look):
    if kind < 0:  # turned to the outside
        return [_other_way(cut) for cut in profiles(-kind, width, look)]
    t, n = look.thickness, max(2, look.segments)
    raw = Profile([(t / 2, 0, 0), (-t / 2, 0, 0)], [], True, True, hard=(0, 1))
    if kind == SOFT:
        ring = [(t / 2 * math.cos(a), t / 2 * math.sin(a), 0) for a in _arc(n, 0, math.pi)]
        return [Profile(ring, [ring[0] if 2 * k <= n else ring[n] for k in range(n + 1)], True, True, hard=(0, n))]
    if kind == HEM:
        # Cloth turned over once: the fold is two cloths thick
        fold = [(-t / 2 + t * math.cos(a), 0.7 * t * math.sin(a), 0) for a in _arc(n, 0, math.pi)]
        rows = max(1, look.rows)
        back = [(-1.5 * t, 0, width * k / rows) for k in range(1, rows + 1)]
        end = [(-t / 2, 0, width)]
        return [Profile(fold + back + end, [(-t / 2, 0, d) for _u, _o, d in fold + back + end], True, False,
                        hard=(0, n, n + rows))]
    if kind == ROLLED:
        r = max(width / 2, 0.51 * t)
        end = 2 * math.pi - math.acos(max(-1.0, 1 - t / r)) if t < 2 * r else 1.5 * math.pi
        n = max(5, 2 * n)
        ring = [(t / 2 - r + r * math.cos(a), r * math.sin(a), 0) for a in _arc(n, 0, end)]
        return [Profile(ring, [(t / 2 - r, 0, 0)] * (n + 1), True, False, hard=(0,))]
    if kind == BOUND:
        tape = min(t, 0.001)
        r, rows = t / 2 + tape, max(1, look.rows - 1)
        top = [(t / 2, 0, width)] + [(r, 0, width * (1 - k / rows)) for k in range(rows)]
        turn = [(r * math.cos(a), r * math.sin(a), 0) for a in _arc(n, 0, math.pi)]
        low = [(-u, o, d) for u, o, d in reversed(top)]
        rings = top + turn + low
        cap = [(max(-t / 2, min(t / 2, u)), 0, d) for u, _o, d in rings]
        return [raw, Profile(rings, cap, False, False, TRIM,
                             hard=(1, len(top), len(top) + n, len(rings) - 2))]
    if kind == PIPED:
        r, n = max(width / 2, 0.6 * t), max(6, 2 * n)
        ring = [(r * math.sin(a), 0.75 * r + r * math.cos(a), 0) for a in _arc(n, math.pi - 0.15, 0.15 - math.pi)]
        return [raw, Profile(ring, [(0, 0.75 * r, 0)] * (n + 1), False, False, TRIM)]
    return [raw]


def reach(profile):
    """How far along the cloth each ring of a profile is."""
    at = np.array([(o - d, u) for u, o, d in profile.rings])
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(at, axis=0), axis=1))])


# -- the way along the flat pattern -----------------------------------------


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-15)


class _Sides:
    """For both ends of every open edge: the way a hem goes in, and the way UVs go out."""

    def __init__(self, thin, style):
        self.edges = np.nonzero(thin.free)[0]
        flat, nxt = thin.flat, thin.next
        rim = np.nonzero(thin.rim)[0]
        middle = np.stack([np.bincount(thin.face, flat[:, k], len(thin.start)) for k in (0, 1)], 1)
        middle /= thin.total[:, None]
        along = _unit(flat[nxt] - flat)
        inward = np.stack([-along[:, 1], along[:, 0]], 1)
        wrong = ((middle[thin.face] - flat) * inward).sum(1) < 0
        inward[wrong] *= -1

        def table(corners, vertex):
            out = {}
            for c, v, p in zip(corners.tolist(), vertex.tolist(), thin.pattern[thin.face[corners]].tolist()):
                out.setdefault((p, v), []).append(c)
            return out

        begin, end = table(rim, thin.corner[rim]), table(rim, thin.corner[nxt[rim]])
        self.into, self.uv_out, self.other = [], [], []
        for at_end in (False, True):
            here = nxt[self.edges] if at_end else self.edges
            other = np.empty(len(self.edges), np.int64)
            for i, (c, h) in enumerate(zip(self.edges.tolist(), here.tolist())):
                options = (begin if at_end else end).get((int(thin.pattern[thin.face[c]]), int(thin.corner[h])), [c])
                if len(options) > 1:
                    options = [min(options, key=lambda o: float(np.linalg.norm(
                        flat[o if at_end else nxt[o]] - flat[h])))]
                other[i] = options[0]
            n, m = inward[self.edges], inward[other]
            away = along[other] if at_end else -along[other]
            dot = (n * m).sum(1)
            miter = np.where((dot > -0.75)[:, None], (n + m) / np.maximum(1 + dot, 0.25)[:, None], n)
            lean = (away * n).sum(1)
            side = np.where((lean > 0.4)[:, None], away / np.maximum(lean, 0.4)[:, None], n)
            open_ = thin.free[other]
            same = open_ & (style[other] == style[self.edges])
            self.into.append(np.where(same[:, None], miter, side))
            self.uv_out.append(-np.where(open_[:, None], miter, side))
            self.other.append(other)


def _locate(thin, wanted):
    """Places on the flat patterns as places on the garment. ``wanted`` holds
    (pattern, x, y); outside its pattern a place goes to the nearest inside."""
    wanted = np.asarray(wanted, float).reshape(-1, 3)
    on, share = np.zeros((len(wanted), 3), np.int64), np.zeros((len(wanted), 3))
    of = thin.pattern[thin.face[thin.tris[:, 0]]]
    for p in np.unique(wanted[:, 0]).astype(int):
        mine = np.nonzero(wanted[:, 0] == p)[0]
        tris = thin.tris[of == p]
        flat = np.column_stack([thin.flat[tris.reshape(-1)], np.zeros(3 * len(tris))])
        tree = BVHTree.FromPolygons(flat.tolist(), np.arange(3 * len(tris)).reshape(-1, 3).tolist())
        for i in mine.tolist():
            place, _normal, t, _far = tree.find_nearest((wanted[i, 1], wanted[i, 2], 0))
            a, b, c = flat[3 * t:3 * t + 3, :2]
            q = np.array(place[:2])
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(area) < 1e-18:
                w = np.array([1.0, 0, 0])
            else:
                u = ((q[0] - a[0]) * (c[1] - a[1]) - (q[1] - a[1]) * (c[0] - a[0])) / area
                v = ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])) / area
                w = np.clip([1 - u - v, u, v], 0, 1)
            on[i], share[i] = thin.corner[tris[t]], w / w.sum()
    return on, share


def _room(thin):
    """How thick the cloth can be on its outside and inside before a fold in it
    closes up, per vertex."""
    n = len(thin.co)
    a, b = thin.corner, thin.corner[thin.next]
    d, dn = thin.co[b] - thin.co[a], thin.normal[b] - thin.normal[a]
    long, turn = np.linalg.norm(d, axis=1), np.linalg.norm(dn, axis=1)
    radius = np.where(turn > 1e-6, long / np.maximum(turn, 1e-6), np.inf) * 0.9
    bulging = (d * dn).sum(1) > 0
    outside, inside = np.full(n, np.inf), np.full(n, np.inf)
    for v in (a, b):
        np.minimum.at(inside, v[bulging], radius[bulging])
        np.minimum.at(outside, v[~bulging], radius[~bulging])
    return outside, inside


def _even(thin):
    """Longer normals at creases, so the thickness stays even."""
    p = thin.co[thin.corner[thin.tris]]
    normal = _unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    total, count = np.zeros(len(thin.co)), np.zeros(len(thin.co))
    for k in range(3):
        v = thin.corner[thin.tris[:, k]]
        np.add.at(total, v, np.maximum((thin.normal[v] * normal).sum(1), 0.2))
        np.add.at(count, v, 1)
    return 1 / np.clip(total / np.maximum(count, 1), 0.5, 1)


def _folds(thin):
    """Where cloth is folded flat on itself, as along the front edge of a lapel. The
    normals there are the little that is left of two opposite ones, and point anywhere.

    Per vertex: how far the cloth is from folded flat, 0 to 1; whether the crook of the
    fold is on the upper side; the way out over the fold, on the outer side of all its faces;
    and three vertices with their shares, for a place on the way in."""
    n = len(thin.co)
    p = thin.co[thin.corner[thin.tris]]
    normal = _unit(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]))
    lean, many, off = np.zeros(n), np.zeros(n), np.zeros(n)
    for k in range(3):
        v = thin.corner[thin.tris[:, k]]
        np.add.at(lean, v, (thin.normal[v] * normal).sum(1))
        np.add.at(off, v, ((thin.co[v] - p.mean(1)) * thin.normal[v]).sum(1))
        np.add.at(many, v, 1)
    room = np.clip((lean / np.maximum(many, 1) - 0.2) / 0.3, 0, 1)
    room[many == 0] = 1
    strip = np.logical_and.reduceat((room < 1)[thin.corner], thin.start)  # one quad wide, between two folds
    way, by, share = np.zeros((n, 3)), np.repeat(np.arange(n)[:, None], 3, 1), np.tile([1.0, 0, 0], (n, 1))
    tight = np.nonzero(room < 1)[0]
    corners = np.nonzero(np.isin(thin.corner, tight))[0]
    here = thin.co[thin.corner]
    face = _unit(np.cross(here[thin.next] - here, here[thin.prev] - here))[corners]
    middle = np.stack([np.bincount(thin.face, here[:, k]) for k in range(3)], 1) / thin.total[:, None]
    inward = _unit(middle[thin.face[corners]] - here[corners])
    of = thin.corner[corners]
    order = np.argsort(of, kind="stable")
    ends = np.searchsorted(of[order], tight, side="right")
    begins = np.searchsorted(of[order], tight)
    for v, a, b in zip(tight.tolist(), begins.tolist(), ends.tolist()):
        mine = order[a:b]
        facing = face[mine]
        # The two sides of the fold: faces that look one way, and those that look back
        pair = np.unravel_index(np.argmin(facing @ facing.T), (len(mine), len(mine)))
        one = facing @ facing[pair[0]] >= facing @ facing[pair[1]]
        if one.all() or not one.any():
            room[v] = 1
            continue
        into = sum(_unit(inward[mine[s]].mean(0)) for s in (one, ~one))
        if np.linalg.norm(into) < 0.5:
            room[v] = 1
            continue
        out = facing if off[v] >= 0 else -facing
        way[v] = _outside_all(-_unit(into), out)
        narrow = strip[thin.face[corners[mine]]]
        if narrow.any():
            # Such a strip has no other points to give it a thickness. With one on either
            # side, as on a strap, these cancel out
            way[v] = _unit(way[v] + STRIP * out[narrow].sum(0) / 2)
        near = np.unique(np.concatenate([thin.corner[thin.start[f]:thin.start[f] + thin.total[f]]
                                         for f in thin.face[corners[mine]]]))
        by[v, 1:], x = _towards(thin.co[near[near != v]] - thin.co[v], -way[v], near[near != v])
        share[v] = 1 - x.sum(), *x
    return room, off < 0, way, by, share


def _outside_all(way, normals):
    """The direction near ``way`` that is as far as can be on the outer side of every
    face around a point. Not even 0 is possible where they look opposite ways, but some
    directions are much worse than others."""
    best, found = float((normals @ way).min()), way
    for step in 0.5 / np.arange(1, 41):
        way = _unit(way + step * normals[np.argmin(normals @ way)])
        now = float((normals @ way).min())
        if now > best + 1e-3:
            best, found = now, way
    return found


def _towards(offsets, way, ids):
    """Two neighbours, and how much of each, that together lead in a direction."""
    i, j = np.triu_indices(len(offsets), 1)
    a, b = offsets[i], offsets[j]
    long = float(np.linalg.norm(offsets, axis=1).mean())
    aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
    wa, wb = a @ way * long, b @ way * long
    det = aa * bb - ab * ab
    good = det > 1e-3 * aa * bb
    det = np.where(good, det, 1)
    x = np.stack([(wa * bb - wb * ab) / det, (wb * aa - wa * ab) / det], 1)
    miss = np.linalg.norm(a * x[:, :1] + b * x[:, 1:] - way * long, axis=1) / long + 0.02 * np.abs(x).sum(1)
    k = int(np.argmin(np.where(good, miss, np.inf)))
    return (ids[i[k]], ids[j[k]]), x[k]


def _onto(detail, centre, normal, pattern):
    """The places of faces on the detailed garment: (places, normals, and that garment's own
    normals), with the right side where these faces have it. None if it is somewhere else now."""
    points, tris, owner = detail
    q = points[tris]
    flat = _unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))
    place, facing, away = centre.copy(), normal.copy(), np.zeros(len(centre))
    for p in np.unique(pattern).tolist():
        ids = np.nonzero(owner == p)[0]
        if not len(ids):
            return None
        used, corner = np.unique(tris[ids], return_inverse=True)
        tree = BVHTree.FromPolygons(points[used].tolist(), corner.reshape(-1, 3).tolist())
        for f in np.nonzero(pattern == p)[0].tolist():
            at, _normal, t, far = tree.find_nearest(centre[f].tolist())
            place[f], facing[f], away[f] = at, flat[ids[t]], far
        mine = pattern == p
        if (facing[mine] * normal[mine]).sum() < 0:
            facing[mine] *= -1
            flat[ids] *= -1
    if np.median(away) > 0.02:
        return None
    return place, facing, flat


def folded_back(thin, detail=None):
    """Faces that lie the wrong way out, like a lapel: their right side lies on the
    right side of other cloth, and their inside is what one sees.

    Which way they face from the body says nothing: it changes along a lapel while the
    cloth stays the same. Right side on right side happens only where it is folded.
    ``detail`` is the garment this one was made from, as (points, triangles, pattern per
    triangle): large quads are too rough to tell."""
    count = len(thin.start)
    p = thin.co[thin.corner]
    centre = np.stack([np.bincount(thin.face, p[:, k], count) for k in range(3)], 1) / thin.total[:, None]
    q = p[thin.tris]
    cross = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    owner = thin.face[thin.tris[:, 0]]
    normal = _unit(np.stack([np.bincount(owner, cross[:, k], count) for k in range(3)], 1))
    normal[thin.back] *= -1
    points, tris = thin.co, thin.corner[thin.tris]
    flat = _unit(cross) * np.where(thin.back[owner], -1, 1)[:, None]
    if detail is not None:
        moved = _onto(detail, centre, normal, thin.pattern)
        if moved is not None:
            points, tris = detail[0], detail[1]
            centre, normal, flat = moved
    tree = BVHTree.FromPolygons(points.tolist(), tris.tolist())
    side = _unit(np.cross(normal, np.where(np.abs(normal[:, 2:]) < 0.9, (0.0, 0, 1), (1.0, 0, 0))))
    across = np.cross(normal, side)
    rays = [(1, 0, 0), *((0.8, 0.6 * math.cos(a), 0.6 * math.sin(a)) for a in np.arange(4) * math.pi / 2)]
    covered, seen = np.zeros(count, int), np.zeros(count, int)
    for n, u, v in rays:
        out, back = normal * n + side * u + across * v, -normal * n + side * u + across * v
        for f in range(count):
            t = tree.ray_cast((centre[f] + normal[f] * 5e-4).tolist(), out[f].tolist(), FOLDED)[2]
            covered[f] += t is not None and float(flat[t] @ out[f]) < 0
            seen[f] += tree.ray_cast((centre[f] - normal[f] * 5e-4).tolist(), back[f].tolist(), OPEN)[2] is None
    # One face tells little: ask its neighbours in the same pattern too, some 5 cm around
    score = np.minimum(covered, seen) / len(rays)
    area = np.maximum(np.bincount(owner, np.linalg.norm(cross, axis=1), count) / 2, 1e-12)
    order = np.lexsort((thin.pattern[thin.face], thin.edge))
    e, of = thin.edge[order], thin.face[order]
    pair = np.nonzero((e[1:] == e[:-1]) & (thin.pattern[of[1:]] == thin.pattern[of[:-1]]))[0]
    a, b = of[pair], of[pair + 1]
    rounds = int(np.clip((0.05 / math.sqrt(float(np.median(area)))) ** 2, 1, 60))
    for _ in range(rounds):
        total = score * area + np.bincount(a, (score * area)[b], count) + np.bincount(b, (score * area)[a], count)
        score = total / (area + np.bincount(a, area[b], count) + np.bincount(b, area[a], count))
    return score > 0.4


def sides_of(thin, runs, folded):
    """Per corner, for the open edges: 1 if a hem there goes to the inside, -1 if to the
    outside of its own cloth. Along an edge it changes only where a stretch is really folded back."""
    out = np.ones(len(thin.corner), int)
    for run, _long in runs:
        long = np.linalg.norm(thin.co[thin.corner[thin.next[run]]] - thin.co[thin.corner[run]], axis=1)
        wrong = folded[thin.face[run]]
        cost, steps = np.zeros(2), []
        for d, w in zip(long, wrong):
            change = cost[::-1] + SETTLE
            steps.append(change < cost)
            cost = np.minimum(cost, change) + (d * w, d * (not w))
        state = int(cost[1] < cost[0])
        for k in range(len(run) - 1, -1, -1):
            out[run[k]] = -1 if state else 1
            if steps[k][state]:
                state = 1 - state
    return out


def inside_faces(thin, look):
    """Which faces the inside of the garment has."""
    if look.inside == "NONE":
        return np.zeros(len(thin.start), bool)
    if look.inside == "FULL":
        return np.ones(len(thin.start), bool)
    # Along the cloth from the openings inwards
    far = np.full(len(thin.co), np.inf)
    far[thin.corner[thin.free]] = 0
    far[thin.corner[thin.next[thin.free]]] = 0
    a, b = thin.corner, thin.corner[thin.next]
    long = np.linalg.norm(thin.co[a] - thin.co[b], axis=1)
    for _ in range(400):
        was = far.copy()
        np.minimum.at(far, a, was[b] + long)
        np.minimum.at(far, b, was[a] + long)
        if not ((far < was) & (far < look.band)).any():
            break
    near = np.minimum.reduceat(far[thin.corner], thin.start)
    return near < look.band


def build(thin, look, kind, width, inner_uv=None, shown=None):
    """The finished garment. ``kind`` and ``width`` are per corner, for the edge that
    starts there; a negative kind is turned to the right side of its cloth. ``shown`` are
    faces that need an inside in any case.

    There are two layers. The upper one is the right side, but where a pattern is sewn on
    turned over: there it is the lower one."""
    t = look.thickness
    count = len(thin.co)
    styles = {}
    style = np.full(len(thin.corner), -1)
    for c in np.nonzero(thin.free)[0].tolist():
        sort, over = int(kind[c]), bool(thin.back[thin.face[c]])
        if over and abs(sort) in SIDED:
            sort = -sort
        key = sort, round(float(width[c]), 6)
        style[c] = styles.setdefault(key, len(styles))
    cuts = [profiles(*key, look) for key in styles]
    kind_of = [key[0] for key in styles]

    even = _even(thin)
    outside, inside = _room(thin) if look.limit else (np.inf, np.inf)
    high = np.minimum(t / 2 * even, outside)
    low = np.minimum(t / 2 * even, inside)
    room, crook_up, way, fold_by, fold_share = _folds(thin)
    tight = room < 1
    # In the crook of a flat fold there is no room for thickness. On the other side the
    # cloth goes round it: straight out, wherever the normal points
    round_ = np.where(crook_up, low, high)
    straight = np.minimum(round_, t / 2 * 1.2) * (1 - room)
    along = np.where(crook_up, -1, 1) * round_ * room  # what is left along the normal
    turned_up = along + straight * (way * thin.normal).sum(1)
    over = straight * np.sqrt(np.maximum(1 - (way * thin.normal).sum(1) ** 2, 0))
    high = np.where(tight, np.where(crook_up, high * room, turned_up), high)
    low = np.where(tight, np.where(crook_up, -turned_up, low * room), low)

    whole = inside_faces(thin, look)
    if shown is not None:
        whole = whole | shown
    if thin.back.any() and not whole.all():
        # Where the right side changes layers both are needed, or one could see in between
        some = np.zeros((2, count), bool)
        some[thin.back[thin.face].astype(int), thin.corner] = True
        whole = whole | np.logical_or.reduceat((some[0] & some[1])[thin.corner], thin.start)
    upper, lower = whole | ~thin.back, whole | thin.back
    corner_in = lower[thin.face]
    used = np.unique(thin.corner[corner_in])
    inner = np.full(count, -1)
    inner[used] = count + np.arange(len(used))

    own = np.concatenate([np.arange(count), used])
    on = [np.repeat(own[:, None], 3, 1)]
    share = [np.tile([1.0, 0, 0], (len(own), 1))]
    up = [*high.tolist(), *(-low[used]).tolist()]
    out = [*np.where(tight & ~crook_up, over, 0.0).tolist(), *np.where(tight & crook_up, over, 0.0)[used].tolist()]
    by_need = [-1] * len(own)  # which wanted place tells the way out

    faces, uvs, part, source = [], [], [], []
    ends = (thin.start + thin.total).tolist()
    corner = thin.corner.tolist()
    inside_uv = thin.uv if inner_uv is None else inner_uv
    layers = (thin.uv, OUTER), (inside_uv, INNER)
    for f in np.nonzero(upper)[0].tolist():
        s, e = int(thin.start[f]), ends[f]
        its_uv, its_part = layers[int(thin.back[f])]
        faces.append(corner[s:e])
        uvs.append(its_uv[s:e])
        part.append(its_part)
        source.append(f)
    turned = inner[thin.corner].tolist()
    for f in np.nonzero(lower)[0].tolist():
        # Turned over, but from the same corner: both layers split a bent quad alike
        order = [int(thin.start[f]), *range(ends[f] - 1, int(thin.start[f]), -1)]
        faces.append([turned[c] for c in order])
        its_uv, its_part = layers[1 - int(thin.back[f])]
        uvs.append(its_uv[order])
        part.append(its_part)
        source.append(f)

    sharp = set()
    sides = _Sides(thin, style)
    wanted, ring_of, extra_on = [], {}, []
    meets = {}  # (vertex, style): edges, to find where an edge just ends
    for c in sides.edges.tolist():
        for v in (corner[c], corner[int(thin.next[c])]):
            meets[(v, int(style[c]))] = meets.get((v, int(style[c])), 0) + 1

    def ask(pattern, place):
        wanted.append((pattern, place[0], place[1]))
        return len(wanted) - 1

    def add(vertex, pattern, flat, into, outward, ring):
        u, o, depth = ring
        extra_on.append(ask(pattern, flat + into * depth) if depth else -1 - vertex)
        if tight[vertex] and (u > 0) == bool(crook_up[vertex]):
            u *= float(room[vertex])  # an edge that ends in a flat fold: nothing goes into its crook
        up.append(u)
        out.append(o * min(float(np.linalg.norm(into)), 2.0))
        by_need.append(outward)
        return len(up) - 1

    out_of = {}
    for i, c in enumerate(sides.edges.tolist()):
        f = int(thin.face[c])
        pattern = int(thin.pattern[f])
        s = int(style[c])
        places = c, int(thin.next[c])
        for number, cut in enumerate(cuts[s]):
            rings, caps = [], []
            for side, at in enumerate(places):
                v = corner[at]
                into, flat = sides.into[side][i], thin.flat[at]
                if (v, s) not in out_of:
                    out_of[(v, s)] = ask(pattern, flat + into * NEAR)
                outward = out_of[(v, s)]
                row = []
                for k, ring in enumerate(cut.rings):
                    if k == 0 and cut.from_shell:
                        row.append(v)
                        continue
                    if k == len(cut.rings) - 1 and cut.to_shell and inner[v] >= 0:
                        row.append(int(inner[v]))
                        continue
                    key = v, s, number, k
                    if key not in ring_of:
                        ring_of[key] = add(v, pattern, flat, into, outward, ring)
                    row.append(ring_of[key])
                rings.append(row)
                closing = None
                if cut.cap and meets[(v, s)] == 1:
                    there = {tuple(round(x, 9) for x in ring): p for ring, p in zip(cut.rings, row)}
                    closing = []
                    for k, target in enumerate(cut.cap):
                        key = tuple(round(x, 9) for x in target)
                        if key not in there:
                            there[key] = add(v, pattern, flat, into, outward, target)
                        closing.append(row[k] if target == cut.rings[k] else there[key])
                caps.append(closing)
            long = reach(cut)
            if number:
                long = long + reach(cuts[s][0])[-1]
            sort = kind_of[s]
            # From the border of the right side outwards, whichever layer that is
            if sort < 0 or (sort not in SIDED and thin.back[f]):
                long = long[-1] + long[0] - long
            sign = 1.0 if look.edge_uv == "OWN" else -1.0
            size = float(thin.scale[pattern])
            uv = [thin.uv[at] + sign * size * long[:, None] * sides.uv_out[side][i] for side, at in enumerate(places)]
            a, b = rings
            for k in range(len(cut.rings) - 1):
                faces.append([b[k], a[k], a[k + 1], b[k + 1]])
                uvs.append(np.array([uv[1][k], uv[0][k], uv[0][k + 1], uv[1][k + 1]]))
                part.append(cut.part)
                source.append(f)
            for k in cut.hard:
                sharp.add((min(a[k], b[k]), max(a[k], b[k])))
            for side, closing in enumerate(caps):
                if closing is None:
                    continue
                row, along = rings[side], uv[1 - side] - uv[side]
                for k in range(len(row) - 1):
                    face = [row[k], closing[k], closing[k + 1], row[k + 1]]
                    where = np.array([uv[side][k], uv[side][k] + 0.05 * along[k],
                                      uv[side][k + 1] + 0.05 * along[k + 1], uv[side][k + 1]])
                    if side:  # the other end faces the other way
                        face, where = face[::-1], where[::-1]
                    keep = [j for j in range(4) if face[j] not in face[:j]]
                    if len(keep) < 3:
                        continue
                    faces.append([face[j] for j in keep])
                    uvs.append(where[keep])
                    part.append(cut.part)
                    source.append(f)
                    sharp.add((min(row[k], row[k + 1]), max(row[k], row[k + 1])))

    found, found_share = _locate(thin, wanted) if wanted else (np.zeros((0, 3), np.int64), np.zeros((0, 3)))
    if extra_on:
        ids = np.array(extra_on)
        more, more_share = np.zeros((len(ids), 3), np.int64), np.tile([1.0, 0, 0], (len(ids), 1))
        more[ids < 0] = (-1 - ids[ids < 0])[:, None]
        more[ids >= 0], more_share[ids >= 0] = found[ids[ids >= 0]], found_share[ids[ids >= 0]]
        on.append(more)
        share.append(more_share)
    on, share = np.concatenate(on), np.concatenate(share)
    by, by_share = on.copy(), share.copy()
    need = np.array(by_need)
    by[need >= 0], by_share[need >= 0] = found[need[need >= 0]], found_share[need[need >= 0]]
    bent = np.nonzero(tight[own])[0]
    by[bent], by_share[bent] = fold_by[own[bent]], fold_share[own[bent]]
    done = Finished(len(up), on, share, by, by_share, np.array(up), np.array(out), faces,
                    np.zeros((0, 2)), np.array(part), np.array(source), sharp)
    turned = _split(done, tight, count + len(used))
    for f in np.nonzero(turned)[0].tolist():
        faces[f] = [*faces[f][1:], faces[f][0]]
        uvs[f] = np.roll(uvs[f], -1, axis=0)
    done.uv = np.concatenate(uvs) if uvs else done.uv
    return done


def _split(done, tight, shell):
    """Quads to split along their other diagonal: next to a flat fold, those of which a
    triangle would lie along the fold alone, and so have no thickness."""
    if not done.faces:
        return np.zeros(0, bool)
    quad = np.array([len(f) == 4 for f in done.faces])
    corner = np.array([f if len(f) == 4 else [0] * 4 for f in done.faces], np.int64)
    flat = np.concatenate([tight[done.on[:shell, 0]], np.zeros(done.points - shell, bool)])[corner]
    return quad & flat[:, 0] & flat[:, 2] & ~(flat[:, 1] & flat[:, 3])


def place(done, co, normal, offset=0.0, thickness=0.0, grow=1.0):
    """Where the points of a finish are, for a garment that stands like this. The
    modifier does the same with nodes."""
    def mix(values, on, share):
        return (values[on] * share[:, :, None]).sum(1)

    n = _unit(mix(normal, done.on, done.share))
    at = mix(co, done.on, done.share)
    edge = done.out != 0
    way = np.zeros_like(at)
    way[edge] = at[edge] - mix(co, done.by[edge], done.by_share[edge])
    way = _unit(way - n * (way * n).sum(1)[:, None])
    return at + n * (done.up * grow + offset * thickness / 2)[:, None] + way * (done.out * grow)[:, None]
