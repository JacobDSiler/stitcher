"""A light copy of a garment to simulate, and the way back.

Each pattern is meshed again on its flat shape, with points one "particle
distance" apart. Both sides of a seam get matching points, so a seam is just
two points that must meet. The real mesh hangs on the light one: every vertex
remembers its triangle and how far off its surface it was, which keeps the
fine folds MD made.
"""

import math

import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt
from mathutils.kdtree import KDTree

from .. import linalg
from .solver import Cloth, dot

NEAR = 8  # nodes of the coarse net that share in moving a particle
BESIDE = 0.012  # how near another piece has to lie to count as a layer, metres
LINED = 0.006  # linings lie closer than this to what they line
CLEAR = 0.0006  # what is left between layers that would cross
SLACK = 1.03  # the net only takes over where cloth is stretched further than this
EASE = 0.008  # how far a pattern's outline may move in one step, metres
CRACK = 0.008  # a gap this small along a seam is closed on the real mesh, metres
ROUND = 0.6  # how much the surface bulges between particles (Phong tessellation)


class _Union:
    def __init__(self):
        self.up = {}

    def find(self, a):
        self.up.setdefault(a, a)
        while self.up[a] != a:
            self.up[a] = self.up[self.up[a]]
            a = self.up[a]
        return a

    def join(self, a, b):
        self.up[self.find(a)] = self.find(b)


def loops(edges):
    """Border edges (directed, places) as closed or open runs of places."""
    after = {}
    for a, b in edges.tolist():
        after.setdefault(a, []).append(b)
    out = []
    while after:
        start = next(iter(after))
        run = [start]
        while run[-1] in after:
            nexts = after[run[-1]]
            step = nexts.pop()
            if not nexts:
                del after[run[-1]]
            run.append(step)
            if step == start:
                break
        out.append(run)
    return out


def _size(f):
    """Area of flat triangles (n, 3, 2)."""
    u, v = f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]
    return np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2


def _lift(points):
    return np.column_stack([points, np.zeros(len(points))])


def _where(points, flat, tris, tree=None):
    """Triangle and weights for 2D points, and how far off the triangles they are."""
    tree = tree or BVHTree.FromPolygons(_lift(flat).tolist(), tris.tolist())
    which, off = np.empty(len(points), np.int64), np.empty(len(points))
    find = tree.find_nearest
    for i, p in enumerate(_lift(points).tolist()):
        _place, _normal, which[i], off[i] = find(p)
    a, b, c = (flat[tris[which, k]] for k in range(3))
    u, v, w = b - a, c - a, points - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    det = np.where(np.abs(det) < 1e-14, 1e-14, det)
    s = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / det
    t = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / det
    share = np.clip(np.stack([1 - s - t, s, t], 1), -1, 2)  # a little outside is fine
    odd = np.abs(share.sum(1) - 1) > 0.5  # far off, or on a sliver
    share[odd] = np.clip(share[odd], 0, 1) + 1e-6
    share /= share.sum(1, keepdims=True)
    return which, share, off


class Mesh:
    """What ``pieces`` needs to know about the real mesh.

    ``x`` vertex positions (world, metres); ``vertex`` and ``owner`` and
    ``flat`` per place; ``tris`` in places; ``owner_tris``; ``seams``: pairs of
    runs of places (with -1 where a run leaves its pattern), start to start;
    ``fabric`` per triangle, see ``solver.Cloth``. ``cut`` is the flat shape to
    drape to, when the pattern was edited since the cloth took its shape."""

    def __init__(self, x, vertex, owner, flat, tris, tri_owner, seams, fabric, hidden=(), cut=None):
        self.cut = cut
        self.x, self.vertex, self.owner, self.flat = x, vertex, owner, flat
        self.tris, self.tri_owner, self.seams, self.fabric = tris, tri_owner, seams, fabric
        self.hidden = set(hidden)


class _Points:
    """The points every pattern must have: corners, seam ends and points along
    seams, as (vertex) or (vertex, vertex, share) keys."""

    def __init__(self, mesh, pace):
        self.mesh, self.h = mesh, pace
        self.at_vertex = set()
        self.on_edge = {}  # (low vertex, high vertex) -> shares, from the low one
        self.same = _Union()

    def add(self, a, b=None, f=0.0):
        """A point on the way from place a to place b. Returns its key."""
        va = int(self.mesh.vertex[a])
        if b is None:
            self.at_vertex.add(va)
            return (va,)
        vb = int(self.mesh.vertex[b])
        if va == vb:
            return self.add(a)
        long = float(np.linalg.norm(self.mesh.flat[b] - self.mesh.flat[a]))
        close = max(0.12 * self.h[self.mesh.owner[a]], 1e-5) / max(long, 1e-9)
        if f <= close or f >= 1 - close:
            if min(f, 1 - f) > close:
                f = round(f)
            v = va if f < 0.5 else vb
            self.at_vertex.add(v)
            return (v,)
        if va > vb:
            va, vb, f = vb, va, 1 - f
        shares = self.on_edge.setdefault((va, vb), [])
        for g in shares:
            if abs(g - f) < close:
                return (va, vb, g)
        shares.append(f)
        return (va, vb, f)


def _arc(flat, run):
    step = np.linalg.norm(np.diff(flat[run], axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(step)])


def _sample(points, run, arc, at):
    """Add the point ``at`` metres along a run."""
    k = int(np.clip(np.searchsorted(arc, at, "right") - 1, 0, len(run) - 2))
    long = arc[k + 1] - arc[k]
    return points.add(run[k], run[k + 1], (at - arc[k]) / long if long > 0 else 0.0)


def _corners(mesh, run):
    """Which points of a closed run turn sharply."""
    p = mesh.flat[run[:-1]]
    before, after = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
    turn = np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(1))
    return np.abs(turn) > math.radians(28)


def spacing(mesh, distance):
    """Particle distance per piece: finer where the cloth is gathered so tightly
    that folds would fall between the particles."""
    out = np.full(int(mesh.owner.max()) + 1, float(distance))
    rng = np.random.default_rng(0)
    order = np.argsort(mesh.owner, kind="stable")
    first = np.searchsorted(mesh.owner[order], np.arange(len(out) + 1))
    for p in range(len(out)):
        mine = order[first[p]:first[p + 1]]
        if len(mine) < 60:
            continue
        near = KDTree(len(mine))
        for i, q in enumerate(mesh.flat[mine].tolist()):
            near.insert((*q, 0), i)
        near.balance()
        kept = []
        for i in rng.choice(len(mine), 60).tolist():
            q = mesh.flat[mine[i]]
            turn = rng.uniform(0, 2 * math.pi)
            _co, j, off = near.find((q[0] + distance * math.cos(turn), q[1] + distance * math.sin(turn), 0))
            if off < 0.3 * distance:
                flat = np.linalg.norm(mesh.flat[mine[j]] - q)
                kept.append(np.linalg.norm(mesh.x[mesh.vertex[mine[j]]] - mesh.x[mesh.vertex[mine[i]]]) / max(flat, 1e-9))
        if len(kept) > 15 and 0.2 < np.median(kept) and np.mean(np.minimum(kept, 1)) < 0.9:
            out[p] = 0.5 * distance
    return out


def light_copy(mesh, distance, progress=lambda share: None):
    pace = spacing(mesh, distance)
    points = _Points(mesh, pace)
    flat, vertex, owner = mesh.flat, mesh.vertex, mesh.owner
    e = np.concatenate([mesh.tris[:, [0, 1]], mesh.tris[:, [1, 2]], mesh.tris[:, [2, 0]]]).astype(np.int64)
    key = np.sort(e, 1)
    _, first, inverse, times = np.unique(
        key[:, 0] * len(owner) + key[:, 1], return_index=True, return_inverse=True, return_counts=True)
    border = e[first[times == 1]]
    outlines = [r for r in loops(border) if len(r) > 2]
    copies = np.bincount(vertex, minlength=len(mesh.x))
    partners = {}  # vertex -> owners, for joined vertices
    for p in np.nonzero(copies[vertex] > 1)[0].tolist():
        partners.setdefault(int(vertex[p]), set()).add(int(owner[p]))

    for run in outlines:
        run = np.array(run)
        sharp = _corners(mesh, run)
        for k in np.nonzero(sharp)[0]:
            points.add(run[k])
        kinds = [frozenset(partners.get(int(v), ())) for v in vertex[run]]
        for k in range(1, len(run)):
            if kinds[k] != kinds[k - 1]:  # a joined seam starts or ends here
                points.add(run[k] if len(kinds[k]) > len(kinds[k - 1]) else run[k - 1])

    # Open seams: points at the same share of the way along both sides
    links = []
    for a, b in mesh.seams:
        sides = []
        for run in (a, b):
            run = np.asarray(run)
            run = run[run >= 0]
            run = run[np.concatenate([[True], run[1:] != run[:-1]])] if len(run) else run
            sides.append((run, _arc(flat, run)) if len(run) > 1 else None)
        if None in sides or min(s[1][-1] for s in sides) <= 0:
            continue
        h = min(pace[owner[run[0]]] for run, _arc_ in sides)
        marks = {0.0, 1.0}
        for run, arc in sides:
            for k in np.nonzero(np.isin(vertex[run], list(points.at_vertex)))[0]:
                t = arc[k] / arc[-1]
                if all(abs(t - m) * arc[-1] > 0.3 * h for m in marks):
                    marks.add(float(t))
        marks = sorted(marks)
        long = max(s[1][-1] for s in sides)
        ts = [0.0]
        for low, high in zip(marks, marks[1:]):
            n = max(1, round((high - low) * long / h))
            ts += [low + (high - low) * (k + 1) / n for k in range(n)]
        links.append((sides, ts))
    for sides, ts in links:
        for t in ts:
            keys = [_sample(points, run, arc, t * arc[-1]) for run, arc in sides]
            points.same.join(*keys)
    progress(0.1)

    # Fill the rest of every outline
    def stops_of(run, arc):
        stops = []
        for k in range(len(run)):
            if int(vertex[run[k]]) in points.at_vertex:
                stops.append((arc[k], (int(vertex[run[k]]),), run[k], run[k], 0.0))
            if k + 1 < len(run):
                va, vb = int(vertex[run[k]]), int(vertex[run[k + 1]])
                for f in points.on_edge.get((min(va, vb), max(va, vb)), ()):
                    g = f if va < vb else 1 - f
                    stops.append((arc[k] + g * (arc[k + 1] - arc[k]), (min(va, vb), max(va, vb), f), run[k], run[k + 1], g))
        return sorted(stops, key=lambda s: s[0])

    outlines = [(np.array(run), _arc(flat, run)) for run in outlines]
    outlines.sort(key=lambda o: pace[owner[o[0][0]]])  # finest first, so its neighbours match it
    for run, arc in outlines:
        h = pace[owner[run[0]]]
        stops = stops_of(run, arc)
        at = [s[0] for s in stops] or [0.0]
        if at[0] > 0:
            at.insert(0, at[-1] - arc[-1])
        if at[-1] < arc[-1]:
            at.append(arc[-1] + stops[0][0] if stops else arc[-1])
        for low, high in zip(at, at[1:]):
            n = max(1, round((high - low) / h))
            if len(stops) < 3:
                n = max(n, 4)
            for k in range(1, n):
                _sample(points, run, arc, (low + (high - low) * k / n) % arc[-1])
    # Only now: a seam gets its points from both of its sides
    chains = [(int(owner[run[0]]), stops_of(run, arc), run[0] == run[-1]) for run, arc in outlines]
    progress(0.2)

    # Every pattern: outline points, points of seams that cross it, and a grid
    inner_edges = {}
    if points.on_edge:
        v = np.sort(vertex[e], 1)
        for i in np.nonzero(times[inverse] > 1)[0].tolist():
            k = (int(v[i, 0]), int(v[i, 1]))
            if k in points.on_edge:
                a, b = e[i]
                inner_edges[(int(owner[a]), k)] = (int(a), int(b)) if vertex[a] < vertex[b] else (int(b), int(a))
    on_border = np.zeros(len(owner), bool)
    on_border[border.ravel()] = True
    selected = np.isin(vertex, np.fromiter(points.at_vertex, np.int64, len(points.at_vertex)))
    count = int(owner.max()) + 1
    spots, keys, piece, tris_out, tri_fabric = [], [], [], [], []
    total = 0
    order = np.argsort(mesh.tri_owner, kind="stable")
    cuts = np.searchsorted(mesh.tri_owner[order], np.arange(count + 1))
    chains_of = {}
    for p, stops, closed in chains:
        chains_of.setdefault(p, []).append((stops, closed))
    trees = {}
    for p in range(count):
        mine = order[cuts[p]:cuts[p + 1]]
        if not len(mine) or p not in chains_of:
            continue
        h = pace[p]
        used, local = np.unique(mesh.tris[mine], return_inverse=True)
        local = local.reshape(-1, 3)
        shape = flat[used]
        tree = BVHTree.FromPolygons(_lift(shape).tolist(), local.tolist())
        trees[p] = (used, shape, local, tree, mine)
        pts, names, rims = [], [], []
        for stops, closed in chains_of[p]:
            ring = []
            for s in stops[:-1] if closed and len(stops) > 1 and stops[0][1] == stops[-1][1] else stops:
                ring.append(len(pts))
                pts.append(flat[s[2]] * (1 - s[4]) + flat[s[3]] * s[4])
                names.append(s[1])
            rims += list(zip(ring, ring[1:] + ring[:1])) if closed and len(ring) > 2 else list(zip(ring, ring[1:]))
        for q in used[selected[used] & ~on_border[used]]:
            pts.append(flat[q])
            names.append((int(vertex[q]),))
        for (o, k), (a, b) in inner_edges.items():
            if o == p:
                for f in points.on_edge[k]:
                    pts.append(flat[a] * (1 - f) + flat[b] * f)
                    names.append((*k, f))
        low, high = shape.min(0), shape.max(0)
        row = h * math.sqrt(3) / 2
        ys = np.arange(low[1] + row / 2, high[1], row)
        grid = [np.column_stack([np.arange(low[0] + (h / 2 if j % 2 else 0) + h / 4, high[0], h), ]) for j in range(len(ys))]
        grid = np.concatenate([np.column_stack([g[:, 0], np.full(len(g), y)]) for g, y in zip(grid, ys)]) if len(ys) else np.zeros((0, 2))
        if len(grid):
            rim = KDTree(len(pts) + int(on_border[used].sum()))
            for i, q in enumerate(pts):
                rim.insert((q[0], q[1], 0), 0)
            for q in shape[on_border[used]]:
                rim.insert((q[0], q[1], 0), 1)
            rim.balance()
            keep = []
            for g in grid.tolist():
                at = tree.find_nearest((g[0], g[1], 0))
                if at[3] > 1e-6:
                    continue
                _co, kind, far = rim.find((g[0], g[1], 0))
                if far > (0.6 if kind == 0 else 0.45) * h:
                    keep.append(g)
            for g in keep:
                pts.append(np.array(g))
                names.append(None)
        if len(pts) < 3:
            continue
        verts, _edges, faces, was, _oe, _of = delaunay_2d_cdt([tuple(q) for q in pts], rims, [], 0, 1e-7)
        verts = np.array([q[:] for q in verts])
        faces = np.array([f for f in faces if len(f) == 3], np.int64).reshape(-1, 3)
        if not len(faces):
            continue
        middle = verts[faces].mean(1)
        a, b, c = (verts[faces[:, k]] for k in range(3))
        size = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
        slim = 1e-3 * h * h
        inside = np.array([tree.find_nearest((q[0], q[1], 0))[3] < 0.02 * h for q in middle.tolist()])
        faces = faces[inside & (size > slim)]
        for i, q in enumerate(verts):
            origin = [k for k in was[i]]
            names_here = [names[k] for k in origin if names[k] is not None]
            for other in names_here[1:]:
                points.same.join(names_here[0], other)
            spots.append(q)
            keys.append(names_here[0] if names_here else None)
            piece.append(p)
        which, _share, _off = _where(verts[faces].mean(1), shape, local, tree)
        tri_fabric.append(mesh.fabric[mine[which]])
        tris_out.append(faces + total)
        total += len(verts)
        progress(0.2 + 0.4 * (p + 1) / count)
    if not tris_out:
        raise ValueError("found no pattern pieces to simulate")
    spots, piece = np.array(spots), np.array(piece)
    tris, fabric = np.concatenate(tris_out), np.concatenate(tri_fabric)
    welds, weld = {}, np.empty(total, np.int64)
    for i, k in enumerate(keys):
        weld[i] = welds.setdefault(points.same.find(k) if k is not None else ("own", i), len(welds))

    # Points no triangle uses would float about
    used = np.unique(tris)
    back = np.full(total, -1)
    back[used] = np.arange(len(used))
    spots, piece, tris = spots[used], piece[used], back[tris]
    weld = np.unique(weld[used], return_inverse=True)[1]
    return Light(mesh, distance, spots, piece, tris, fabric, weld, trees, progress)


def _frames(x, flat, tris, count):
    """At each particle: the weft direction, the one across it, and the normal."""
    a, b, c = (x[tris[:, k]] for k in range(3))
    e1, e2 = b - a, c - a
    n = np.cross(e1, e2)
    f1, f2 = flat[tris[:, 1]] - flat[tris[:, 0]], flat[tris[:, 2]] - flat[tris[:, 0]]
    det = f1[:, 0] * f2[:, 1] - f1[:, 1] * f2[:, 0]
    weft = (e1 * f2[:, 1:2] - e2 * f1[:, 1:2]) * np.sign(det)[:, None]
    n *= np.sign(det)[:, None]
    at = tris.T.ravel()

    def gather(value):
        return np.stack([np.bincount(at, np.tile(value[:, k], 3), count) for k in range(3)], 1)

    n, weft = gather(n), gather(weft)
    n /= np.maximum(np.sqrt(dot(n, n)), 1e-15)[:, None]
    weft -= n * dot(weft, n)[:, None]
    weft /= np.maximum(np.sqrt(dot(weft, weft)), 1e-15)[:, None]
    out = np.stack([weft, np.cross(n, weft), n], 1)  # rows are the axes
    out[np.abs(linalg.det(out) - 1) > 0.5] = np.eye(3)  # a sliver, facing nowhere
    return out


class Light:
    """The light copy, and the link back to the real mesh."""

    def __init__(self, mesh, h, flat, piece, tris, fabric, weld, trees, progress):
        self.mesh, self.h = mesh, h
        self.flat, self.piece, self.tris, self.fabric, self.weld = flat, piece, tris, fabric, weld
        x = np.empty((len(flat), 3))
        self.over = np.zeros((len(flat), 3), np.int64)  # the real triangle each particle is on
        self.over_share = np.zeros((len(flat), 3))
        n = len(mesh.owner)
        self.on = np.zeros((n, 3), np.int64)
        self.share = np.zeros((n, 3))
        self.carried = np.zeros(n, bool)
        under = np.full(n, -1)  # the light triangle beneath each place
        first = np.searchsorted(piece, np.arange(piece.max() + 2))
        tri_piece = piece[tris[:, 0]]
        for p, (used, shape, local, tree, _mine) in trees.items():
            if p >= len(first) - 1 or first[p] == first[p + 1]:
                continue
            at = slice(first[p], first[p + 1])
            which, share, _off = _where(flat[at], shape, local, tree)
            self.over[at], self.over_share[at] = used[local[which]], share
            x[at] = np.einsum("ij,ijk->ik", share, mesh.x[mesh.vertex[used[local[which]]]])
            rows = np.nonzero(tri_piece == p)[0]
            t = tris[rows]
            which, share, _off = _where(shape, flat, t)
            under[used] = rows[which]
            self.on[used], self.share[used], self.carried[used] = t[which], share, True
            progress(0.6 + 0.35 * (p + 1) / len(first))
        self.start = x
        self.strain = self._strain(under)
        frames = _frames(x, flat, tris, len(x))
        base, axes = self._surface(x, frames)
        off = mesh.x[mesh.vertex] - base
        self.off = linalg.solve(np.swapaxes(axes, 1, 2), off[:, :, None])[:, :, 0]
        self.count = np.maximum(np.bincount(mesh.vertex[self.carried], minlength=len(mesh.x)), 1)
        self.moved = np.bincount(mesh.vertex[self.carried], minlength=len(mesh.x)) > 0
        self.layers = self._layers(trees)
        self.facing = self._facing()

    def _facing(self):
        """For every real vertex on an open seam: the spot across from it, as
        (vertex, one, other, share of the other, how far apart they were)."""
        m = self.mesh
        rows = []
        for seam in m.seams:
            sides = []
            for run in seam:
                run = np.asarray(run)
                run = run[run >= 0]
                sides.append((m.vertex[run], _arc(m.flat, run)) if len(run) > 1 else None)
            if None in sides or min(s[1][-1] for s in sides) <= 0:
                continue
            for (v, arc), (w, other) in (sides, sides[::-1]):
                at = arc / arc[-1] * other[-1]
                k = np.clip(np.searchsorted(other, at, "right") - 1, 0, len(w) - 2)
                share = np.clip((at - other[k]) / np.maximum(other[k + 1] - other[k], 1e-12), 0, 1)
                rows.append(np.column_stack([v, w[k], w[k + 1], share]))
        if not rows:
            return None
        rows = np.concatenate(rows)
        v, a, b = rows[:, :3].astype(np.int64).T
        apart = (v != a) & (v != b)
        v, a, b, share = v[apart], a[apart], b[apart], rows[apart, 3]
        across = m.x[a] * (1 - share)[:, None] + m.x[b] * share[:, None] - m.x[v]
        was = np.sqrt(dot(across, across))
        return v, a, b, share, np.where(was < 2 * CRACK, was, 0)  # wider: still to be sewn

    def _close(self, out):
        """Bring the real edges of closed seams together. The light copy's seams
        are shut, but between its particles each side follows its own cloth."""
        if self.facing is None:
            return
        v, a, b, share, was = self.facing
        for _ in range(2):
            across = out[a] * (1 - share)[:, None] + out[b] * share[:, None] - out[v]
            far = np.sqrt(dot(across, across))
            open_ = np.maximum(far - was, 0) / np.maximum(far, 1e-12)
            shut = open_ * np.clip(2 - far / CRACK, 0, 1)  # not while it is still being pulled together
            count = np.maximum(np.bincount(v, minlength=len(out)), 1)
            for k in range(3):
                out[:, k] += np.bincount(v, across[:, k] * shut / 2, len(out)) / count

    def _strain(self, under):
        """How far the real cloth is stretched over each light triangle, folds
        not counted: (weft, warp)."""
        m = self.mesh
        t = m.tris
        p, f = m.x[m.vertex[t]], m.flat[t]
        d1, d2 = f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ok = (np.abs(det) > 1e-10) & (under[t[:, 0]] >= 0)
        e1, e2, d1, d2, det = p[ok, 1] - p[ok, 0], p[ok, 2] - p[ok, 0], d1[ok], d2[ok], det[ok]
        weft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
        warp = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
        at, area, n = under[t[ok, 0]], np.abs(det), len(self.tris)
        total = np.bincount(at, area, n)
        out = np.ones((n, 2))
        for k, side in enumerate((weft, warp)):
            long = np.sqrt(dot(side, side))
            sum_ = np.bincount(at, area * np.clip(long, 0.3, 4), n)
            out[total > 0, k] = sum_[total > 0] / total[total > 0]
        return out

    def _layers(self, trees):
        """Which real vertices lie close to another piece, and on which side of it.

        Pieces sewn to a bigger one and lying on it (linings, facings, pockets,
        doubled straps) keep their distance from it. Everything else only has to
        stay on its own side, and there the piece with the finer folds gives way."""
        m = self.mesh
        sewn = np.unique(np.column_stack([self.weld, self.piece]), axis=0)
        first = np.searchsorted(sewn[:, 0], np.arange(sewn[-1, 0] + 2))
        joined = {}
        for a, b in zip(first[:-1], first[1:]):
            group = sewn[a:b, 1].tolist()
            for i in group:
                for j in group:
                    if i != j:
                        joined[(i, j)] = joined.get((i, j), 0) + 1
        size, rough, box, cloth, own = {}, {}, {}, {}, {}
        far = np.sqrt(dot(self.off, self.off))
        seam = np.bincount(m.vertex, minlength=len(m.x)) > 1
        for p, (used, _shape, _local, _tree, mine) in trees.items():
            t = m.vertex[m.tris[mine]]
            size[p] = _size(m.flat[m.tris[mine]])
            rough[p] = float(far[used].mean())
            own[p] = np.unique(m.vertex[used])
            box[p] = m.x[own[p]].min(0) - BESIDE, m.x[own[p]].max(0) + BESIDE
            verts, local = np.unique(t, return_inverse=True)
            cloth[p] = m.tris[mine], BVHTree.FromPolygons(m.x[verts].tolist(), local.reshape(-1, 3).tolist())
        linings, others = [], []
        for p in sorted(size, key=lambda q: (-size[q], q)):
            v = own[p][~seam[own[p]]]
            best, found = np.full(len(v), np.inf), None
            for q in size:
                if q == p:
                    continue
                on = joined.get((p, q), 0) > 2 and (-size[q], q) < (-size[p], p)
                gives = (rough[q], q) < (rough[p], p)
                low, high = box[q]
                near = np.nonzero(((m.x[v] > low) & (m.x[v] < high)).all(1))[0]
                places, tree = cloth[q]
                rows = [tree.find_nearest(x, BESIDE)[2] for x in m.x[v[near]].tolist()]
                hit = np.array([row is not None for row in rows], bool)
                if not hit.any():
                    continue
                at, places = near[hit], places[[row for row in rows if row is not None]]
                t = m.vertex[places]
                share, away = self._foot(m.x, v[at], t)
                inside = (share > -0.05).all(1)
                at, t, share, away = at[inside], t[inside], share[inside], away[inside]
                if not len(at):
                    continue
                hold = np.clip((LINED - np.abs(away)) / (LINED / 2), 0, 1)
                if on and np.mean(hold > 0) > 0.3 and (hold > 0).sum() > 0.02 * len(v):
                    if found is None:
                        found = np.zeros((len(v), 3), np.int64), np.zeros((len(v), 3)), np.zeros(len(v)), np.zeros(len(v))
                    closer = (np.abs(away) < best[at]) & (hold > 0)
                    at, t, share, away, hold = at[closer], t[closer], share[closer], away[closer], hold[closer]
                    best[at] = np.abs(away)
                    for old, new in zip(found, (t, share, away, hold)):
                        old[at] = new
                else:
                    clear = np.abs(away) > 1e-5
                    others.append((v[at[clear]], t[clear], share[clear], away[clear], np.full(clear.sum(), gives)))
            if found is not None:
                held = found[3] > 0
                linings.append((v[held], *(part[held] for part in found)))
        others = [np.concatenate(part) for part in zip(*others)] if others else None
        return linings, others

    def _keep_layers(self, out):
        linings, others = self.layers
        for v, t, share, away, hold in linings:
            place, n = self._on(out, t, share)
            out[v] += (place + n * away[:, None] - out[v]) * hold[:, None]
        if others is None:
            return
        v, t, share, away, gives = others
        side = np.where(away > 0, 1.0, -1.0)
        for _ in range(3):
            place, n = self._on(out, t, share)
            apart = out[v] - place
            lift = dot(apart, n)
            slid = np.sqrt(np.maximum(dot(apart, apart) - lift ** 2, 0))
            deep = np.minimum(np.abs(away), CLEAR) - lift * side
            # Cloth that has slid well away, or right through, is not put back
            deep = np.where((deep > 0) & (deep < 2 * BESIDE), deep, 0) * np.clip(2 - slid / BESIDE, 0, 1)
            hit = np.nonzero(deep)[0]
            if not len(hit):
                return
            move = n[hit] * (deep * side)[hit][:, None]
            mine, theirs = gives[hit], ~gives[hit]
            part = share[hit][theirs]
            part = -part / (part ** 2).sum(1)[:, None]
            at = np.concatenate([v[hit][mine], t[hit][theirs].ravel()])
            move = np.concatenate([move[mine], (part[:, :, None] * move[theirs][:, None]).reshape(-1, 3)])
            much = np.concatenate([np.ones(mine.sum()), np.abs(part).ravel()])
            count = np.maximum(np.bincount(at, much, len(out)), 1)
            for k in range(3):
                out[:, k] += np.bincount(at, move[:, k], len(out)) / count

    @staticmethod
    def _on(x, t, share):
        a, b, c = (x[t[:, k]] for k in range(3))
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.sqrt(dot(n, n)), 1e-15)[:, None]
        return a * share[:, :1] + b * share[:, 1:2] + c * share[:, 2:], n

    @staticmethod
    def _foot(x, v, t):
        a, b, c = (x[t[:, k]] for k in range(3))
        u, w, d = b - a, c - a, x[v] - a
        n = np.cross(u, w)
        n /= np.maximum(np.sqrt(dot(n, n)), 1e-15)[:, None]
        uu, uw, ww, du, dw = dot(u, u), dot(u, w), dot(w, w), dot(d, u), dot(d, w)
        det = np.maximum(uu * ww - uw * uw, 1e-24)
        s, r = (ww * du - uw * dw) / det, (uu * dw - uw * du) / det
        return np.stack([1 - s - r, s, r], 1), dot(d, n)

    def _surface(self, x, frames):
        """The rounded surface under each place, and its axes there."""
        corner = x[self.on]
        point = np.einsum("ij,ijk->ik", self.share, corner)
        normal = frames[self.on, 2]
        lift = np.einsum("ijk,ijk->ij", corner - point[:, None], normal)
        point = point + ROUND * np.einsum("ij,ijk->ik", self.share * lift, normal)
        axes = np.einsum("ij,ijkl->ikl", self.share, frames[self.on])
        bad = np.abs(linalg.det(axes)) < 0.05
        if bad.any():
            axes[bad] = frames[self.on[bad, 0]]
        return point, axes

    def dress(self, x):
        """Real vertex positions for particle positions ``x``."""
        base, axes = self._surface(x, _frames(x, self.flat, self.tris, len(x)))
        place = base + np.einsum("ij,ijk->ik", self.off, axes)
        v, n = self.mesh.vertex[self.carried], len(self.mesh.x)
        out = np.stack([np.bincount(v, place[self.carried, k], n) for k in range(3)], 1) / self.count[:, None]
        out[~self.moved] = self.mesh.x[~self.moved]
        self._close(out)
        self._keep_layers(out)
        return out

    def worn(self):
        """Per pattern: has it already been draped, so its folds are worth keeping?"""
        t = self.tris
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        flat = np.linalg.norm(self.flat[e[:, 0]] - self.flat[e[:, 1]], axis=1)
        now = np.linalg.norm(self.start[e[:, 0]] - self.start[e[:, 1]], axis=1)
        return e, flat, now

    def cloth(self, keep_folds=True):
        """The solver's cloth. With ``keep_folds``, folds finer than a particle
        stay in the real mesh, so the light copy is that much shorter there."""
        cloth = Cloth(self.start, self.flat, self.tris, self.fabric, self.weld)
        cloth.piece, cloth.near = self.piece, 2.2 * self.h
        if keep_folds:
            cloth.take_in(self.strain, 0.3 * self.h)
        self._net(cloth)
        self.cut = self.mesh.flat
        return cloth

    def ease(self, cloth, cut):
        """Take the cloth a little way towards a new cut, so it is not torn about.
        True once it is there."""
        far = np.linalg.norm(cut - self.cut, axis=1).max(initial=0)
        if far < 1e-7:
            return True
        self.cut = self.cut + (cut - self.cut) * min(1.0, EASE / far)
        self.reshape(cloth, self.cut)
        return far <= EASE

    def reshape(self, cloth, cut):
        """Cut the patterns anew: ``cut`` has the new flat place of every place of
        the real mesh. The cloth keeps its folds and grows or shrinks to fit."""
        moved = cut - self.mesh.flat
        flat = self.flat + np.einsum("ij,ijk->ik", self.over_share, moved[self.over])
        length = None
        if self.net_edges is not None:
            a, b, worn, slack = self.net_edges
            length = slack * np.linalg.norm((flat[a] - flat[b]) * worn, axis=1)
        cloth.release(np.linalg.norm(flat - self.flat, axis=1) / 0.01)
        cloth.reshape(flat, length)

    def _net(self, cloth):
        """Coarse nodes about four particles apart on every pattern."""
        self.net_edges = None
        reach = 4 * self.h
        nodes, edges, length, on = [], [], [], np.zeros((len(self.flat), NEAR), np.int64)
        share = np.zeros((len(self.flat), NEAR))
        first = np.searchsorted(self.piece, np.arange(self.piece.max() + 2))
        tri_piece = self.piece[self.tris[:, 0]]
        rng = np.random.default_rng(0)
        for p in range(len(first) - 1):
            low, high = first[p], first[p + 1]
            flat = self.flat[low:high]
            mine = self.tris[tri_piece == p]
            f = self.flat[mine]
            size = _size(f)
            e = np.sort(np.concatenate([mine[:, [0, 1]], mine[:, [1, 2]], mine[:, [2, 0]]]), 1)
            e, times = np.unique(e, axis=0, return_counts=True)
            rim = np.linalg.norm(self.flat[e[times == 1, 0]] - self.flat[e[times == 1, 1]], axis=1).sum()
            if high - low < 40 or size < rim / 2 * 4 * self.h:
                continue  # a narrow strip, which holds its length by itself
            tree = KDTree(high - low)
            for i, q in enumerate(flat.tolist()):
                tree.insert((q[0], q[1], 0), i)
            tree.balance()
            free, picked = np.ones(high - low, bool), []
            for i in rng.permutation(high - low).tolist():
                if free[i]:
                    picked.append(i)
                    for _co, j, _d in tree.find_range((*flat[i], 0), reach * 0.8):
                        free[j] = False
            if len(picked) < 4:
                continue
            picked = np.array(picked)
            _v, _e, faces, was, _oe, _of = delaunay_2d_cdt([tuple(q) for q in flat[picked].tolist()], [], [], 0, 1e-7)
            faces = np.array([[was[k][0] for k in f] for f in faces if len(f) == 3], np.int64).reshape(-1, 3)
            if not len(faces):
                continue
            light = BVHTree.FromPolygons(_lift(flat).tolist(), (self.tris[tri_piece == p] - low).tolist())
            e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
            a, b = flat[picked[e[:, 0]]], flat[picked[e[:, 1]]]
            long = np.linalg.norm(a - b, axis=1)
            # A straight line outside the pattern says nothing about the cloth
            within = np.ones(len(e), bool)
            for f in (0.2, 0.35, 0.5, 0.65, 0.8):
                q = a + (b - a) * f
                within &= np.array([light.find_nearest((x, y, 0))[3] < 0.1 * self.h for x, y in q.tolist()])
            e, long = e[within], long[within]
            nodes_near = KDTree(len(picked))
            for i, q in enumerate(flat[picked].tolist()):
                nodes_near.insert((*q, 0), i)
            nodes_near.balance()
            which, weights = np.zeros((len(flat), NEAR), np.int64), np.zeros((len(flat), NEAR))
            for i, q in enumerate(flat.tolist()):
                found = nodes_near.find_n((*q, 0), NEAR)
                r = np.array([f[2] for f in found]) / max(found[-1][2] * 1.05, 1e-9)
                which[i, :len(found)] = [f[1] for f in found]
                weights[i, :len(found)] = (1 - r) ** 4 * (4 * r + 1)
            weights /= weights.sum(1, keepdims=True)
            base = sum(len(n) for n in nodes)
            on[low:high], share[low:high] = which + base, weights
            nodes.append(picked + low)
            edges.append(e + base)
            length.append(long)
        if nodes and sum(len(e) for e in edges):
            nodes, edges, length = np.concatenate(nodes), np.concatenate(edges), np.concatenate(length)
            worn, slack = np.ones((len(edges), 2)), 1.0
            if cloth.taken is not None:
                # As long as the cloth between two nodes is now: its folds count
                t, n = cloth.corners, len(nodes)
                at = on[t].reshape(len(t), -1)
                weight = share[t].reshape(len(t), -1) * cloth.area[:, None]
                total = np.maximum(np.bincount(at.ravel(), weight.ravel(), n), 1e-15)
                local = [np.bincount(at.ravel(), (weight * cloth.loose[:, k:k + 1]).ravel(), n) / total
                         for k in (0, 1)]
                way = self.flat[nodes[edges[:, 0]]] - self.flat[nodes[edges[:, 1]]]
                worn = np.stack([(v[edges[:, 0]] + v[edges[:, 1]]) / 2 for v in local], 1)
                slack = SLACK
                length = slack * np.linalg.norm(way * worn, axis=1)
            self.net_edges = nodes[edges[:, 0]], nodes[edges[:, 1]], worn, slack
            stiff = np.full(len(edges), float(np.median(self.fabric[:, :2])))
            cloth.spans(nodes, edges, length, stiff, on, share)
