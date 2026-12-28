"""The cloth solver: position based dynamics with real fabric stiffness (XPBD).

SI units, Z up. Each triangle resists stretch along the weft and the warp and
shear between them, measured against the flat pattern. Each fold line resists
bending. Constraints that share no particle are solved together, so numpy can
do them in bulk.
"""

import numpy as np
from mathutils.bvhtree import BVHTree

from .. import linalg

GRAVITY = 9.81
FRAME = 1 / 30
HOLD = 0.03  # how far cloth can stray before the drape it came with is lost, metres
SWING = 0.1  # length of the pendulum that hanging cloth swings back like, metres
TIGHT = 0.04  # stretch that tight cloth is solved with
MOST = 40  # triangles one point can touch at a time


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _axes(p):
    """Three directions that turn with each pair of triangles: along the edge
    they share, out from it, and across."""
    along = p[:, 1] - p[:, 0]
    out = np.cross(along, p[:, 2] - p[:, 0]) - np.cross(along, p[:, 3] - p[:, 0])
    along = along / np.maximum(np.sqrt(dot(along, along)), 1e-12)[:, None]
    long = np.sqrt(dot(out, out))
    side = np.cross(along, p[:, 2] - p[:, 0])
    out = np.where((long > 1e-9)[:, None], out, side)  # folded flat on itself
    out = out / np.maximum(np.sqrt(dot(out, out)), 1e-12)[:, None]
    return np.stack([along, out, np.cross(along, out)], 1)


def color(groups, count):
    """Split rows of particle indices into batches where none appears twice."""
    n = len(groups)
    left = np.arange(n)
    order = np.random.default_rng(1).permutation(n)
    out = []
    while len(left):
        # Take every row that comes first, in random order, at all its particles
        first = np.full(count, n, np.int64)
        for k in range(groups.shape[1]):
            np.minimum.at(first, groups[left, k], order[left])
        take = np.ones(len(left), bool)
        for k in range(groups.shape[1]):
            take &= first[groups[left, k]] == order[left]
        batch = left[take]
        left = left[~take]
        used = np.zeros(count, bool)
        used[groups[batch].ravel()] = True
        # Then fill up with whatever still fits
        for _ in range(3):
            free = np.nonzero(~used[groups[left]].any(1))[0]
            if not len(free):
                break
            first = np.full(count, n, np.int64)
            for k in range(groups.shape[1]):
                np.minimum.at(first, groups[left[free], k], order[left[free]])
            ok = np.ones(len(free), bool)
            for k in range(groups.shape[1]):
                ok &= first[groups[left[free], k]] == order[left[free]]
            more = left[free[ok]]
            batch = np.concatenate([batch, more])
            used[groups[more].ravel()] = True
            left = np.delete(left, free[ok])
        out.append(batch)
    return out


class Body:
    """Something solid for the cloth to rest on."""

    def __init__(self, verts, tris, friction=0.8, gap=0.003):
        self.tree = BVHTree.FromPolygons(verts.tolist(), tris.tolist())
        self.friction, self.gap = friction, gap

    def near(self, points, reach):
        """(which points, nearest place, outward normal) within reach."""
        find, which, places, normals = self.tree.find_nearest, [], [], []
        for i, p in enumerate(points.tolist()):
            place, normal, _index, _distance = find(p, reach)
            if place is not None:
                which.append(i)
                places.append(place[:])
                normals.append(normal[:])
        return (np.array(which, np.int64), np.array(places, np.float64).reshape(-1, 3),
                np.array(normals, np.float64).reshape(-1, 3))


class Cloth:
    """``x`` particle positions, ``flat`` their places on the pattern, ``tris``
    triangles, ``fabric`` per triangle a row of (weft, warp, shear stretch in N/m,
    weft, warp, bias bending in N m, weight in kg/m2, thickness in m), ``weld``
    per particle the number of the point it is sewn to."""

    def __init__(self, x, flat, tris, fabric, weld):
        x = np.array(x, np.float64)
        self.flat, self.weld = np.asarray(flat, np.float64), np.asarray(weld, np.int64)
        n = len(x)
        tris, fabric = np.asarray(tris, np.int64), np.asarray(fabric, np.float64)
        a, b, c = (self.flat[tris[:, k]] for k in range(3))
        edges = np.stack([b - a, c - a], -1)  # 2x2, columns
        area = np.abs(edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]) / 2
        good = area > 1e-9
        self.kept = good
        self.corners, self.fabric, self.area = tris[good], fabric[good], area[good]
        self.inverse = linalg.inv(edges[good])
        self.rest = np.tile((1.0, 1.0, 0.0), (len(self.corners), 1))
        self.plain = self.fabric.copy()
        self._weigh()
        self.pull = 0.02  # how far a seam may close in one step, metres
        self.held = np.zeros(0, np.int64)  # pinned or dragged
        self.held_at = np.zeros((0, 3))
        self.bodies, self.layers = [], True
        self.gravity, self.air, self.substeps = 1.0, 0.6, 24
        self.time, self.speed = 0, 0.0
        self.net, self.net_from, self.taken, self.piece, self.near = None, None, None, None, 0.0
        self.home = self.calm = self.space = None  # see _weightless
        self.folded = self.creases = None  # where the particles were when the folds were made
        # Particles that are one point once their seam has closed
        self.point = np.arange(n)
        self.x, self.v = x, np.zeros_like(x)
        self.join(0.01)

    def particles(self):
        return self.x[self.point]

    def join(self, close=0.002):
        """Make closed seams into single points, so force passes straight through."""
        now, speed = self.x[self.point], self.v[self.point]
        count = np.bincount(self.weld)
        weight = np.bincount(self.weld, self.own_mass)
        middle = np.stack([np.bincount(self.weld, self.own_mass * now[:, k]) for k in range(3)], 1) / weight[:, None]
        far = np.sqrt(((now - middle[self.weld]) ** 2).sum(1))
        widest = np.zeros(len(count))
        np.maximum.at(widest, self.weld, far)
        shut = (widest <= close) | (count == 1)
        old = self.point
        already = np.bincount(np.unique(np.column_stack([self.weld, old]), axis=0)[:, 0], minlength=len(count)) == 1
        shut |= already
        if self.time and (shut == already).all():
            return False
        key = np.where(shut[self.weld], self.weld, len(count) + np.arange(len(now)))
        self.point = np.unique(key, return_inverse=True)[1]
        self.mass = np.bincount(self.point, self.own_mass)

        def gather(value):
            return np.stack([np.bincount(self.point, self.own_mass * value[:, k]) for k in range(3)], 1) / self.mass[:, None]

        self.x, self.v = gather(now), gather(speed)
        self.space = None
        self.batches = None
        self._build()
        return True

    def _build(self):
        n = len(self.x)
        self.w = 1 / self.mass
        t = self.point[self.corners]
        ok = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        rows = np.nonzero(ok)[0]
        self.tris, self.tri_rows = t[rows], rows
        self.thickness = np.zeros(n)
        for k in range(3):
            np.maximum.at(self.thickness, self.tris[:, k], self.fabric[rows, 7])
        self.stretch = []
        if self.batches is None:  # only depends on what is joined to what
            self.batches = color(self.tris, n)
        self.batched = np.concatenate(self.batches) if len(self.batches) else np.zeros(0, np.int64)
        for batch in self.batches:
            r, t = rows[batch], self.tris[batch]
            self.stretch.append((
                t, self.inverse[r], 1 / (self.fabric[r, :3] * self.area[r, None]), self.w[t], self.rest[r]))
        self._hinges(self.flat, self.fabric, self.area)
        # Seams still open
        weld = np.zeros(n, np.int64)
        weld[self.point] = self.weld
        self.sewn = np.nonzero(np.bincount(weld)[weld] > 1)[0]
        self.sewn_to = np.unique(weld[self.sewn], return_inverse=True)[1]
        self.sewn_mass = np.bincount(self.sewn_to, self.mass[self.sewn]) if len(self.sewn) else np.zeros(0)
        order = np.argsort(self.point, kind="stable")
        self.members, self.first = order, np.searchsorted(self.point[order], np.arange(n + 1))
        self._touch = self.lining = None
        if self.net_from is not None:
            self.spans(*self.net_from)

    def take_in(self, strain, small):
        """Measure stretch from how the cloth lies now, where it has been worn.

        Folds too fine for the particles are kept by the real mesh, so between
        particles the cloth is that much shorter than its pattern. ``strain`` is
        how far the real cloth is stretched there, which is not a fold."""
        strain = np.maximum(strain[self.kept], 0.97)
        x, t, inverse = self.particles(), self.corners, self.inverse
        e1, e2 = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]
        a, b, c, d = (inverse[:, i, j][:, None] for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)))
        weft, warp = e1 * a + e2 * b, e1 * c + e2 * d
        self.folded = x.copy()
        self.home, self.calm = x.copy(), np.ones(len(x))
        self.space = None
        rest = np.stack([np.sqrt(dot(weft, weft)), np.sqrt(dot(warp, warp)), dot(weft, warp)], 1)
        self.taken = rest.copy()
        ratio = rest[:, :2] / strain
        worn = ((ratio > 0.08) & (ratio < 2.5)).all(1)  # ruffles are gathered very tightly
        rest[:, 2] = np.clip(rest[:, 2] / strain.prod(1), -0.9, 0.9)
        rest[:, :2] = ratio
        rest[~worn] = 1, 1, 0
        # Slivers along seams say more about the meshing than about the cloth
        f = self.flat[t]
        edge = np.min([np.linalg.norm(f[:, i] - f[:, j], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)
        thin = 2 * self.area / np.max([np.linalg.norm(f[:, i] - f[:, j], axis=1) for i, j in ((0, 1), (1, 2), (2, 0))], axis=0)
        sliver = (np.minimum(edge, thin) < small) & (self.taken[:, :2].max(1) < 8)
        rest[sliver] = np.maximum(self.taken[sliver], (0.3, 0.3, -np.inf))
        # Tightly stretched cloth: the same pull from a stiffer, shorter spring, or
        # every pass over it would throw it about
        tight = np.maximum(strain, 1.0) - 1
        part = tight > TIGHT
        part[sliver | ~worn] = False
        looser = np.where(part, (1 + tight) / (1 + TIGHT), 1.0)
        rest[:, :2] *= looser
        rest[:, 2] *= looser.prod(1)
        self.fabric[:, :2][part] *= tight[part] / TIGHT
        # As it lies now, with nothing pulling: what balanced cloth is measured by
        self.still = self.taken.copy()
        self.loose = rest
        self.rest = self.still.copy()
        self._build()

    def reshape(self, flat, length=None):
        """The patterns were cut differently: new flat places for the particles.
        ``length`` is what the coarse net's edges measure on them."""
        flat = np.asarray(flat, np.float64)
        a, b, c = (flat[self.corners[:, k]] for k in range(3))
        edges = np.stack([b - a, c - a], -1)
        det = edges[:, 0, 0] * edges[:, 1, 1] - edges[:, 0, 1] * edges[:, 1, 0]
        old = self.inverse[:, 0, 0] * self.inverse[:, 1, 1] - self.inverse[:, 0, 1] * self.inverse[:, 1, 0]
        good = (det * old > 0) & (np.abs(det) > 2e-9)  # turned over or gone: keep the old one
        self.inverse[good] = linalg.inv(edges[good])
        self.area[good] = np.abs(det[good]) / 2
        self.flat = flat
        self._weigh()
        self.mass = np.bincount(self.point, self.own_mass)
        if self.net_from is not None and length is not None:
            self.net_from = (*self.net_from[:2], length, *self.net_from[3:])
        self._build()

    def refabric(self, table):
        """Fabric values changed while simulating: ``table`` has a row per fabric,
        and the last column of ``fabric`` says which one a triangle uses."""
        slot = np.clip(self.fabric[:, 8].astype(np.int64), 0, len(table) - 1)
        firmer = self.fabric[:, :2] / self.plain[:, :2]
        self.fabric = np.asarray(table, np.float64)[slot].copy()
        self.plain = self.fabric.copy()
        self.fabric[:, :2] *= firmer
        self.release()
        self.folded = None
        self._weigh()
        self.mass = np.bincount(self.point, self.own_mass)
        self._build()

    def _weigh(self):
        mass = np.zeros(len(self.weld))
        for k in range(3):
            np.add.at(mass, self.corners[:, k], self.area * self.fabric[:, 6] / 3)
        mass[mass <= 0] = np.median(mass[mass > 0]) if (mass > 0).any() else 1e-5
        self.own_mass = mass

    def _hinges(self, flat, fabric, area):
        """Pairs of triangles sharing an edge, with their bending stiffness."""
        t = self.corners
        m = len(t)
        e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        far = np.concatenate([t[:, 2], t[:, 0], t[:, 1]])
        tri = np.tile(np.arange(m), 3)
        key = np.sort(e, 1)
        order = np.lexsort((key[:, 1], key[:, 0]))
        same = (key[order[1:]] == key[order[:-1]]).all(1)
        i, j = order[:-1][same], order[1:][same]
        self.hinges = None
        if not len(i):
            return
        a, b, c, d = key[i, 0], key[i, 1], far[i], far[j]
        A, B, C, D = flat[a], flat[b], flat[c], flat[d]

        def cot(p, q, r):  # at corner p
            u, v = q - p, r - p
            return (u * v).sum(1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-12)

        ca, cb, da, db = cot(A, B, C), cot(B, A, C), cot(A, B, D), cot(B, A, D)
        k = np.stack([cb + db, ca + da, -(ca + cb), -(da + db)], 1)
        both = area[tri[i]] + area[tri[j]]
        across = B - A
        across = np.stack([-across[:, 1], across[:, 0]], 1) / np.maximum(np.linalg.norm(across, axis=1), 1e-12)[:, None]
        f = (fabric[tri[i]] + fabric[tri[j]]) / 2
        weft, warp = across[:, 0] ** 2, across[:, 1] ** 2
        bias = 4 * weft * warp
        stiff = f[:, 3] * weft + f[:, 4] * warp
        stiff = stiff + (f[:, 5] - (f[:, 3] + f[:, 4]) / 2) * bias
        points = self.point[np.stack([a, b, c, d], 1)]
        lines = np.sort(points, 1)
        good = (stiff > 0) & (np.abs(k).max(1) < 60)  # slivers would dominate everything
        good &= (lines[:, 1:] != lines[:, :-1]).all(1)
        points = points[good]
        k, soft = k[good], (both / (3 * np.maximum(stiff, 1e-15)))[good]
        # Bending is weak next to stretch, so all of it can be solved at once
        n = len(self.x)
        times = np.maximum(np.bincount(points.ravel(), minlength=n), 1)
        share = self.w[points] * k / times[points]
        self.creases = None
        if self.folded is not None:
            # The folds the cloth was worn with are its rest: how far each edge is bent
            was = self.folded[np.stack([a, b, c, d], 1)[good]]
            bent = np.einsum("ij,ijk->ik", k, was)
            self.creases = np.einsum("ijk,ik->ij", _axes(was), bent)
        self.hinges = points, k, soft, (self.w[points] * k ** 2).sum(1), share

    def hold(self, particles, places):
        self.held = self.point[np.asarray(particles, np.int64)]
        self.held_at = np.asarray(places, np.float64).reshape(-1, 3)

    def frame(self):
        h = FRAME / self.substeps
        x, v = self.x, self.v
        balance = self._balance()
        if self.creases is not None:
            self.crease = np.einsum("ijk,ij->ik", _axes(x[self.hinges[0]]), self.creases)
        self.force = self._tension()
        self.squeeze = self.force * (self.w * h * h)[:, None]
        contacts = [self._body_contacts(body) for body in self.bodies]
        if self.calm is not None and self.space is None and contacts:
            at, places, normals = contacts[0]  # cloth lying closer than it should may stay so
            self.space = np.full(len(x), 1.0)
            self.space[at] = np.maximum(dot(x[at] - places, normals), -0.01)
        contacts = [self._press(contact, h) for contact in contacts]
        layers = self._layer_contacts() if self.layers else None
        fall = np.outer(1 - np.broadcast_to(balance, len(x)), (0, 0, -GRAVITY * self.gravity * h))
        if self.calm is not None:
            # Hanging cloth swings back like a pendulum
            home = np.stack([np.bincount(self.point, self.home[:, k]) for k in range(3)], 1)
            home /= np.bincount(self.point)[:, None]
            fall += (home - x) * (balance * GRAVITY / SWING * h)[:, None]
        slow = np.exp(-self.air * h * 4)
        start = x.copy()
        top = 4.0  # m/s; faster only ever happens when something has gone wrong
        held = self.held
        for _ in range(self.substeps):
            before = x.copy()
            v += fall
            v *= slow
            fast = np.sqrt(dot(v, v))
            over = fast > top
            if over.any():
                v[over] *= (top / fast[over])[:, None]
            x += v * h
            if len(held):
                x[held] = before[held] + np.clip(self.held_at - before[held], -0.02, 0.02)
            if self.net is not None:
                self._solve_net(x, 1 / (h * h))
            self._solve(x, 1 / (h * h))
            self._sew(x)
            if layers is not None:
                self._push_layers(x, before, layers)
            for body, contact in zip(self.bodies, contacts):
                self._push_out(x, before, body, contact)
            if len(held):
                x[held] = before[held] + np.clip(self.held_at - before[held], -0.02, 0.02)
            np.subtract(x, before, out=v)
            v /= h
        self.time += 1
        moved = x - start
        self.speed = float(np.sqrt(np.mean(dot(moved, moved))) / FRAME)
        if len(self.sewn) and self.time % 5 == 0:
            self.join()

    def spans(self, nodes, edges, length, stiffness, on, share):
        """A coarse net over the cloth, against slow sagging of fine meshes.

        ``nodes`` are particles, ``edges`` pairs of them (by place in ``nodes``)
        that lie ``length`` apart on the pattern; ``on`` and ``share`` say how each
        particle hangs between the nodes near it."""
        self.net_from = nodes, edges, length, stiffness, on, share
        lead = self.members[self.first[:-1]]  # one particle speaks for a joined point
        nodes, on, share = self.point[nodes], on[lead], share[lead]
        load = np.zeros(len(nodes))
        for k in range(on.shape[1]):
            np.add.at(load, on[:, k], self.mass * share[:, k])
        w = 1 / np.maximum(load, 1e-9)
        self.net, self.net_rows = (nodes, on, share, []), []
        for batch in color(edges, len(nodes)):
            e = edges[batch]
            self.net[3].append((e, length[batch].copy(), 1 / stiffness[batch], w[e[:, 0]], w[e[:, 1]]))
            self.net_rows.append(batch)

    def _solve_net(self, x, rate):
        nodes, on, share, batches = self.net
        was = x[nodes]
        now = was.copy()
        for _ in range(2):
            for e, length, soft, w0, w1 in batches:
                i, j = e[:, 0], e[:, 1]
                d = now[j] - now[i]
                long = np.sqrt(dot(d, d)) + 1e-12
                over = np.maximum(long - length, 0)
                d *= (over / (w0 + w1 + soft * rate) / long)[:, None]
                now[i] += d * w0[:, None]
                now[j] -= d * w1[:, None]
        now -= was
        if np.abs(now).max(initial=0) > 1e-9:
            x += np.einsum("ij,ijk->ik", share, now[on])

    def _solve(self, x, rate):
        if self.hinges is not None:
            p, k, soft, weight, share = self.hinges
            bent = np.einsum("ij,ijk->ik", k, x[p])
            if self.creases is not None:
                bent -= self.crease
            much = np.einsum("ij,ij->i", bent, bent)
            push = -1.0 / (weight + soft * rate)  # C / |C| cancels
            push[much < 1e-24] = 0
            move, at = share * push[:, None], p.ravel()
            for axis in range(3):
                x[:, axis] += np.bincount(at, (move * bent[:, axis:axis + 1]).ravel(), len(x))
        for t, inverse, soft, w, rest in self.stretch:
            p = x[t]
            soft = soft * rate
            w0, w1, w2 = w[:, 0], w[:, 1], w[:, 2]
            e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
            for axis in (0, 1):
                a, b = inverse[:, 0, axis], inverse[:, 1, axis]
                along = e1 * a[:, None] + e2 * b[:, None]
                long = np.sqrt(dot(along, along)) + 1e-12
                g0 = -(a + b)
                size = -(long - rest[:, axis]) / (w0 * g0 * g0 + w1 * a * a + w2 * b * b + soft[:, axis]) / long
                move = along * size[:, None]
                d0 = move * (w0 * g0)[:, None]
                d1, d2 = move * (w1 * a)[:, None], move * (w2 * b)[:, None]
                p[:, 0] += d0
                p[:, 1] += d1
                p[:, 2] += d2
                e1 += d1 - d0
                e2 += d2 - d0
            a, b, c, d = inverse[:, 0, 0], inverse[:, 1, 0], inverse[:, 0, 1], inverse[:, 1, 1]
            weft = e1 * a[:, None] + e2 * b[:, None]
            warp = e1 * c[:, None] + e2 * d[:, None]
            g1 = warp * a[:, None] + weft * c[:, None]
            g2 = warp * b[:, None] + weft * d[:, None]
            g0 = -(g1 + g2)
            size = -(dot(weft, warp) - rest[:, 2]) / (w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + soft[:, 2])
            p[:, 0] += g0 * (size * w0)[:, None]
            p[:, 1] += g1 * (size * w1)[:, None]
            p[:, 2] += g2 * (size * w2)[:, None]
            x[t] = p

    def _sew(self, x):
        if not len(self.sewn):
            return
        at, to = self.sewn, self.sewn_to
        m = self.mass[at]
        middle = np.stack([np.bincount(to, m * x[at, k]) for k in range(3)], 1) / self.sewn_mass[:, None]
        move = middle[to] - x[at]
        far = np.sqrt(dot(move, move))
        limit = np.minimum(1.0, self.pull / np.maximum(far, 1e-12))
        x[at] += move * limit[:, None]

    def seam_gap(self):
        """The widest seam still open, metres."""
        if not len(self.sewn):
            return 0.0
        middle = np.stack([np.bincount(self.sewn_to, self.mass[self.sewn] * self.x[self.sewn, k]) for k in range(3)], 1)
        move = (middle / self.sewn_mass[:, None])[self.sewn_to] - self.x[self.sewn]
        return 2 * float(np.sqrt(dot(move, move).max()))

    # -- touching --------------------------------------------------------

    def _body_contacts(self, body):
        reach = 0.03 + min(self.speed, 2.0) * 2 * FRAME
        return body.near(self.x, reach)

    def _press(self, contact, h):
        """How far friction may hold each touching particle back in one step, from
        how hard the tension of the cloth and its weight press it on the body."""
        at, places, normals = contact
        if not len(at):
            return (*contact, np.zeros(0))
        force = self.force
        push = np.maximum(-dot(force[at], normals), 0) * self.w[at]
        return at, places, normals, np.minimum(push * h * h, 0.004)

    def _weightless(self):
        """How far each point is still held up by the drape it came with, 0 to 1.

        Garments arrive settled: every bit of cloth hangs balanced, its folds and
        neighbours carrying its weight. Working that out anew would only end up a
        little worse. So while cloth is where it was, it stays balanced; where it
        is dragged or cut anew, its weight is its own again."""
        if self.calm is None:
            return 0.0
        far = ((self.x[self.point] - self.home) ** 2).sum(1)
        calm = self.calm * np.exp(-far / HOLD ** 2)
        return np.bincount(self.point, calm) / np.bincount(self.point)

    def _balance(self):
        """Weight and tension come and go together."""
        calm = self._weightless()
        if self.calm is not None:
            t = self.point[self.corners]
            share = (calm[t].sum(1) / 3)[:, None]
            self.rest[:] = self.loose + (self.still - self.loose) * share
            at = 0
            for batch in self.stretch:
                n = len(batch[0])
                batch[4][:] = self.rest[self.tri_rows[self.batched[at:at + n]]]
                at += n
            if self.net is not None:  # no shorter than it was worn, either
                nodes, edges, length = self.net_from[:3]
                ends = nodes[edges]
                d = self.home[ends[:, 1]] - self.home[ends[:, 0]]
                share = calm[self.point[ends]].min(1)
                length = length + np.maximum(np.sqrt(dot(d, d)) - length, 0) * share
                for batch, rows in zip(self.net[3], self.net_rows):
                    batch[1][:] = length[rows]
        return calm

    def release(self, amount=None):
        """Let cloth hang by its own weight: all of it, or each particle by a share."""
        if self.calm is not None:
            self.calm = np.zeros_like(self.calm) if amount is None else self.calm * (1 - np.clip(amount, 0, 1))

    def _tension(self):
        x, t, r = self.x, self.tris, self.tri_rows
        inverse, rest = self.inverse[r], self.rest[r]
        e1, e2 = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]
        g1, g2 = 0, 0
        for axis in (0, 1):
            a, b = inverse[:, 0, axis][:, None], inverse[:, 1, axis][:, None]
            along = e1 * a + e2 * b
            long = np.sqrt(dot(along, along)) + 1e-12
            pull = self.area[r] * self.fabric[r, axis] * np.clip(long - rest[:, axis], 0, 0.5) / long
            g1, g2 = g1 - along * a * pull[:, None], g2 - along * b * pull[:, None]
        at = t.T.ravel()
        out = np.stack([np.bincount(at, np.concatenate([-(g1 + g2)[:, k], g1[:, k], g2[:, k]]), len(x)) for k in range(3)], 1)
        out[:, 2] -= self.mass * GRAVITY * self.gravity
        return out

    def _push_out(self, x, before, body, contact):
        at, places, normals, grip = contact
        if not len(at):
            return
        p = x[at]
        room = body.gap + self.thickness[at] / 2
        if self.space is not None and body is self.bodies[0]:
            room = np.minimum(room, self.space[at])
        deep = room - dot(p - places, normals)
        hit = deep > 0
        if not hit.any():
            return
        at, normals, deep, grip = at[hit], normals[hit], deep[hit], grip[hit]
        out = np.minimum(deep, 0.01)
        # Being moved out of the way is not speed: skin does not bounce
        inward = -np.minimum(dot(p[hit] - before[at], normals), 0)
        before[at] += normals * np.maximum(out - inward, 0)[:, None]
        p = p[hit] + normals * out[:, None]
        slide = p - before[at]
        slide -= normals * dot(slide, normals)[:, None]
        long = np.sqrt(dot(slide, slide)) + 1e-12
        # Cloth being pulled together slides over the skin; once sewn, it holds
        hold = body.friction * (0.08 if len(self.sewn) else 1.0)
        p -= slide * np.minimum(1.0, hold * np.maximum(out, grip) / long)[:, None]
        x[at] = p

    def _layer_contacts(self):
        """Particles close to cloth they are not part of, each on its own side."""
        x, t = self.x, self.tris
        # Far enough to notice what fast cloth will run into before the next look
        apart = self.v - np.median(self.v, axis=0)  # falling together is not a collision
        fast = np.sqrt(dot(apart, apart)) * FRAME
        reach = np.minimum(0.008 + 1.5 * fast, 0.05).tolist()
        tree = BVHTree.FromPolygons(x.tolist(), t.tolist())
        find = tree.find_nearest_range
        which, other = [], []
        for i, p in enumerate(x.tolist()):
            found = find(p, reach[i])
            if len(found) > MOST:  # crumpled up: the nearest cloth is what matters
                found = sorted(found, key=lambda f: f[3])[:MOST]
            for _place, _normal, index, _distance in found:
                which.append(i)
                other.append(index)
        if not which:
            return None
        i, k = np.array(which), np.array(other)
        # Not its own neighbourhood: cloth bends there, it does not collide
        ok = (t[k] != i[:, None]).all(1) & self._apart(i, k)
        i, k = i[ok], k[ok]
        if not len(i):
            return None
        a, b, c = (x[t[k, q]] for q in range(3))
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.sqrt(dot(n, n)), 1e-12)[:, None]
        away = dot(x[i] - a, n)
        # Where on the triangle
        u, v, w = b - a, c - a, x[i] - a
        uu, uv, vv, wu, wv = dot(u, u), dot(u, v), dot(v, v), dot(w, u), dot(w, v)
        det = np.maximum(uu * vv - uv * uv, 1e-18)
        s, r = (vv * wu - uv * wv) / det, (uu * wv - uv * wu) / det
        inside = (s > -0.05) & (r > -0.05) & (s + r < 1.05)
        i, k, away, s, r = i[inside], k[inside], away[inside], s[inside], r[inside]
        if not len(i):
            return None
        # A pair keeps the side it was first seen on
        key = i * len(t) + k
        side = np.where(away >= 0, 1.0, -1.0)
        if self._touch is not None:
            keys, sides = self._touch
            at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
            known = keys[at] == key
            side = np.where(known, sides[at], side)
        order = np.argsort(key)
        self._touch = key[order], side[order]
        thick = (self.thickness[i] + self.thickness[t[k, 0]]) / 2
        # Layers that start closer than their thickness are eased apart, not shot apart
        gap = np.minimum(thick, np.maximum(away * side, 0) + (0.0002 if self.calm is None else 0.0))
        share = np.stack([1 - s - r, s, r], 1)
        lined, keep, spare = self._lined(i, k, away, share)
        if lined.any():
            side[lined], gap[lined] = 1.0, keep[lined]
            use = ~spare
            i, k, share, side, gap, lined = i[use], k[use], share[use], side[use], gap[use], lined[use]
        return i, t[k], share, side, gap, lined

    def _lined(self, i, k, away, share):
        """Contacts between a piece and its lining: sewn to each other and lying
        together there. They keep the distance they had, and do not slide.

        Returns which contacts those are, the distance to keep, and which to leave
        out: each spot is held to the nearest place on the other piece only."""
        none = np.zeros(len(i), bool), np.zeros(len(i)), np.zeros(len(i), bool)
        if self.piece is None or self.taken is None:
            return none
        count = int(self.piece.max()) + 1
        other = self.piece[self.corners[self.tri_rows[k], 0]]
        key = i * count + other
        beyond = np.maximum(-share.min(1), 0)  # over the edge of the triangle
        order = np.lexsort((np.abs(away) + 0.01 * beyond, key))
        nearest = np.zeros(len(i), bool)
        nearest[order[np.unique(key[order], return_index=True)[1]]] = True
        if self.lining is None:
            sewn = np.unique(np.column_stack([self.weld, self.piece]), axis=0)
            first = np.searchsorted(sewn[:, 0], np.arange(sewn[-1, 0] + 2))
            size = np.diff(first)
            joined = np.zeros((count, count), int)
            for n in range(2, size.max(initial=0) + 1):
                rows = sewn[first[:-1][size == n][:, None] + np.arange(n), 1]
                for a in range(n):
                    for b in range(n):
                        np.add.at(joined, (rows[:, a], rows[:, b]), 1)
            lead = self.piece[self.members[self.first[:-1]]]
            single = np.diff(self.first) == 1  # not on a seam
            # Spot by spot: a lining often lies on several pieces, each in part
            keep = (joined[lead[i], other] > 2) & (np.abs(away) < 0.004) & single[i] & nearest
            order = np.argsort(key[keep])
            self.lining = key[keep][order], away[keep][order]
        keys, values = self.lining
        if not len(keys):
            return none
        at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        known = keys[at] == key
        return known & nearest, values[at], known & ~nearest

    def _apart(self, i, k):
        """Not close together on the same pattern."""
        if self.piece is None:
            return np.ones(len(i), bool)
        size = (self.first[i + 1] - self.first[i])
        row = np.repeat(np.arange(len(i)), size)
        member = self.members[np.repeat(self.first[i] - (np.cumsum(size) - size), size) + np.arange(size.sum())]
        a = self.corners[self.tri_rows[k[row]], 0]
        close = (self.piece[member] == self.piece[a]) & (np.abs(self.flat[member] - self.flat[a]).max(1) < self.near)
        return np.bincount(row, close, len(i)) == 0

    def _push_layers(self, x, before, contact):
        i, t, share, side, gap, lined = contact
        a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
        n = np.cross(b - a, c - a)
        n *= (side / np.maximum(np.sqrt(dot(n, n)), 1e-12))[:, None]
        on = a * share[:, :1] + b * share[:, 1:2] + c * share[:, 2:]
        deep = gap - dot(x[i] - on, n)
        hit = (deep > 0) | lined
        if not hit.any():
            return
        i, t, share, n, deep = i[hit], t[hit], share[hit], n[hit], np.clip(deep[hit], -0.002, 0.004)
        w = self.w
        # A point with several contacts lends each a part of its mass. Averaging their
        # pushes instead would push two layers unequally, and lined cloth would drive
        # itself along
        count = np.bincount(np.concatenate([i, t.ravel()]), minlength=len(x))
        light = w * count
        total = light[i] + (light[t] * share ** 2).sum(1)
        push = deep / total
        # Layers grip each other as hard as they are pressed together
        grip = np.clip(-dot(self.squeeze[i], n), 0, 0.004)
        slide = (x[i] - before[i]) - ((x[t] - before[t]) * share[:, :, None]).sum(1)
        slide -= n * dot(slide, n)[:, None]
        long = np.sqrt(dot(slide, slide)) + 1e-12
        drag = np.where(lined[hit], 1.0, np.minimum(1.0, 0.5 * np.maximum(np.abs(deep), grip) / long)) / total
        force = n * push[:, None] - slide * drag[:, None]
        at = np.concatenate([i, t[:, 0], t[:, 1], t[:, 2]])
        move = np.concatenate([force * w[i][:, None]] + [
            -force * (w[t[:, q]] * share[:, q])[:, None] for q in range(3)])
        # Layers ease apart, they do not bounce. A lining is a lasting link, though: were
        # its pull kept out of the speed, the cloth would answer it and creep along
        ease = np.tile(np.where(lined[hit], 0.0, 0.8), 4)
        for k in range(3):
            x[:, k] += np.bincount(at, move[:, k], len(x))
            before[:, k] += np.bincount(at, move[:, k] * ease, len(x))
