"""Wrap a flat pattern around the body at the spot one points at.

The tightest loop around the body through that spot tells which part it is, an arm or
the trunk, and which way it runs. The pattern is then rolled around a smooth hull of
that part, a little off the skin. Rolling does not stretch cloth, so it starts at rest.
"""

import math
from dataclasses import dataclass

import numpy as np
from mathutils.bvhtree import BVHTree

from . import drape, flat
from .mirror import Refused, group, layout, world

GAP = 0.018  # off the skin, metres
SNAP = 0.045  # how near to the middle of the front counts as there, metres
UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Tube:
    """A part of the body: ``ring`` goes round it against the clock, seen from its top."""

    name: str
    middle: np.ndarray
    axis: np.ndarray  # to its top: the head, or where a limb joins the trunk
    x: np.ndarray  # these two span the plane across it
    y: np.ndarray
    ring: np.ndarray  # a convex outline in that plane
    trunk: bool


def _hull(points):
    """The convex outline of flat points, against the clock."""
    p = np.unique(np.round(points, 6), axis=0)
    if len(p) < 3:
        return p

    def half(rows):
        out = []
        for q in rows:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (q[1] - out[-2][1])
                                    - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(q)
        return out

    rows = p.tolist()
    return np.array(half(rows)[:-1] + half(rows[::-1])[:-1])


def _across(axis):
    """Two directions square to an axis; for the trunk to the right and to the back."""
    x = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1, 0])
    x = x - axis * (x @ axis)
    x /= np.linalg.norm(x)
    return x, np.cross(axis, x)


class Body:
    def __init__(self, verts, tris):
        self.verts, self.tris = verts, tris
        self.tree = BVHTree.FromPolygons(verts.tolist(), tris.tolist())
        self.low, self.high = verts.min(0), verts.max(0)
        self.tall = float(self.high[2] - self.low[2])
        near = np.abs(verts[:, 2] - (self.low[2] + 0.7 * self.tall)) < 0.03 * self.tall
        chest = verts[near] if near.any() else verts
        self.heart = np.array([(self.low[0] + self.high[0]) / 2, float(np.median(chest[:, 1])),
                               self.low[2] + 0.72 * self.tall])

    def rings(self, point, axis):
        """The closed lines where a plane cuts the body: [(n, 3)]."""
        d = (self.verts - point) @ axis
        d = np.where(d == 0, 1e-9, d)
        up = d[self.tris] > 0
        cut = np.nonzero(up.any(1) & ~up.all(1))[0]
        ends = {}
        for t, u in zip(self.tris[cut].tolist(), up[cut].tolist()):
            keys = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                if u[i] != u[j]:
                    a, b = min(t[i], t[j]), max(t[i], t[j])
                    keys.append((a, b))
            ends.setdefault(keys[0], []).append(keys[1])
            ends.setdefault(keys[1], []).append(keys[0])
        out, seen = [], set()
        for start in ends:
            if start in seen:
                continue
            line, here = [], start
            while here is not None:
                seen.add(here)
                line.append(here)
                here = next((k for k in ends[here] if k not in seen), None)
            if len(line) > 5:
                e = np.array(line)
                a, b = d[e[:, 0]], d[e[:, 1]]
                t = (a / (a - b))[:, None]
                out.append(self.verts[e[:, 0]] * (1 - t) + self.verts[e[:, 1]] * t)
        return out

    def _ring_at(self, point, axis, spot):
        """(length, ring) of the loop that passes by a spot."""
        best = None
        for ring in self.rings(point, axis):
            far = float(np.linalg.norm(ring - spot, axis=1).min())
            if best is None or far < best[0]:
                best = far, ring
        if best is None or best[0] > 0.05:
            return np.inf, None
        ring = best[1]
        return float(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).sum()), ring

    def tube(self, spot, normal, reach):
        """The part of the body around a spot of its skin, for ``reach`` metres each way."""
        start = spot - normal * 0.004

        def cost(way):
            long, _ring = self._ring_at(start, way, spot)
            return long * (1 + 0.5 * (1 - abs(way[2])))

        def way(lean, tip):
            return np.array([math.sin(lean) * math.cos(tip), math.sin(tip), math.cos(lean) * math.cos(tip)])

        lean, tip = 0.0, 0.0
        found = {0.0: cost(way(0, 0))}
        for a in np.radians(np.arange(-75, 91, 15)):
            found.setdefault(float(a), cost(way(a, 0)))
        lean = min(found, key=found.get)
        now = found[lean]
        step = math.radians(8)
        while step > math.radians(2):
            tries = {(lean + i * step, tip + j * step): 0.0 for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))}
            tries = {k: cost(way(*k)) for k in tries}
            k = min(tries, key=tries.get)
            if tries[k] < now:
                (lean, tip), now = k, tries[k]
            else:
                step /= 2
        axis = way(lean, tip)
        long, ring = self._ring_at(start, axis, spot)
        if ring is None:
            raise Refused("Point at the body")
        middle = ring.mean(0)
        trunk = abs(axis[2]) > 0.85 and abs(middle[0] - self.heart[0]) < 0.04 * self.tall
        if trunk:  # upright, and about the middle of the body
            axis = UP
            long, ring = self._ring_at(start, axis, spot)
            middle = ring.mean(0)
            middle[0] = self.heart[0]
        elif axis @ (self.heart - middle) < 0:
            axis = -axis
        x, y = _across(axis)
        flat2 = (ring - middle) @ np.stack([x, y], 1)
        points, base = [flat2], _hull(flat2)
        size = np.abs(base).max(0) * 1.15
        for s in np.linspace(-reach, reach, 9):
            if abs(s) < 1e-6:
                continue
            for other in self.rings(middle + axis * s, axis):
                q = (other - middle) @ np.stack([x, y], 1)
                length = float(np.linalg.norm(np.roll(other, -1, 0) - other, axis=1).sum())
                c = q.mean(0)
                # Both legs belong under a skirt; hands beside the hips do not, nor does the
                # trunk belong to a sleeve
                if (np.abs(c) < size * (0.8 if trunk else 0.6)).all() and length < (1.35 if trunk else 1.5) * long:
                    points.append(q)
        return Tube(self._name(middle, trunk, spot), middle, axis, x, y, _hull(np.concatenate(points)), trunk)

    def _name(self, middle, trunk, spot):
        high = (spot[2] - self.low[2]) / self.tall
        if trunk:
            return "Head" if high > 0.84 else "Body"
        side = "Left" if middle[0] > self.heart[0] else "Right"  # as the wearer says it
        return f"{side} {'Leg' if high < 0.45 and abs(middle[0] - self.heart[0]) < 0.11 * self.tall else 'Arm'}"


class Wrap:
    """Rolls flat places around a part of the body."""

    def __init__(self, tube, spot, gap, snap=True):
        self.tube = tube
        self.place = tube.name
        turn = np.radians(np.arange(0, 360, 10))
        round_ = np.stack([np.cos(turn), np.sin(turn)], 1) * gap
        ring = _hull((tube.ring[:, None] + round_[None]).reshape(-1, 2))
        closed = np.vstack([ring, ring[:1]])
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
        self.long = float(arc[-1])
        count = max(96, int(self.long / 0.006))
        at = np.arange(count) * self.long / count
        self.ring = np.stack([np.interp(at, arc, closed[:, k]) for k in (0, 1)], 1)
        ahead = np.roll(self.ring, -3, 0) - np.roll(self.ring, 3, 0)
        ahead /= np.linalg.norm(ahead, axis=1)[:, None]
        self.out = np.column_stack([ahead[:, 1], -ahead[:, 0]])
        d = spot - tube.middle
        p = np.array([d @ tube.x, d @ tube.y])
        self.up = float(d @ tube.axis)
        self.start = self._towards(p)
        if snap:
            for name, way in self._places():
                there = self._towards(way)
                off = (self.start - there + self.long / 2) % self.long - self.long / 2
                if abs(off) < min(SNAP, 0.12 * self.long):
                    self.start = there
                    self.place = f"{tube.name}, {name}" if name else tube.name
                    break

    def _towards(self, p):
        """How far along the ring the point lies that is out in this direction."""
        way = p / max(np.linalg.norm(p), 1e-9)
        k = int(np.argmax(self.ring @ way / np.linalg.norm(self.ring, axis=1)))
        return k * self.long / len(self.ring)

    def _places(self):
        t = self.tube
        if t.trunk:
            return (("front", np.array([0.0, -1])), ("back", np.array([0.0, 1])),
                    ("left side", np.array([1.0, 0])), ("right side", np.array([-1.0, 0])))
        side = 1.0 if t.middle[0] > 0 else -1.0
        out = np.array([side, 0.0, 0.6])  # over the outside, so that the seam lies beneath
        return (("outside", np.array([out @ t.x, out @ t.y])),
                ("front", np.array([t.x[1], t.y[1]]) * -1), ("back", np.array([t.x[1], t.y[1]])))

    def __call__(self, places):
        """World points for flat places, counted from the spot: x to the right, y up."""
        u, v = places[:, 0], places[:, 1]
        at = ((self.start + u) % self.long) / self.long * len(self.ring)
        i = np.floor(at).astype(int) % len(self.ring)
        t = (at - np.floor(at))[:, None]
        j = (i + 1) % len(self.ring)
        p = self.ring[i] * (1 - t) + self.ring[j] * t
        # More than once round: the ends lie over each other, not in each other
        over = np.maximum(np.abs(u) - self.long / 2, 0)[:, None]
        p = p + (self.out[i] * (1 - t) + self.out[j] * t) * np.minimum(over * 0.2, 0.02)
        tube = self.tube
        return tube.middle + p[:, :1] * tube.x + p[:, 1:] * tube.y + (self.up + v)[:, None] * tube.axis


_bodies = {}


def body_of(scene):
    """The body, read once for as long as it does not change. None without one."""
    objects = drape.body_objects(scene)
    if not objects:
        return None
    key = tuple((o.name, o.data.as_pointer() if o.data else 0, len(o.data.vertices),
                 tuple(round(x, 5) for row in o.matrix_world for x in row)) for o in objects)
    if _bodies.get("key") != key:
        parts = drape.body_parts(scene)
        if parts is None:
            return None
        _bodies.update(key=key, body=Body(*parts))
    return _bodies["body"]


class Placing:
    """One pattern on its way to the body."""

    def __init__(self, scene, obj, garment, pattern):
        self.scene, self.obj, self.garment, self.pattern = scene, obj, garment, pattern
        self.body = body_of(scene)
        if self.body is None:
            raise Refused("There is no body yet. Add a mannequin: Woman or Man, under Simulation")
        mine = np.nonzero(garment.owner == pattern)[0]
        self.vertices = garment.place_of[mine]
        others = garment.place_of[garment.owner != pattern]
        if np.isin(self.vertices, others).any() or len(np.unique(self.vertices)) < len(mine):
            raise Refused(f"{garment.names[pattern]} is joined to other pieces already, so it can't be moved on its own")
        self.mine = mine
        self.flat = garment.local[mine]
        t = garment.tris[garment.tri_owner == pattern]
        self.tris = np.searchsorted(mine, t)
        self.half = (garment.high[pattern] - garment.low[pattern]) / 2
        self.angle = 0.0  # turned by hand, quarter by quarter
        self.away = 0.0  # further off, by hand
        self._others()
        self.kept = None

    def _others(self):
        """Cloth that is on the body already: this piece goes over it."""
        points = []
        for name, g in flat.sheet(self.scene).items():
            obj = self.scene.objects.get(name)
            if obj is None or name in drape.running:
                continue
            w = world(obj, g)
            here = np.ones(len(w), bool) if name != self.garment.name else g.owner != self.pattern
            points.append(w[here][:: max(1, len(w) // 20000)])
        self.cloth = np.concatenate(points) if points else np.zeros((0, 3))

    def turned(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return self.flat @ np.array([[c, s], [-s, c]])

    def at(self, spot, normal, free=False):
        """Wrap it with its middle at a spot of the skin. Returns world points."""
        spot, normal = np.asarray(spot, float), np.asarray(normal, float)
        places = self.turned()
        high = float(np.abs(places[:, 1]).max())
        tube = self._tube(spot, normal, high)
        wrap = Wrap(tube, spot, GAP, not free)
        extra = self._over(tube, wrap, places)
        if extra + self.away > 1e-4:
            wrap = Wrap(tube, spot, GAP + extra + self.away, not free)
        self.wrap = wrap
        self.points = wrap(places)
        return self.points

    def _tube(self, spot, normal, high):
        """Finding the part of the body takes a tenth of a second: once will do while the
        mouse stays about there."""
        if self.kept is not None:
            tube, was, reach = self.kept
            d = spot - tube.middle
            p = np.array([d @ tube.x, d @ tube.y])
            near = float(np.linalg.norm(tube.ring - p, axis=1).min())
            if reach == high and abs(float((spot - was) @ tube.axis)) < 0.03 and near < 0.05:
                return tube
        tube = self.body.tube(spot, normal, min(high, 0.5 * self.body.tall))
        self.kept = tube, spot, high
        return tube

    def _over(self, tube, wrap, places):
        """How much further out it must be to clear the cloth beneath."""
        if not len(self.cloth):
            return 0.0
        d = self.cloth - tube.middle
        v = d @ tube.axis - wrap.up
        near = d[np.abs(v) < np.abs(places[:, 1]).max()]
        if not len(near):
            return 0.0
        p = np.stack([near @ tube.x, near @ tube.y], 1)
        ring = wrap.ring[:: max(1, len(wrap.ring) // 90)]
        out = wrap.out[:: max(1, len(wrap.out) // 90)]
        i = np.argmax(p @ (ring / np.linalg.norm(ring, axis=1)[:, None]).T, axis=1)
        far = ((p - ring[i]) * out[i]).sum(1)
        around = i * (wrap.long / len(ring))
        off = (around - wrap.start + wrap.long / 2) % wrap.long - wrap.long / 2
        wide = np.abs(places[:, 0]).max()
        beneath = far[(np.abs(off) < wide - 0.02) & (far > -0.012) & (far < 0.08)]
        if len(beneath) < 0.01 * len(self.flat):
            return 0.0
        return float(np.percentile(beneath, 97)) + 0.008

    def keep(self, context):
        """Leave it there. A linked piece that waits beside the body goes to the other side.
        Returns the patterns that were placed."""
        obj, g = self.obj, self.garment
        co = drape.world_points(obj)
        co[self.vertices] = self.points
        placed = [self.pattern]
        flats = layout(g)
        for link in group(obj, self.pattern):
            if link.b in placed or linalg.det(link.turn) > 0 or not self._waits(link.b):
                continue
            theirs = np.nonzero(g.owner == link.b)[0]
            vertices = g.place_of[theirs]
            if np.isin(vertices, g.place_of[g.owner != link.b]).any():
                continue
            back = link.back()
            c, s = math.cos(self.angle), math.sin(self.angle)
            here = (back(flats[theirs]) - g.centre[self.pattern]) @ np.array([[c, s], [-s, c]])
            there = self.wrap(here)
            there[:, 0] = 2 * self.body.heart[0] - there[:, 0]
            co[vertices] = there
            placed.append(link.b)
        drape.put_back(obj, co)
        if "stitcher_settled" in obj:
            del obj["stitcher_settled"]
        stored = set(obj.get(PLACED, [])) | set(placed)
        obj[PLACED] = sorted(stored)
        from . import drawing, properties

        properties.refresh_object_caches(self.scene.stitcher, obj)
        drawing.tag_dirty()
        flat.touch()
        return placed

    def _waits(self, pattern):
        return "stitcher_drawn" in self.obj and pattern not in set(self.obj.get(PLACED, [])) \
            or self.garment.names[pattern].endswith("(Mirrored)") and pattern not in set(self.obj.get(PLACED, []))


PLACED = "stitcher_placed"  # on the object: patterns that were put on the body by hand


def ray(view):
    """Where the mouse points in a 3D view: (from, way)."""
    from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

    return (region_2d_to_origin_3d(view.region, view.rv3d, view.mouse),
            region_2d_to_vector_3d(view.region, view.rv3d, view.mouse))
