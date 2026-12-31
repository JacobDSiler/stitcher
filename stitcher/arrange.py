"""Wrap a flat pattern around the body at the spot one points at.

The tightest loop around the body through that spot tells which part it is, an arm or
the trunk, and which way it runs. The pattern is then rolled around a smooth hull of
that part, a little off the skin. Rolling does not stretch cloth, so it starts at rest.
"""

import math
from dataclasses import dataclass

import numpy as np
from mathutils.bvhtree import BVHTree

from . import drape, flat, linalg
from .mirror import Refused, group, layout, world

GAP = 0.018  # off the skin, metres
LEVEL = 0.04  # metres, up and down
ABOVE = 0.05  # above the shoulders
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

    @property
    def shoulder(self):
        """Height of the shoulders, halfway between neck and arm."""
        if not hasattr(self, "_shoulder"):
            off = np.abs(self.verts[:, 0] - self.heart[0]) / self.tall
            there = self.verts[(off > 0.066) & (off < 0.088), 2]
            self._shoulder = float(there.max()) if len(there) else float(self.verts[:, 2].max())
        return self._shoulder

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

    def tube(self, spot, normal, reach, whole=False):
        """The part of the body around a spot of its skin, for ``reach`` metres each way.
        ``whole``: around the body, even when pointing at a leg or an arm."""
        start = spot - normal * 0.004

        def cost(way):
            long, _ring = self._ring_at(start, way, spot)
            return long * (1 + 0.5 * (1 - abs(way[2])))

        def way(lean, tip):
            return np.array([math.sin(lean) * math.cos(tip), math.sin(tip), math.cos(lean) * math.cos(tip)])

        # Between the arms it is the trunk or the head, whatever loop is shortest there. Above
        # the armpits a level cut takes in the arms: measured just beneath them.
        high = (spot[2] - self.low[2]) / self.tall
        core = whole or high > 0.5 and abs(spot[0] - self.heart[0]) < 0.085 * self.tall
        level = high if 0.82 < high < 0.87 else 0.91 if high >= 0.87 else min(max(high, 0.52), 0.7)
        lean, tip = 0.0, 0.0
        found = {0.0: cost(way(0, 0))}
        for a in () if core else np.radians(np.arange(-75, 91, 15)):
            found.setdefault(float(a), cost(way(a, 0)))
        lean = min(found, key=found.get)
        now = found[lean]
        step = math.radians(8)
        while step > math.radians(2) and not core:
            tries = {(lean + i * step, tip + j * step): 0.0 for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))}
            tries = {k: cost(way(*k)) for k in tries}
            k = min(tries, key=tries.get)
            if tries[k] < now:
                (lean, tip), now = k, tries[k]
            else:
                step /= 2
        axis = way(lean, tip)
        if core:
            here = np.array([self.heart[0], self.heart[1], self.low[2] + level * self.tall])
            rings = [r for r in self.rings(here, UP) if abs(r[:, 0].mean() - self.heart[0]) < 0.05 * self.tall]
            if not rings:
                raise Refused("Point at the body")
            ring = max(rings, key=lambda r: np.ptp(r, axis=0).max())
        else:
            _long, ring = self._ring_at(start, axis, spot)
            if ring is None:
                raise Refused("Point at the body")
        middle = ring.mean(0)
        trunk = core or abs(axis[2]) > 0.85 and abs(middle[0] - self.heart[0]) < 0.04 * self.tall
        if trunk:  # upright, and about the middle of the body
            axis = UP
            if not core:
                _long, ring = self._ring_at(start, axis, spot)
                middle = ring.mean(0)
            middle[0] = self.heart[0]
        elif axis @ (self.heart - middle) < 0:
            axis = -axis
        if not trunk:
            axis, ring = self._along(ring, axis, reach)
            middle = ring.mean(0)
        long = float(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).sum())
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

    def _along(self, ring, axis, reach):
        """The way a limb runs, from the middles of its cuts: the shortest loop at a shoulder
        or a hip lies askew."""
        middle = ring.mean(0)
        long = float(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).sum())
        for _ in range(3):
            found = [middle]
            for way in (1, -1):
                at = middle
                for _step in range(5):
                    at = at + axis * way * min(reach, 0.25) / 5
                    near = [(np.linalg.norm(r.mean(0) - at), r) for r in self.rings(at, axis)]
                    near = [(far, r) for far, r in near if far < 0.12 * long + 0.02 and np.linalg.norm(
                        np.roll(r, -1, 0) - r, axis=1).sum() < (1.1 if way > 0 else 1.3) * long]
                    if not near:
                        break
                    at = min(near, key=lambda n: n[0])[1].mean(0)
                    found.append(at)
            if len(found) < 3:
                break
            found = np.array(found)
            way = linalg.svd(found - found.mean(0))[2][0]
            way = way if way @ axis > 0 else -way
            same = way @ axis > 0.9995
            axis = way
            middle = found.mean(0)
            here = [r for r in self.rings(middle, axis)
                    if np.linalg.norm(np.roll(r, -1, 0) - r, axis=1).sum() < 1.3 * long]
            if here:
                ring = min(here, key=lambda r: np.linalg.norm(r.mean(0) - middle))
                middle = ring.mean(0)
            if same:
                break
        return axis, ring

    def _name(self, middle, trunk, spot):
        high = (spot[2] - self.low[2]) / self.tall
        if trunk:
            return "Body" if high < 0.82 else "Neck" if high < 0.87 else "Head"
        side = "Left" if middle[0] > self.heart[0] else "Right"  # as the wearer says it
        return f"{side} {'Leg' if high < 0.5 and abs(middle[0] - self.heart[0]) < 0.12 * self.tall else 'Arm'}"


class Wrap:
    """Rolls flat places around a part of the body."""

    def __init__(self, tube, spot, gap, snap=SNAP, to=None):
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
        self.to = to
        if to is not None:  # as decided before it was moved further off
            self.start = self._towards(to)
        elif snap:
            for name, way in self._places():
                there = self._towards(way)
                off = (self.start - there + self.long / 2) % self.long - self.long / 2
                if abs(off) < min(snap, 0.12 * self.long):
                    self.start, self.to = there, way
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
        self.whole = None  # around the body (True) or the limb (False), by hand
        # A skirt reaches above the legs and is alike left and right; half a pair of trousers is not
        line = garment.local[mine]
        rows = np.linspace(-0.45, 0.45, 13) * 2 * self.half[1]
        near = [line[np.abs(line[:, 1] - y) < max(0.015, self.half[1] / 10), 0] for y in rows]
        self.even = all(abs(r.min() + r.max()) < 0.05 * self.half[0] + 0.01 for r in near if len(r))
        self._others()
        self.kept = None

    def _others(self):
        """Cloth that is on the body already: this piece goes over it."""
        points, which = [], []
        for name, g in flat.sheet(self.scene).items():
            obj = self.scene.objects.get(name)
            if obj is None or name in drape.running:
                continue
            w = world(obj, g)
            here = np.ones(len(w), bool) if name != self.garment.name else g.owner != self.pattern
            step = max(1, len(w) // 20000)
            points.append(w[here][::step])
            which.append(g.owner[here][::step] + 1000 * len(which))
        g, w = self.garment, world(self.obj, self.garment)
        self.levels = [(g.names[p], float(z.min()), float(z.max())) for p in self.obj.get(PLACED, [])
                       if p != self.pattern and p < g.count and g.used[p] for z in [w[g.owner == p, 2]]]
        self.cloth_of = np.concatenate(which) if which else np.zeros(0, int)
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
        middle = self.kept[3] or tube.trunk and self.even  # it belongs in the middle
        snap = 0.0 if free else 2.5 * SNAP if middle else SNAP
        wrap = Wrap(tube, spot, GAP, snap)
        level = None if free or not tube.trunk else self._level(tube, wrap.up, places)
        if level is not None:
            wrap.up += level[0]
            wrap.place += f", {level[1]}"
        extra = self._over(tube, wrap, places)
        if extra + self.away > 1e-4:
            up, place = wrap.up, wrap.place
            wrap = Wrap(tube, spot, GAP + extra + self.away, 0, wrap.to)
            wrap.up, wrap.place = up, place
        self.wrap = wrap
        self.points = wrap(places)
        return self.points

    def _level(self, tube, up, places):
        """How far to lift the piece so that it is level with one that is placed already, or so that
        its top lies above the shoulders: from below them its seams would pull through the body."""
        if tube.axis[2] < 0.95:
            return None
        here = float(tube.middle[2]) + up
        low, high = here + float(places[:, 1].min()), here + float(places[:, 1].max())
        found = [(theirs - mine, f"level with {name}") for name, a, b in self.levels
                 for theirs, mine in ((b, high), (a, low)) if abs(theirs - mine) < LEVEL]
        if found:
            return min(found, key=lambda f: abs(f[0]))
        lift = self.body.shoulder + ABOVE - high
        return (lift, "over the shoulders") if -LEVEL < lift < 2.5 * LEVEL else None

    def _tube(self, spot, normal, high):
        whole = self._around(spot, high)
        """Finding the part of the body takes a tenth of a second: once will do while the
        mouse stays about there."""
        if self.kept is not None:
            tube, was, reach, around = self.kept
            d = spot - tube.middle
            p = np.array([d @ tube.x, d @ tube.y])
            near = float(np.linalg.norm(tube.ring - p, axis=1).min())
            if reach == high and around == whole and abs(float((spot - was) @ tube.axis)) < 0.06 and near < 0.05:
                return tube
        tube = self.body.tube(spot, normal, min(high, 0.5 * self.body.tall), whole)
        self.kept = tube, spot, high, whole
        return tube

    def _around(self, spot, high):
        if self.whole is not None:
            return self.whole
        low, tall = self.body.low[2], self.body.tall
        leg = abs(spot[0] - self.body.heart[0]) < 0.12 * tall and spot[2] < low + 0.52 * tall
        return bool(leg and self.even and spot[2] + high > low + 0.52 * tall)

    def _over(self, tube, wrap, places):
        """How much further out it must be to clear the cloth beneath."""
        if not len(self.cloth):
            return 0.0
        d = self.cloth - tube.middle
        if not tube.trunk:  # a sleeve goes over a sleeve, not over the shirt beside it
            across = d - (d @ tube.axis)[:, None] * tube.axis
            wide = 1.5 * np.linalg.norm(wrap.ring, axis=1).max()
            d = d[np.isin(self.cloth_of, [k for k in np.unique(self.cloth_of)
                                          if np.linalg.norm(across[self.cloth_of == k].mean(0)) < 0.4 * wide])]
            if not len(d):
                return 0.0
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
            if link.b in placed or link.turn[0, 0] * link.turn[1, 1] > link.turn[0, 1] * link.turn[1, 0] or not self._waits(link.b):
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
