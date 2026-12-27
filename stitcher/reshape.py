"""Changing the shape of a pattern, with everything on it moving along.

The mesh keeps its points and triangles, so sewing, folds and picked points
survive. Only the flat place of every point changes: the outline follows the
hand, the inside follows the outline. ``WORN`` remembers the flat shape the
3D cloth was last draped from, until a simulation has caught up.
"""

import math

import numpy as np

from . import flat
from .cloth.pieces import _where, loops

WORN = "stitcher_worn"  # corner attribute: the flat place before the edits, metres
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
        for run in loops(e[first[times == 1]]):
            if len(run) < 4 or run[0] != run[-1]:
                continue
            run = np.array(run[:-1])
            self.runs.append(run)
            self.points.append(self._points(garment.local[run], np.isin(run, list(ends))))

    @staticmethod
    def _points(shape, marked):
        n = len(shape)
        before, after = shape - np.roll(shape, 1, 0), np.roll(shape, -1, 0) - shape
        turn = np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(1)))
        out = np.nonzero((turn > CORNER) | marked)[0].tolist()
        # Points almost on top of each other are one: the sharpest
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(after, axis=1))])
        kept = []
        for k in sorted(out, key=lambda k: -turn[k]):
            if all(min(abs(arc[k] - arc[j]), arc[-1] - abs(arc[k] - arc[j])) > 0.004 for j in kept):
                kept.append(k)
        if len(kept) < 3:  # a round piece
            start = kept[0] if kept else 0
            kept = [int(np.searchsorted(arc, (arc[start] + arc[-1] * q / 4) % arc[-1])) % n for q in range(4)]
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


def copy_field(garment, pattern, used, value, other, mirrored):
    """The same field on a matching pattern."""
    t = garment.tris[garment.tri_owner == pattern]
    local = np.searchsorted(used, t)
    theirs = np.unique(garment.tris[garment.tri_owner == other])
    points = garment.local[theirs] * ((-1, 1) if mirrored else (1, 1))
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
        twins = matching(obj, garment, outline.pattern, outline) if match else []

        def field(places, value, even=0):
            used, value = spread(garment, outline.pattern, places, value, even)
            parts = [(outline.pattern, used, value, False)]
            for p, mirrored in twins:
                parts.append((p, *copy_field(garment, outline.pattern, used, value, p, mirrored), mirrored))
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
        return [p for p, *_rest in self.parts]

    def _at(self, step):
        out = self.start.copy()
        for _p, used, value, mirrored in self.parts:
            out[used] += value[:, None] * (np.asarray(step) * ((-1, 1) if mirrored else (1, 1)))
        return out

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
        g.recut(changed, None)
        g.settle(obj, changed)
        return record.name
    return None


def _uv(me, name):
    layer = me.uv_layers.get(name)
    if layer is None:
        return None
    out = np.empty(len(me.loops) * 2, np.float32)
    layer.data.foreach_get("uv", out)
    return out.reshape(-1, 2).astype(np.float64)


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
            fit = np.linalg.lstsq(a, self.uv[mine], rcond=None)[0]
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
    uv = _uv(me, flat.layer_name(obj)) * obj["md_layout_scale"]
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
    uv += moved[corners] / obj["md_layout_scale"]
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
    if "md_pattern" in me.attributes and "md_layout_scale" in obj or flat.PATTERN in me.uv_layers:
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

