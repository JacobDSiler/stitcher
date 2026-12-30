"""Mirrored patterns: unfold one at an edge, make halves or pairs alike, and keep them so.

A link says where a place of one pattern is on another, or on the other half of the same
one: ``b = turn @ a + shift``, in metres on the flat sheet as MD laid it out. Those places
only change where a pattern is reshaped, so a link stays true, whatever is edited.
"""

import math
from dataclasses import dataclass

import bmesh
import numpy as np

from . import detection, flat, identity, linalg, properties, reshape, stitching

LINKS = "stitcher_links"  # on the object: eight numbers a link
STRAIGHT = 0.003  # an edge that bends less than this can be a fold, metres


class Refused(ValueError):
    """What was asked cannot be done; the text tells the user why."""


@dataclass
class Link:
    a: int
    b: int
    turn: np.ndarray  # 2x2
    shift: np.ndarray

    def back(self):
        turn = linalg.inv(self.turn)
        return Link(self.b, self.a, turn, -turn @ self.shift)

    def then(self, other):
        return Link(self.a, other.b, other.turn @ self.turn, other.turn @ self.shift + other.shift)

    def __call__(self, places):
        return np.asarray(places) @ self.turn.T + self.shift


def over(pattern, normal, far):
    """The link of a pattern with itself, mirrored over the line normal . place + far = 0."""
    normal = np.asarray(normal, float)
    return Link(pattern, pattern, np.eye(2) - 2 * np.outer(normal, normal), -2 * far * normal)


# -- links that are kept ----------------------------------------------------


def links_of(obj):
    stored = np.array(obj.get(LINKS, []), float).reshape(-1, 8)
    return [Link(int(r[0]), int(r[1]), r[2:6].reshape(2, 2), r[6:8]) for r in stored]


def store(obj, links):
    if links:
        obj[LINKS] = [float(x) for k in links for x in (k.a, k.b, *k.turn.ravel(), *k.shift)]
    elif LINKS in obj:
        del obj[LINKS]


def linked(obj):
    """Patterns that have a link."""
    return {p for k in links_of(obj) for p in (k.a, k.b)}


def add_link(obj, link):
    store(obj, [k for k in links_of(obj) if {k.a, k.b} != {link.a, link.b}] + [link])


def unlink(obj, patterns):
    patterns = set(patterns)
    kept = [k for k in links_of(obj) if not patterns & {k.a, k.b}]
    gone = len(links_of(obj)) - len(kept)
    store(obj, kept)
    return gone


def group(obj, pattern):
    """Links from a pattern to all that change along with it, through others too."""
    links = links_of(obj)
    links += [k.back() for k in links if k.a != k.b]
    found, todo = [], [over(pattern, (0, 0), 0)]

    def known(link):
        return any(link.b == k.b and np.abs(link.turn - k.turn).max() < 1e-3
                   and np.abs(link.shift - k.shift).max() < 1e-3 for k in [*found, *todo])

    first = todo[0]
    while todo and len(found) < 16:
        here = todo.pop(0)
        if here is not first:
            found.append(here)
        for k in links:
            if k.a == here.b:
                there = here.then(k)
                same = there.b == pattern and np.abs(there.turn - np.eye(2)).max() < 1e-3
                if not same and not known(there):
                    todo.append(there)
    return found


def local(garment, link):
    """A link for ``garment.local``: (turn, shift)."""
    return link.turn, link.turn @ garment.centre[link.a] + link.shift - garment.centre[link.b]


# -- where the mirror is ----------------------------------------------------


def layout(garment):
    """Flat place of every place of a garment, metres."""
    return garment.local + garment.centre[garment.owner]


def world(obj, garment):
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return (co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])[garment.place_of]


def middle_of(points):
    """The wearer's middle: bodies stand at 0, unless this garment is worn elsewhere.
    Half a garment ends there."""
    low, high = float(points[:, 0].min()), float(points[:, 0].max())
    return 0.0 if low < 0.04 and high > -0.04 else (low + high) / 2


def _closed(points, count=240):
    """A closed line as evenly spaced points."""
    ring = np.vstack([points, points[:1]])
    arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))])
    at = np.linspace(0, arc[-1], count, endpoint=False)
    return np.stack([np.interp(at, arc, ring[:, k]) for k in (0, 1)], 1)


def _apart(points, ring):
    """How far points are from a closed line: each of them."""
    along = np.roll(ring, -1, 0) - ring
    d = points[:, None] - ring[None]
    t = np.clip((d * along).sum(2) / np.maximum((along ** 2).sum(1), 1e-15), 0, 1)
    return np.sqrt(((d - along * t[:, :, None]) ** 2).sum(2)).min(1)


def _outer(garment, pattern):
    """Places along the outside of a pattern, against the clock."""
    runs = reshape.Outline(garment, pattern).runs
    if not runs:
        raise Refused(f"{garment.names[pattern]} has no outline that can be mirrored")

    def area(run):
        p = garment.local[run]
        q = np.roll(p, -1, 0)
        return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum()) / 2

    run = max(runs, key=lambda r: abs(area(r)))
    return run if area(run) > 0 else run[::-1]


def middle_line(garment, pattern, worn, middle=0.0):
    """The line a pattern is best mirrored over: (normal, far, mean error in metres).

    Where it is worn across the middle of the body says about where; the outline says
    exactly. A piece worn to one side can still be alike on both halves, as sleeves are."""
    flat_ = layout(garment)
    ring = _closed(flat_[_outer(garment, pattern)])
    centre = ring.mean(0)
    mine = np.nonzero(garment.owner == pattern)[0]
    mine = mine[:: max(1, len(mine) // 3000)]
    x = worn[mine, 0] - middle
    a = np.column_stack([flat_[mine] - centre, np.ones(len(mine))])
    slope = linalg.lstsq(a, x, rcond=None)[0]
    size = float(np.linalg.norm(slope[:2]))
    guesses = []
    if x.min() < -0.01 and x.max() > 0.01 and size > 0.2:
        guesses.append((math.atan2(slope[1], slope[0]), slope[2] / size))
    crossing = bool(guesses)
    spread_ = np.cov((ring - centre).T)
    turn = 0.5 * math.atan2(2 * spread_[0, 1], spread_[0, 0] - spread_[1, 1])
    guesses += [(turn, 0.0), (turn + math.pi / 2, 0.0)]

    def error(angle, far):
        """Mean difference; one corner that is far off counts no more than others."""
        n = np.array([math.cos(angle), math.sin(angle)])
        p = ring - centre
        return float(np.minimum(_apart(p - 2 * (p @ n + far)[:, None] * n, p), 0.02).mean())

    def settle(angle, far, turning=True):
        """The best line nearby; a better fit must be worth its distance from the guess."""
        def cost(a, f):
            return error(a, f) + (0.06 * abs(a - angle) + 0.1 * abs(f - far)) * crossing

        at, now, da, df = (angle, far), cost(angle, far), math.radians(8), 0.03
        while df > 0.00005:
            found = [(cost(at[0] + i * da, at[1] + j * df), (at[0] + i * da, at[1] + j * df))
                     for i in ((-1, 0, 1) if turning else (0,)) for j in (-1, 0, 1) if i or j]
            low, there = min(found)
            if low < now:
                now, at = low, there
            else:
                da, df = da / 2, df / 2
        return at

    best = None
    for k, guess in enumerate(guesses):
        angle, far = settle(*guess)
        # Pieces lie straight on the sheet: a line that is a little askew comes from what is
        # not alike yet
        straight = round(angle / (math.pi / 2)) * math.pi / 2
        if abs(angle - straight) < math.radians(6):
            other = settle(straight, far, False)
            if error(*other) < 1.4 * error(angle, far) + 0.003:
                angle, far = other
        now = error(angle, far)
        # The way it is worn counts, unless its outline clearly says otherwise
        score = now + (0.02 if crossing and k else 0.0)
        if best is None or score < best[0]:
            best = score, angle, far, now
    _score, angle, far, now = best
    n = np.array([math.cos(angle), math.sin(angle)])
    return n, far - float(n @ centre), now


def counterpart(garment, pattern, worn, middle=0.0, taken=()):
    """The piece on the other side of the body: (link, mean difference), or None."""
    flat_ = layout(garment)
    count = garment.count
    many = np.maximum(np.bincount(garment.owner, minlength=count), 1)
    centre = np.stack([np.bincount(garment.owner, worn[:, k], count) for k in range(3)], 1) / many[:, None]
    there = centre[pattern] * (-1, 1, 1) + (2 * middle, 0, 0)
    outer = _outer(garment, pattern)
    ring, cloth = _closed(flat_[outer], 80), worn[outer] * (-1, 1, 1) + (2 * middle, 0, 0)
    size = garment.high - garment.low
    big = float(np.linalg.norm(size[pattern]))
    heart = ring.mean(0)
    starts, outlines = [], {}
    for p in np.nonzero(garment.used)[0].tolist():
        far = float(np.linalg.norm(centre[p] - there))
        if p == pattern or p in taken or p in garment.hidden or far > max(0.06, 0.35 * big) \
                or not 0.75 < np.linalg.norm(size[p]) / big < 1.33:
            continue
        try:
            theirs = _outer(garment, p)
        except Refused:
            continue
        other = _closed(flat_[theirs], 80)
        outlines[p] = theirs, other
        for angle in np.arange(4) * math.pi / 2:
            c, s = math.cos(angle), math.sin(angle)
            turn = np.array([[c, -s], [s, c]]) @ np.diag([-1.0, 1.0])
            pin = other.mean(0)
            now = float(_apart((ring - heart) @ turn.T + pin, other).mean())
            if now < 0.2 * big:
                starts.append((now + 0.05 * far, p, turn, pin, now))
    best = None
    for _rank, p, turn, pin, now in sorted(starts, key=lambda s: s[0])[:4]:
        theirs, other = outlines[p]

        def settle(now, turn, pin, da):
            ds = 0.02
            while ds > 0.0003:
                found = []
                for a, x, y in ((0, ds, 0), (0, -ds, 0), (0, 0, ds), (0, 0, -ds), (da, 0, 0), (-da, 0, 0)):
                    t = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ turn
                    found.append((float(_apart((ring - heart) @ t.T + pin + (x, y), other).mean()), t, pin + (x, y)))
                low, t, at = min(found, key=lambda f: f[0])
                if low < now:
                    now, turn, pin = low, t, at
                else:
                    ds, da = ds / 2, da / 2
            return now, turn, pin

        plain, askew = settle(now, turn, pin, 0.0), settle(now, turn, pin, math.radians(6))
        # Some lie askew on the sheet. But if turning helps only a little, they are just not alike yet
        if float((askew[1] * turn).sum()) / 2 < math.cos(math.radians(20)):
            askew = plain  # it has turned round to another of the starts
        fits = askew[0] < min(0.0006, 0.4 * plain[0]) or plain[0] > max(0.006, 0.03 * big)
        now, turn, pin = askew if fits else plain
        # Shapes that fit several ways round: see which way it is worn
        shift = pin - turn @ heart
        some = slice(None, None, max(1, len(outer) // 60))
        mapped = flat_[outer][some] @ turn.T + shift
        near = np.linalg.norm(flat_[theirs][None] - mapped[:, None], axis=2).argmin(1)
        off = float(np.linalg.norm(worn[theirs][near] - cloth[some], axis=1).mean())
        if off < max(0.06, 0.12 * big) and (best is None or now * 3 + off < best[0]):
            best = now * 3 + off, Link(pattern, p, turn, shift), now
    return None if best is None or best[2] > max(0.006, 0.03 * big) else best[1:]


def mirror_image(obj, garment, pattern, worn, middle=0.0):
    """Where a pattern's other half or other piece is: a link, or None."""
    known = [k for k in group(obj, pattern) if linalg.det(k.turn) < 0]
    if known:
        return known[0]
    if not len(np.nonzero(garment.owner == pattern)[0]):
        return None
    try:
        x = worn[garment.owner == pattern, 0] - middle
        if x.min() < -0.02 and x.max() > 0.02 and abs(x.mean()) < 0.3 * (x.max() - x.min()):
            normal, far, error = middle_line(garment, pattern, worn, middle)
            return over(pattern, normal, far) if error < 0.012 else None
        found = counterpart(garment, pattern, worn, middle)
        return found[0] if found and found[1] < 0.012 else None
    except Refused:
        return None


# -- giving a pattern another outline ---------------------------------------


def _arc(points):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])


def _corners(ring):
    """Which points of a closed line are corners."""
    before, after = ring - np.roll(ring, 1, 0), np.roll(ring, -1, 0) - ring
    turn = np.abs(np.arctan2(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0], (before * after).sum(1)))
    return np.nonzero(turn > reshape.CORNER)[0]


def conform(garment, pattern, wanted):
    """New ``local`` places with a pattern's outline laid onto the closed line ``wanted``
    (metres on the sheet, against the clock): corner to corner, evenly in between."""
    run = _outer(garment, pattern)
    here = garment.local[run]
    goal = np.asarray(wanted) - garment.centre[pattern]
    big = float(np.linalg.norm(garment.high[pattern] - garment.low[pattern]))
    c0, c1 = _corners(here), _corners(goal)
    pairs = []
    if len(c0) and len(c1):
        far = np.linalg.norm(here[c0][:, None] - goal[c1][None], axis=2)
        for i in range(len(c0)):
            j = int(far[i].argmin())
            if far[i, j] < 0.15 * big and int(far[:, j].argmin()) == i:
                pairs.append((int(c0[i]), int(c1[j])))
    if pairs:  # they must follow each other in the same order on both
        first = pairs[0][1]
        kept = [pairs[0]]
        for i, j in pairs[1:]:
            if (j - first) % len(goal) > (kept[-1][1] - first) % len(goal):
                kept.append((i, j))
        pairs = kept
    else:
        i, j = divmod(int(np.linalg.norm(here[:, None] - goal[None], axis=2).argmin()), len(goal))
        pairs = [(i, j)]
    new = here.copy()
    for (i, j), (i2, j2) in zip(pairs, pairs[1:] + pairs[:1]):
        mine = np.arange(i, i + ((i2 - i) % len(here) or len(here)) + 1) % len(here)
        theirs = goal[np.arange(j, j + ((j2 - j) % len(goal) or len(goal)) + 1) % len(goal)]
        a, b = _arc(here[mine]), _arc(theirs)
        if a[-1] <= 0 or b[-1] <= 0:
            continue
        at = a / a[-1] * b[-1]
        new[mine] = np.stack([np.interp(at, b, theirs[:, k]) for k in (0, 1)], 1)
    move = new - here
    rows = garment.tri_owner == pattern
    tris = garment.tris[rows]
    was = reshape._signed(garment.local[tris])
    for even in (0, 1, 2):
        out = garment.local.copy()
        for k in (0, 1):
            used, value = reshape.spread(garment, pattern, run, move[:, k], even)
            out[used, k] += value
        now = reshape._signed(out[tris]) * np.sign(was)
        if (now > 0.02 * np.abs(was)).all():
            return out, float(np.linalg.norm(move, axis=1).max())
    raise Refused(f"{garment.names[pattern]} is too different to take on that shape: it would fold over itself")


def both_halves(garment, pattern, normal, far, side):
    """The outline of a pattern with the half on one side of a line mirrored onto the
    other. ``side`` 1 keeps the half that the normal points to."""
    ring = layout(garment)[_outer(garment, pattern)]
    d = (ring @ normal + far) * side
    big = float(np.abs(d).max())
    d = np.where(np.abs(d) < 1e-3 * big, 0.0, d)
    keep = d > 0
    if keep.all() or not keep.any():
        raise Refused(f"{garment.names[pattern]} lies on one side of its middle line")
    starts = np.nonzero(keep & ~np.roll(keep, 1))[0]
    if len(starts) > 1:  # small wiggles at the line do not count
        n = len(ring)
        long = [int(np.argmin(np.roll(keep, -s))) or n for s in starts.tolist()]
        area = [float(np.roll(d, -s)[:k].max()) for s, k in zip(starts.tolist(), long)]
        real = [s for s, a in zip(starts.tolist(), area) if a > 0.04 * big]
        if len(real) != 1:
            raise Refused(f"The outline of {garment.names[pattern]} crosses its middle {2 * len(starts)} times, "
                          "so there is no single half to mirror")
        starts = np.array(real)
    s, n = int(starts[0]), len(ring)
    many = int(np.argmin(np.roll(keep, -s))) or n
    half = np.arange(s, s + many) % n

    def meet(i, j):
        """Where the outline crosses the line, between a kept point and the next one out."""
        t = d[i] / max(d[i] - d[j], 1e-12)
        p = ring[i] + (ring[j] - ring[i]) * t
        return p - (p @ normal + far) * normal

    chain = np.vstack([meet(half[0], (s - 1) % n), ring[half], meet(half[-1], (s + many) % n)])
    image = chain[-2:0:-1]
    return np.vstack([chain, image - 2 * (image @ normal + far)[:, None] * normal])


def recut(obj, garment, new):
    """Give patterns new flat places, as Edit Pattern does. Returns which changed."""
    changed = np.unique(garment.owner[np.abs(new - garment.local).max(1) > 1e-7]).tolist()
    if not changed:
        return []
    old = garment.local
    printed = reshape._Print(obj, garment, flat.corners_of(garment), changed)
    reshape.remember(obj)
    garment.local = new
    reshape.write(obj, garment, old, new, printed.at(new))
    garment.settle(obj, changed)
    return changed


# -- new cloth ----------------------------------------------------------------


def _free_spot(garment, pattern, gap=0.04):
    """Where on the sheet a mirrored copy fits: the shift for x -> -x."""
    low, high = garment.low, garment.high
    size = high[pattern] - low[pattern]
    used = np.nonzero(garment.used)[0]
    span = float((high[used] - low[used]).max())
    for far in np.arange(0, 6 * span, 0.05):
        for x in (high[pattern][0] + gap + far, low[pattern][0] - gap - far - size[0]):
            corner = np.array([x, low[pattern][1]])
            if not ((corner < high[used] + gap / 2) & (corner + size > low[used] - gap / 2)).all(1).any():
                return np.array([x + size[0] + low[pattern][0], 0.0])
    return np.array([high[used][:, 0].max() + gap + size[0] + low[pattern][0], 0.0])


def grow(scene, obj, garment, pattern, link, place, fold=()):
    """Add the mirror image of a pattern to the mesh, joined to it along ``fold`` (mesh
    vertices, whose places lie on the mirror line), or as a pattern of its own.

    ``place`` moves points of the mesh to the other side. Returns {vertex: its image}."""
    me = obj.data
    if me.users > 1:
        me = obj.data = me.copy()
    identity.ensure_uids(scene, [obj])
    alone = not len(fold)
    number = len(garment.names) if alone else pattern
    scale = flat.scale_of(obj)
    flats = layout(garment)
    corners = flat.corners_of(garment)
    mine = garment.owner == pattern
    fit = {}
    fabric = reshape._uv(me, "Fabric")
    if fabric is not None:  # the print runs on over the fold, and is never mirrored
        at = np.nonzero(mine[corners])[0]
        fit = linalg.lstsq(np.column_stack([flats[corners[at]], np.ones(len(at))]), fabric[at], rcond=None)[0]
    count = len(me.vertices)
    start = flat._get(me.polygons, "loop_start", len(me.polygons))
    faces = np.unique(np.searchsorted(start, np.nonzero(mine[corners])[0], "right") - 1)
    fold = {int(v) for v in fold}
    old_uids = identity.read_uids(obj)
    co = np.empty(count * 3, np.float32)
    me.vertices.foreach_get("co", co)
    new_co = place(co.reshape(-1, 3).astype(np.float64))
    bm = bmesh.new()
    bm.from_mesh(me)
    uid = bm.verts.layers.int[identity.UID_ATTR]
    weld = bm.verts.layers.int.get("md_weld")
    sheet = bm.verts.layers.float_vector.get("md_layout")
    who = bm.faces.layers.int.get("md_pattern")
    uv = bm.loops.layers.uv[flat.layer_name(obj)]
    printed = bm.loops.layers.uv.get("Fabric")
    worn = bm.loops.layers.float_vector.get(reshape.WORN)
    top = max((v[weld] for v in bm.verts), default=0) + 1 if weld is not None else 0
    bm.faces.ensure_lookup_table()
    # Duplicate as Blender does it: copying point by point with an example crashes 4.0
    old = [bm.faces[int(f)] for f in faces]
    made = bmesh.ops.duplicate(bm, geom=old)
    copies = [made["face_map"][f] for f in old]
    first = identity.reserve(scene, count)
    image, moved = {v: v for v in fold}, set()
    for g, number_ in zip(copies, faces.tolist()):
        if who is not None:
            g[who] = number
        for k, y in enumerate(g.loops, int(start[number_])):
            place_ = int(corners[k])
            there = link(flats[place_])
            y[uv].uv = there / scale
            if printed is not None and len(fit):
                y[printed].uv = np.array([*there, 1.0]) @ fit
            if worn is not None:
                y[worn] = (*link(np.array(y[worn][:2])), 0.0)
            i = int(garment.place_of[place_])
            if i in moved:
                continue
            moved.add(i)
            v = y.vert
            v.co = new_co[i]
            v[uid] = first + i
            if sheet is not None:
                v[sheet] = (*there, v[sheet][2])
            if weld is not None:
                v[weld] = top + i
    bmesh.ops.reverse_faces(bm, faces=copies)
    if fold:
        by_uid = {v[uid]: v for v in bm.verts}
        bmesh.ops.weld_verts(bm, targetmap={by_uid[first + i]: by_uid[int(old_uids[i])] for i in fold if i in moved})
        del by_uid
    del old, copies, made
    bm.to_mesh(me)
    bm.free()
    me.update()
    index = identity.index_map(obj)
    image.update({i: index[first + i] for i in moved if i not in fold})
    obj["stitcher_split"] = True  # its points are no longer numbered as in the MD file
    if alone:
        names = list(obj.get("md_pattern_names", garment.names))
        names += [garment.names[k] for k in range(len(names), number)]
        base = garment.names[pattern].removesuffix(" (Mirrored)")
        obj["md_pattern_names"] = [*names, f"{base} (Mirrored)"]
        if "md_pattern_origins" in obj:
            obj["md_pattern_origins"] = [*obj["md_pattern_origins"], count]
            obj["md_pattern_indices"] = [*obj.get("md_pattern_indices", []), -1]
        if pattern in set(obj.get("md_hidden_patterns", [])):
            obj["md_hidden_patterns"] = [*obj["md_hidden_patterns"], number]
        if flat.PLACE in obj:
            places = garment.places.copy()
            obj[flat.PLACE] = [*places.reshape(-1).tolist(), *places[pattern].tolist()]
    identity.ensure_uids(scene, [obj])
    if obj.name in properties.tracked_names(scene.stitcher):
        detection.store_loops(scene, [obj])
        properties.refresh_object_caches(scene.stitcher, obj)
    flat.reread(obj.name)
    return image, number


# -- sewing on the other side -------------------------------------------------


def _owners(garment, vertices):
    """Patterns that all of these vertices are on."""
    out = None
    for v in vertices:
        if garment.places_first is None:
            mine = {int(garment.owner[np.searchsorted(garment.place_of, v)])}
        else:
            mine = set(garment.owner[garment.places_first[v]:garment.places_first[v + 1]].tolist())
        out = mine if out is None else out & mine
    return out or set()


def _places(garment, pattern, vertices):
    where = {int(v): i for i, v in zip(np.nonzero(garment.owner == pattern)[0].tolist(),
                                       garment.place_of[garment.owner == pattern].tolist())}
    return [where[v] for v in vertices if v in where]


def _along_border(garment, pattern, wanted):
    """The stretch of a pattern's border that lies along a line: vertices, or None."""
    flats = layout(garment)
    best = None
    for run in reshape.Outline(garment, pattern).runs:
        p, n = flats[run], len(run)
        i, j = (int(np.linalg.norm(p - wanted[k], axis=1).argmin()) for k in (0, -1))
        if i == j:
            continue
        for ids in (np.arange(i, i + (j - i) % n + 1) % n, np.arange(i, i - (i - j) % n - 1, -1) % n):
            a, b = _arc(p[ids]), _arc(wanted)
            if a[-1] <= 0:
                continue
            at = np.linspace(0, 1, 24)
            one = np.stack([np.interp(at * a[-1], a, p[ids][:, k]) for k in (0, 1)], 1)
            two = np.stack([np.interp(at * b[-1], b, wanted[:, k]) for k in (0, 1)], 1)
            off = float(np.linalg.norm(one - two, axis=1).max())
            if best is None or off < best[0]:
                best = off, garment.place_of[run[ids]].tolist()
    return best[1] if best and best[0] < 0.02 else None


def sew_images(context, obj, before, images, pairs, middle, fresh=()):
    """Give new cloth the sewing of what it mirrors. ``images`` has {vertex: image} per
    mirrored pattern, ``pairs`` the sewings as (side, side) of vertex runs, ``before``
    which patterns each run was on, ``fresh`` the patterns made just now. Returns (made, edges left without a partner)."""
    scene, props = context.scene, context.scene.stitcher
    garment = flat.sheet(scene)[obj.name]
    worn = world(obj, garment)
    uids = identity.read_uids(obj)
    border = {frozenset(e) for loop in detection.boundary_loops(obj)
              for e in zip(loop["verts"], loop["verts"][1:] + (loop["verts"][:1] if loop["closed"] else []))}
    taken = set()
    for pair in properties.pairs_of(scene, obj):
        for ref in (*pair.group_a, *pair.group_b):
            seg = properties.resolve_segment_ref(props, ref.segment_id)
            run = [v.vertex_index for v in seg.vertices] if seg else []
            taken.update(frozenset(e) for e in zip(run, run[1:]))
    mirrors, made, open_ = {}, 0, 0
    for sides, owners in zip(pairs, before):
        new = []
        for runs, on in zip(sides, owners):
            side = []
            for run, p in zip(runs, on):
                if p in images:
                    side.append([images[p][v] for v in run])
                    continue
                if p not in mirrors:
                    mirrors[p] = mirror_image(obj, garment, p, worn, middle)
                    if mirrors[p] is not None and mirrors[p].b in fresh:
                        mirrors[p] = None  # that is what is being sewn now, not its own other side
                link, places = mirrors[p], _places(garment, p, run)
                found = _along_border(garment, link.b, link(layout(garment)[places])) \
                    if link is not None and len(places) > 1 else None
                edges = {frozenset(e) for e in zip(found, found[1:])} if found else set()
                if not edges or edges & taken or not edges <= border:
                    side = None
                    break
                side.append(found)
            new.append(side)
        if any(s is None for s in new):
            open_ += 1
            continue
        ids = [[properties.add_segment(props, obj, run, uids).segment_id for run in side] for side in new]
        flips = [[False] * len(side) for side in ids]
        if stitching.create_pair(scene, *ids, flips=flips) is not None:
            made += 1
            taken.update(frozenset(e) for side in new for run in side for e in zip(run, run[1:]))
    detection.rebuild_segments(scene)
    return made, open_


def sewings(scene, obj, garment, patterns):
    """The sewing on some patterns: (sides, and per run the pattern it is on)."""
    index = identity.index_map(obj)
    pairs, before = [], []
    for pair in properties.pairs_of(scene, obj):
        sides = stitching.oriented_groups(scene.stitcher, pair)
        if sides is None:
            continue
        runs = [[[index.get(v.uid, -1) for v in run] for run in side] for side in sides]
        if any(v < 0 for side in runs for run in side for v in run):
            continue
        owners = [[_owners(garment, run) for run in side] for side in runs]
        if not all(o for side in owners for o in side):
            continue
        chosen = []
        for k, side in enumerate(owners):
            row = []
            for n, on in enumerate(side):
                if len(on) > 1:  # joined: both sides are the same points, and one piece is on each
                    order = sorted(on, key=lambda p: (p not in patterns, p))
                    row.append(order[0] if k == 0 else next((p for p in order[1:]), order[0]))
                else:
                    row.append(next(iter(on)))
            chosen.append(row)
        if any(p in patterns for row in chosen for p in row):
            pairs.append(runs)
            before.append(chosen)
    return pairs, before


# -- what the user asks for ---------------------------------------------------


@dataclass
class Result:
    pattern: int  # the pattern made or changed
    new: bool = False
    sewn: int = 0  # sewings copied
    open: int = 0  # and those that had nothing to go to
    moved: float = 0.0  # metres the outline moved most
    half: bool = False  # one pattern was mirrored onto itself
    there: str = ""  # a piece of about that size is worn in the same place already


def fold_at(obj, garment, outline, border, k):
    """The whole straight side that an edge is part of: (places, normal, far), the normal
    pointing away from the cloth. Refuses what cannot be a fold."""
    run, pts = outline.runs[border], outline.points[border]
    flats = layout(garment)
    name = garment.names[outline.pattern]
    edge = outline.edge(border, k)
    p = flats[edge]
    long = float(np.linalg.norm(p[-1] - p[0]))
    if long < 0.005:
        raise Refused("That edge is too short to unfold at")

    def off(points, a, b):
        along = (b - a) / max(np.linalg.norm(b - a), 1e-12)
        return np.abs((points - a) @ np.array([-along[1], along[0]]))

    bend = float(off(p, p[0], p[-1]).max())
    if bend > max(STRAIGHT, 0.008 * long):
        raise Refused(f"This edge bends by {bend * 100:.1f} cm, so its mirror image would not meet it. Only a straight "
                      "edge can be unfolded: take its points away with Delete, or pick another")
    n = len(pts)
    first, last = k, (k + 1) % n
    for _ in range(n - 2):  # further edges on the same line
        grown = False
        for a, b in (((first - 1) % n, last), (first, (last + 1) % n)):
            if a == b:
                continue
            i, j = pts[a], pts[b]
            ids = run[np.arange(i, j + 1 if j > i else j + len(run) + 1) % len(run)]
            q = flats[ids]
            if off(q, q[0], q[-1]).max() < 0.0015 and _arc(q)[-1] < 1.001 * np.linalg.norm(q[-1] - q[0]):
                first, last, edge, grown = a, b, ids, True
        if not grown:
            break
    p = flats[edge]
    along = (p[-1] - p[0]) / np.linalg.norm(p[-1] - p[0])
    normal = np.array([-along[1], along[0]])
    mine = flats[garment.owner == outline.pattern]
    side = (mine - p[0]) @ normal
    if abs(side.min()) < abs(side.max()):
        normal, side = -normal, -side
    if side.max() > max(0.004, 1.5 * bend):
        raise Refused(f"{name} reaches {side.max() * 100:.1f} cm past that edge, so the two halves would overlap")
    border_edges = {frozenset(e) for loop in detection.boundary_loops(obj)
                    for e in zip(loop["verts"], loop["verts"][1:] + (loop["verts"][:1] if loop["closed"] else []))}
    v = garment.place_of[edge].tolist()
    if any(frozenset(e) not in border_edges for e in zip(v, v[1:])):
        raise Refused("That edge is joined to another piece already, so there is nothing to unfold")
    return edge, normal, -float(p.mean(0) @ normal)


def _sewn_edges(scene, obj):
    out = set()
    for pair in properties.pairs_of(scene, obj):
        for ref in (*pair.group_a, *pair.group_b):
            seg = properties.resolve_segment_ref(scene.stitcher, ref.segment_id)
            run = [v.vertex_index for v in seg.vertices] if seg else []
            out.update(frozenset(e) for e in zip(run, run[1:]))
    return out


def unfold(context, obj, garment, outline, border, k, link=True, sew=True):
    """Mirror a pattern over one of its straight edges, into one piece twice the size."""
    scene, pattern = context.scene, outline.pattern
    if pattern in {j.a for j in links_of(obj) if j.a == j.b}:
        raise Refused(f"{garment.names[pattern]} is unfolded already: its halves are linked")
    edge, normal, far = fold_at(obj, garment, outline, border, k)
    v = garment.place_of[edge].tolist()
    if _sewn_edges(scene, obj) & {frozenset(e) for e in zip(v, v[1:])}:
        raise Refused("That edge is sewn to another piece. Delete that sewing first, with Edit Sewing")
    # The fold must be on the line exactly, or its points would come apart on the sheet
    over_ = layout(garment)[edge] @ normal + far
    if np.abs(over_).max() > 1e-7:
        new = garment.local.copy()
        new[edge] -= over_[:, None] * normal
        recut(obj, garment, new)
        garment = flat.sheet(scene)[obj.name]
        flats = layout(garment)[edge]
        far = -float((flats @ normal).mean())
    way = over(pattern, normal, far)
    worn = world(obj, garment)
    middle = middle_of(worn)
    seams = sewings(scene, obj, garment, {pattern}) if sew else ([], [])

    line, flats = worn[edge], layout(garment)
    if np.abs(line[:, 0] - middle).max() < 0.05:
        there, across = np.array([line[:, 0].mean(), 0, 0]), np.array([1.0, 0, 0])
    else:  # not worn in the middle: go on the way the cloth runs out over the edge
        there = line.mean(0)
        along = line[-1] - line[0]
        along /= max(np.linalg.norm(along), 1e-12)
        near = np.nonzero(garment.owner == pattern)[0]
        depth = -(flats[near] @ normal + far)
        near = near[(depth > 0.002) & (depth < max(0.03, float(np.percentile(depth, 5))))]
        across = there - worn[near].mean(0) if len(near) else np.cross(along, (0, 0, 1))
        across -= along * (across @ along)
        across /= max(np.linalg.norm(across), 1e-12)
    # Where the edge itself is not quite in that plane, the cloth next to it gives way
    slack = 2 * ((line - there) @ across)[:, None] * across
    m = np.array(obj.matrix_world)
    inner = linalg.inv(m)
    at = np.zeros((len(obj.data.vertices), 2))
    mine = np.nonzero(garment.owner == pattern)[0]
    at[garment.place_of[mine]] = flats[mine]
    ours = np.unique(garment.place_of[mine])

    def place(co):
        p = co @ m[:3, :3].T + m[:3, 3]
        q = p - 2 * ((p - there) @ across)[:, None] * across
        for part in np.array_split(ours, max(1, len(ours) // 2000)):
            d = np.linalg.norm(at[part][:, None] - flats[edge][None], axis=2)
            k_ = d.argmin(1)
            q[part] += slack[k_] * np.exp(-d[np.arange(len(part)), k_] / 0.05)[:, None]
        return q @ inner[:3, :3].T + inner[:3, 3]

    images, _number = grow(scene, obj, garment, pattern, way, place, v)
    result = Result(pattern, half=True)
    if link:
        add_link(obj, way)
    if seams[0]:
        result.sewn, result.open = sew_images(context, obj, seams[1], {pattern: images}, seams[0], middle)
    return result


def symmetrize(context, obj, garment, pattern, side=None, link=True, sew=True, limit=0.12):
    """Make both halves of a pattern alike, or the piece on the other side of the body like
    this one. Without such a piece, make it. ``side`` is a place on the sheet, in metres,
    in the half that stays; without one it is the half on the left."""
    scene, name = context.scene, garment.names[pattern]
    worn = world(obj, garment)
    middle = middle_of(worn)
    known = [k for k in links_of(obj) if pattern in (k.a, k.b) and linalg.det(k.turn) < 0]
    x = worn[garment.owner == pattern, 0] - middle
    across = x.min() < -0.02 and x.max() > 0.02 and abs(x.mean()) < 0.3 * (x.max() - x.min())
    itself = [k for k in known if k.a == k.b]
    if across or itself:
        if itself:
            normal = normal_of(itself[0].turn)
            far = -float(itself[0].shift @ normal) / 2
        else:
            normal, far, _error = middle_line(garment, pattern, worn, middle)
        point = np.array(side) if side is not None else garment.centre[pattern] - (0.01, 0)
        keep = 1 if point @ normal + far > 0 else -1
        wanted = both_halves(garment, pattern, normal, far, keep)
        new, moved = conform(garment, pattern, wanted)
        if moved > limit * float(np.linalg.norm(garment.high[pattern] - garment.low[pattern])) * 2:
            raise Refused(f"The halves of {name} are {moved * 100:.0f} cm apart in places: they are not mirror images")
        changed = recut(obj, garment, new)
        if link:
            add_link(obj, over(pattern, normal, far))
        return Result(pattern, moved=moved if changed else 0.0, half=True)
    pairs = [k if k.a == pattern else k.back() for k in known]
    found = (pairs[0], 0.0) if pairs else counterpart(garment, pattern, worn, middle)
    if found:
        way = found[0]
        wanted = way(layout(garment)[_outer(garment, pattern)])[::-1]
        new, moved = conform(garment, way.b, wanted)
        changed = recut(obj, garment, new)
        if link:
            add_link(obj, way)
        return Result(way.b, moved=moved if changed else 0.0)
    seams = sewings(scene, obj, garment, {pattern}) if sew else ([], [])
    way = Link(pattern, len(garment.names), np.diag([-1.0, 1.0]), _free_spot(garment, pattern))
    m = np.array(obj.matrix_world)
    inner = linalg.inv(m)

    def place(co):
        p = co @ m[:3, :3].T + m[:3, 3]
        p[:, 0] = 2 * middle - p[:, 0]
        return p @ inner[:3, :3].T + inner[:3, 3]

    # Something may be worn there that is not cut like this one: worth a word
    count = garment.count
    many = np.maximum(np.bincount(garment.owner, minlength=count), 1)
    centre = np.stack([np.bincount(garment.owner, worn[:, k], count) for k in range(3)], 1) / many[:, None]
    size = np.linalg.norm(garment.high - garment.low, axis=1)
    far = np.linalg.norm(centre - (centre[pattern] * (-1, 1, 1) + (2 * middle, 0, 0)), axis=1)
    close = garment.used & (far < 0.1 * size[pattern]) & (np.abs(size / size[pattern] - 1) < 0.25)
    close[pattern] = False
    images, number = grow(scene, obj, garment, pattern, way, place)
    result = Result(number, new=True, there=garment.names[int(np.where(close, far, np.inf).argmin())] if close.any() else "")
    if link:
        add_link(obj, way)
    if seams[0]:
        result.sewn, result.open = sew_images(context, obj, seams[1], {pattern: images}, seams[0], middle, {number})
    return result


def normal_of(turn):
    """The normal of the line a mirroring is over."""
    n = np.array([1 - turn[0, 0], -turn[1, 0]])
    if np.linalg.norm(n) < 1e-6:
        n = np.array([-turn[0, 1], 1 - turn[1, 1]])
    return n / np.linalg.norm(n)
