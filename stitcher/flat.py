"""The garment laid flat: where every point sits on its 2D pattern.

The 2D pattern window shows patterns in its own units: the whole sheet fits
between 0 and 1, like a UV map. Each pattern keeps local coordinates in
metres plus a placement (moved and turned), so rearranging the sheet never
changes the mesh, its UVs or its fabric.
"""

import math
import time

import bpy
import numpy as np

PLACE = "stitcher_pattern_places"  # per pattern: x, y in metres, angle
STAMP = "stitcher_cut"  # another number after every change of shape
PATTERN = "Pattern"  # UV map with the flat shape of patterns drawn in Blender, metres
GAP = 0.1  # between garments on the sheet, metres


class Spot(tuple):
    """A world point that also knows its place on the 2D sheet, if any."""

    flat = None


class Line(list):
    """World points along a line, with their places on the sheet, if any."""

    flat = None

    def back(self):
        line = Line(self[::-1])
        line.flat = self.flat[::-1] if self.flat is not None else None
        return line


def is_garment(obj):
    """MD garments, and any mesh with UVs that is being sewn."""
    if obj is None or obj.type != "MESH" or "stitcher_source" in obj or not len(obj.data.polygons):
        return False
    if "md_pattern" in obj.data.attributes:
        return True
    props = getattr(bpy.context.scene, "stitcher", None)
    return bool(
        props and len(obj.data.uv_layers)
        and any(b.object_name == obj.name for b in props.object_boundaries)
    )


def layer_name(obj):
    """The UV map that holds the flat pattern."""
    me = obj.data
    if "md_pattern" in me.attributes:
        return "UVMap"
    return PATTERN if PATTERN in me.uv_layers else me.uv_layers.active.name


def corners_of(garment):
    """Place index of every mesh corner."""
    return garment.corners


def _get(collection, name, count, width=1, kind=np.int32):
    out = np.empty(count * width, kind)
    collection.foreach_get(name, out)
    return out.reshape(-1, width) if width > 1 else out


def _as_big(me, uv, corner, tris):
    """What makes a UV map as big as the cloth itself."""
    co = _get(me.vertices, "co", len(me.vertices), 3, np.float32)
    a, b, c = (co[corner[tris[:, k]]] for k in range(3))
    world = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    u, v = uv[tris[:, 1]] - uv[tris[:, 0]], uv[tris[:, 2]] - uv[tris[:, 0]]
    on_uv = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    return math.sqrt(world / on_uv) if on_uv > 0 else 1.0


def scale_of(obj):
    """Metres per unit of the flat pattern's UV map. Worked out once if it is missing."""
    if "md_layout_scale" not in obj:
        me = obj.data
        name = layer_name(obj)
        if name == PATTERN:
            obj["md_layout_scale"] = 1.0
        else:
            uv = _get(me.uv_layers[name].data, "uv", len(me.loops), 2, np.float32).astype(np.float64)
            me.calc_loop_triangles()
            obj["md_layout_scale"] = float(_as_big(
                me, uv, _get(me.loops, "vertex_index", len(me.loops)),
                _get(me.loop_triangles, "loops", len(me.loop_triangles), 3)))
    return obj["md_layout_scale"]


class FlatGarment:
    def __init__(self, obj):
        from .operators.retopo_prep import weld_ids

        me = obj.data
        self.name = obj.name
        nl, nv = len(me.loops), len(me.vertices)
        corner = _get(me.loops, "vertex_index", nl).astype(np.int64)
        total = _get(me.polygons, "loop_total", len(me.polygons))
        md = "md_pattern" in me.attributes
        layer = me.uv_layers[layer_name(obj)]
        uv = _get(layer.data, "uv", nl, 2, np.float32).astype(np.float64)
        me.calc_loop_triangles()
        tris = _get(me.loop_triangles, "loops", len(me.loop_triangles), 3)
        if md:
            face = _get(me.attributes["md_pattern"].data, "value", len(me.polygons))
        else:  # pieces are whatever hangs together
            ends = _get(me.edges, "vertices", len(me.edges), 2)
            piece = weld_ids(nv, [(ends[:, 0], ends[:, 1])])
            first = np.cumsum(total) - total
            face = np.unique(piece[corner[first]], return_inverse=True)[1]
        pattern = np.repeat(face, total)
        uv *= obj["md_layout_scale"] if "md_layout_scale" in obj else _as_big(me, uv, corner, tris)

        # A joined vertex has one place on each of its patterns
        first = np.zeros(nv, np.int64)
        first[corner[::-1]] = np.arange(nl)[::-1]
        lead = first[corner]
        if (pattern[lead] == pattern).all() and np.abs(uv[lead] - uv).max() < 1e-6:
            self.place_of, corner_place = corner[first], corner
            self.places_first = None  # vertex index and place are the same
            local, owner = uv[first], pattern[first]
        else:
            key = np.column_stack([corner, pattern, np.round(uv * 1e5).astype(np.int64)]).astype(np.int64)
            _, at, corner_place = np.unique(key, axis=0, return_index=True, return_inverse=True)
            corner_place = corner_place.reshape(-1)
            self.place_of = corner[at]  # sorted by vertex
            self.places_first = np.searchsorted(self.place_of, np.arange(nv + 1))
            local, owner = uv[at], pattern[at]
        self.count = int(face.max()) + 1
        low = np.full((self.count, 2), np.inf)
        high = np.full((self.count, 2), -np.inf)
        np.minimum.at(low, pattern, uv)
        np.maximum.at(high, pattern, uv)
        self.used = np.isfinite(low[:, 0])
        low[~self.used] = high[~self.used] = 0
        self.low, self.high = low, high
        self.centre = (low + high) / 2
        self.local = local - self.centre[owner]
        self.owner = owner
        self.corners = np.asarray(corner_place, np.int64)
        self.tris = corner_place[tris]
        self.tri_corner = tris
        self.tri_owner = face[_get(me.loop_triangles, "polygon_index", len(tris))]
        names = list(obj.get("md_pattern_names", []))
        self.names = [names[i] if i < len(names) else f"Piece {i + 1}" for i in range(self.count)]
        self.hidden = set(obj.get("md_hidden_patterns", []))  # invisible helper cloth
        self.offset = np.zeros(2)
        self.unit = 1.0
        self.shape = np.zeros(self.count, np.int64)  # goes up when a pattern is reshaped
        self.print = None  # fabric places per corner, while a pattern is being reshaped
        self.marks = None  # points added and taken away by hand; reshape.py reads them
        self.read_places(obj)

    # -- placement -------------------------------------------------------

    def read_places(self, obj):
        stored = obj.get(PLACE)
        places = np.zeros((self.count, 3))
        if stored is not None and len(stored) == self.count * 3:
            places = np.array(stored, dtype=np.float64).reshape(-1, 3)
        self.places = places

    def write_places(self, obj):
        obj[PLACE] = self.places.reshape(-1).tolist()

    def matrices(self):
        """Per pattern: 2x2 turn and shift taking local metres to the sheet."""
        c, s = np.cos(self.places[:, 2]), np.sin(self.places[:, 2])
        turn = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2) / self.unit
        shift = (self.centre + self.places[:, :2] + self.offset) / self.unit
        return turn, shift

    def on_sheet(self, places):
        """Sheet coordinates of place indices."""
        turn, shift = self.matrices()
        owner = self.owner[places]
        return np.einsum("nij,nj->ni", turn[owner], self.local[places]) + shift[owner]

    # -- reshaping -------------------------------------------------------

    def recut(self, patterns, fabric):
        """``local`` has changed for these patterns."""
        self.shape[patterns] += 1
        self.print = fabric
        touch()

    def settle(self, obj, patterns):
        """After an edit: measure the patterns again, without moving them."""
        for p in patterns:
            mine = self.owner == p
            low, high = self.local[mine].min(0), self.local[mine].max(0)
            shift = (low + high) / 2
            self.low[p], self.high[p] = low + self.centre[p], high + self.centre[p]
            # The placement turns about the centre, which moves
            c, s = math.cos(self.places[p, 2]), math.sin(self.places[p, 2])
            self.places[p, :2] += np.array([c * shift[0] - s * shift[1], s * shift[0] + c * shift[1]]) - shift
            self.centre[p] += shift
            self.local[mine] -= shift
            self.shape[p] += 1
        self.print = None
        if PLACE in obj or np.abs(self.places).max() > 1e-9:
            self.write_places(obj)
        touch()

    # -- lookups ---------------------------------------------------------

    def run(self, vertices):
        """Place indices along a run of mesh vertices, all on one pattern.

        -1 where a vertex is not on it."""
        vertices = np.asarray(vertices, dtype=np.int64)
        if self.places_first is None:
            return np.where(vertices >= 0, vertices, -1)
        options = [
            range(self.places_first[v], self.places_first[v + 1]) if v >= 0 else () for v in vertices.tolist()
        ]
        votes = {}
        for places in options:
            for p in {int(self.owner[k]) for k in places}:
                votes[p] = votes.get(p, 0) + 1
        if not votes:
            return np.full(len(vertices), -1)
        best = max(votes, key=votes.get)
        out, last = [], None
        for places in options:
            mine = [k for k in places if self.owner[k] == best]
            if not mine:
                out.append(-1)
                continue
            if last is not None and len(mine) > 1:  # both sides of a dart
                mine.sort(key=lambda k: float(np.abs(self.local[k] - self.local[last]).sum()))
            last = mine[0]
            out.append(last)
        return np.array(out)

    def runs(self, vertices):
        """Every place a run of vertices has: a joined seam lies on two patterns,
        or twice on one."""
        if self.places_first is None:
            return [self.run(vertices)]
        options = [list(range(self.places_first[v], self.places_first[v + 1])) for v in vertices if v >= 0]
        found = {}
        for start in options[0] if options else ():
            run, missed = [start], 0
            for places in options[1:]:
                mine = [k for k in places if self.owner[k] == self.owner[start]]
                if not mine:
                    missed += 1
                    continue
                run.append(min(mine, key=lambda k: float(np.abs(self.local[k] - self.local[run[-1]]).sum())))
            if len(run) > 1 and missed <= 0.1 * len(options):
                found[tuple(run)] = np.array(run)
        return list(found.values())

    def line(self, vertices):
        """Sheet points (n, 3) along mesh vertices. NaN where there are none."""
        places = self.run(vertices)
        out = np.zeros((len(places), 3))
        good = places >= 0
        out[good, :2] = self.on_sheet(places[good])
        out[~good] = np.nan
        return out

    def outline_edges(self):
        """Border edges of the patterns, as place index pairs."""
        n = len(self.owner)
        e = np.concatenate([self.tris[:, [0, 1]], self.tris[:, [1, 2]], self.tris[:, [2, 0]]]).astype(np.int64)
        e.sort(axis=1)
        _, first, times = np.unique(e[:, 0] * n + e[:, 1], return_index=True, return_counts=True)
        return e[first[times == 1]]

    def at(self, point):
        """The pattern under a sheet point, or None."""
        turn, shift = self.matrices()
        for p in sorted(np.nonzero(self.used)[0].tolist(), key=lambda p: (p in self.hidden, -p)):
            local = (np.asarray(point) - shift[p]) @ turn[p] * self.unit ** 2  # a turn, scaled
            half = (self.high[p] - self.low[p]) / 2
            if (np.abs(local) > half + 1e-9).any():
                continue
            t = self.tris[self.tri_owner == p]
            a, b, c = (self.local[t[:, k]] for k in range(3))

            def side(u, v):
                return (v[:, 0] - u[:, 0]) * (local[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (local[0] - u[:, 0])

            s1, s2, s3 = side(a, b), side(b, c), side(c, a)
            if (((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))).any():
                return p
        return None


# ---------------------------------------------------------------------------
# The sheet: every garment on screen
# ---------------------------------------------------------------------------

_garments = {}  # object name -> (key, FlatGarment)
_arranged = {"version": 0}
selected = set()  # {(object name, pattern)}


def version():
    """Changes whenever something moves on the sheet, or the selection does."""
    return _arranged["version"]


def touch():
    from . import drawing

    _arranged["version"] += 1
    drawing.redraw()


def _key(obj):
    """Changes when the mesh is another one, or was reshaped by someone else."""
    me = obj.data
    return me.as_pointer(), len(me.vertices), len(me.polygons), len(me.edges), obj.get(STAMP, 0)


def stamp(obj, garment):
    """The garment on the sheet was reshaped and written to its mesh."""
    obj[STAMP] = time.time_ns() % 1_000_000_007
    _garments[obj.name] = (_key(obj), garment)


def _still_there(garments):
    selected.intersection_update({(n, p) for n, g in garments.items() for p in np.nonzero(g.used)[0].tolist()})


def sheet(scene=None):
    """{object name: FlatGarment} for the garments on screen, laid side by side."""
    scene = scene or bpy.context.scene
    layer = bpy.context.view_layer
    out, changed = {}, False
    for obj in scene.objects:
        if not is_garment(obj) or not obj.visible_get(view_layer=layer) or obj.mode != "OBJECT":
            continue
        key = _key(obj)
        kept = _garments.get(obj.name)
        if kept is None or kept[0] != key:
            kept = (key, FlatGarment(obj))
            changed = True
        out[obj.name] = kept[1]
        _garments[obj.name] = kept
    if set(out) != _arranged.get("names"):
        _arranged["names"] = set(out)
        changed = True
    known = _arranged.get("laid", {})
    if changed and out and set(out) == set(known):  # reread: everything stays where it was
        for name, g in out.items():
            g.offset, g.unit = known[name]
        changed = False
        _arranged["version"] += 1
        _still_there(out)
    if changed:
        x, top = 0.0, 0.0
        for g in out.values():
            low, high = g.low[g.used].min(0), g.high[g.used].max(0)
            g.offset = np.array([x, 0.0]) - low
            x += high[0] - low[0] + GAP
            top = max(top, high[1] - low[1])
        unit = max(x - GAP, top, 1e-6)
        for g in out.values():
            g.unit = unit
        _arranged["laid"] = {name: (g.offset, unit) for name, g in out.items()}
        _arranged["version"] += 1
    if changed or len(_garments) > len(out):
        for name in [n for n in _garments if scene.objects.get(n) is None]:
            del _garments[name]
        _still_there(out)
    return out


def reread(name):
    """A garment's flat shape was replaced."""
    _garments.pop(name, None)
    _arranged["laid"] = {}
    touch()


def reread_in_place(obj):
    """A garment has other patterns now. The rest of the sheet stays where it is."""
    laid = dict(_arranged.get("laid") or {})
    unit = next((u for _o, u in laid.values()), 1.0)
    laid.setdefault(obj.name, (np.zeros(2), unit))
    _garments.pop(obj.name, None)
    names = {o.name for o in bpy.context.scene.objects
             if is_garment(o) and o.visible_get(view_layer=bpy.context.view_layer)}
    if names <= set(laid):
        _arranged["laid"], _arranged["names"] = {n: laid[n] for n in names}, None
    touch()


def frame():
    """Metres per unit of the sheet. An empty sheet is a metre wide."""
    laid = _arranged.get("laid") or {}
    return next((u for _o, u in laid.values()), 1.0)


def forget():
    """After undo or loading a file, read everything again."""
    _garments.clear()
    if _arranged.get("file") != bpy.data.filepath:
        _arranged["file"], _arranged["laid"] = bpy.data.filepath, {}
    _arranged["names"] = None
    _arranged["version"] += 1


def garment_of(name):
    return sheet().get(name)


def line_of(name, vertices, world):
    """A ``Line`` through world points, with its place on the sheet."""
    line = Line(world)
    garment = garment_of(name) if windows() else None
    if garment is not None:
        line.flat = garment.line(vertices)
    return line


# ---------------------------------------------------------------------------
# The window
# ---------------------------------------------------------------------------


def is_window(area):
    """Is this area showing the patterns?"""
    props = getattr(bpy.context.scene, "stitcher", None)
    return (
        area is not None and area.type == "IMAGE_EDITOR" and props is not None
        and props.show_patterns and area.spaces.active.mode == "UV"
    )


def windows():
    wm = bpy.context.window_manager
    return [a for w in (wm.windows if wm else ()) for a in w.screen.areas if is_window(a)]


class FlatView:
    """Stands in for a 3D view's region data, for the 2D sheet."""

    flat = True

    def __init__(self, region):
        view = region.view2d
        x0, y0 = view.region_to_view(0, 0)
        x1, y1 = view.region_to_view(region.width, region.height)
        w, h = max(x1 - x0, 1e-12), max(y1 - y0, 1e-12)
        self.perspective_matrix = np.array([
            [2 / w, 0, 0, -2 * x0 / w - 1], [0, 2 / h, 0, -2 * y0 / h - 1], [0, 0, 1, 0], [0, 0, 0, 1],
        ])
