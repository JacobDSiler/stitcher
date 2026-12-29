"""Layer clearance: stop stacked garments (shirt < vest < coat) from poking through
each other after retopo, without changing the shape of any layer except where it
has to give way.

How it keeps the shape:
  * The layer order is measured from the geometry (which garment sits outside the
    other), and only the OUTER garment of a pair is ever moved, outwards. The
    garment closest to the body never moves, so the silhouette next to the body is
    untouched.
  * A vertex only moves by what it needs to clear the inner layer (plus the gap).
  * That push is spread over the neighbouring vertices with a smooth falloff
    (dilate, then blur, never below the needed amount) so the surface bulges
    gently instead of dimpling.
  * The bake still comes from the original MD source, so the normal map restores
    the fine surface detail on the displaced mesh.
"""

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, IntProperty
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .. import finish, linalg, sides
from ..reg import safe_register_classes, safe_unregister_classes


# ---------------------------------------------------------------------------
# mesh helpers
# ---------------------------------------------------------------------------


class _G:
    """Working copy of one garment in world space."""

    def __init__(self, ob):
        self.ob = ob
        me = ob.data
        n = len(me.vertices)
        co = np.empty(n * 3, np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        M = np.array(ob.matrix_world)
        self.M = M
        self.Minv = linalg.inv(M)
        self.co = co @ M[:3, :3].T + M[:3, 3]
        e = np.empty(len(me.edges) * 2, np.int32)
        me.edges.foreach_get("vertices", e)
        self.edges = e.reshape(-1, 2)
        a = np.concatenate([self.edges[:, 0], self.edges[:, 1]])
        b = np.concatenate([self.edges[:, 1], self.edges[:, 0]])
        self.nb_a, self.nb_b = a, b
        self.deg = np.maximum(np.bincount(a, minlength=n), 1).astype(np.float64)
        me.calc_loop_triangles()
        t = np.empty(len(me.loop_triangles) * 3, np.int32)
        me.loop_triangles.foreach_get("vertices", t)
        self.tris = self._outwards(me, t.reshape(-1, 3))
        self.bvh = None

    def _outwards(self, me, tris):
        """Triangles that all face away from the body. The garment's own faces need not:
        a lapel facing is sewn on turned over."""
        if not len(tris):
            return tris
        count = len(me.polygons)

        def get(items, name, size):
            out = np.empty(size, np.int32)
            items.foreach_get(name, out)
            return out

        face = get(me.loop_triangles, "polygon_index", len(tris))
        pattern = sides.patterns_of(me) if "md_pattern" in me.attributes else np.zeros(count, np.int32)
        area = np.empty(count, np.float32)
        me.polygons.foreach_get("area", area)
        back = finish.turned_over(
            get(me.loops, "vertex_index", len(me.loops)).astype(np.int64), get(me.polygons, "loop_start", count),
            get(me.polygons, "loop_total", count), np.maximum(pattern, 0), area)
        tris = np.where(back[face][:, None], tris[:, ::-1], tris)
        p = self.co[tris]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        away = p.mean(1) - (self.co.min(0) + self.co.max(0)) / 2
        away[:, 2] = 0
        away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
        if float((normal * away).sum()) < -0.02 * float(np.linalg.norm(normal, axis=1).sum()):
            tris = tris[:, ::-1]
        return tris

    def build_bvh(self):
        self.bvh = BVHTree.FromPolygons([tuple(v) for v in self.co.tolist()],
                                        [tuple(t) for t in self.tris.tolist()])

    def vertex_normals(self):
        v0, v1, v2 = (self.co[self.tris[:, i]] for i in range(3))
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(self.co)
        for i in range(3):
            np.add.at(vn, self.tris[:, i], fn)
        ln = np.linalg.norm(vn, axis=1, keepdims=True)
        return vn / np.maximum(ln, 1e-12)

    def blur(self, x):
        s = np.zeros_like(x)
        np.add.at(s, self.nb_a, x[self.nb_b])
        d = self.deg if x.ndim == 1 else self.deg[:, None]
        return s / d

    def dilate(self, x):
        out = x.copy()
        np.maximum.at(out, self.nb_a, x[self.nb_b])
        return out

    def write_back(self):
        loc = (self.co - self.M[:3, 3]) @ self.Minv[:3, :3].T
        me = self.ob.data
        me.vertices.foreach_set("co", loc.astype(np.float32).reshape(-1))
        me.update()


# ---------------------------------------------------------------------------
# layer order
# ---------------------------------------------------------------------------


def _outside_fraction(a, b, near, samples=1500):
    """Fraction of a's vertices (that are close to b) lying on b's outer side."""
    idx = np.arange(len(a.co))
    if len(idx) > samples:
        idx = idx[:: len(idx) // samples]
    out = cnt = 0
    for i in idx:
        v = Vector(a.co[i])
        loc, nrm, _f, dist = b.bvh.find_nearest(v, near)
        if loc is None:
            continue
        cnt += 1
        if (v - loc).dot(nrm) > 0.0:
            out += 1
    return (out / cnt if cnt >= 15 else None), cnt


def layer_order(gs, near):
    """Returns inner[a] = indices of the garments that sit INSIDE garment a."""
    n = len(gs)
    inner = {i: [] for i in range(n)}
    for i in range(n):
        for j in range(i + 1, n):
            fi, _ = _outside_fraction(gs[i], gs[j], near)
            fj, _ = _outside_fraction(gs[j], gs[i], near)
            if fi is None or fj is None:
                continue
            if fi - fj > 0.15:
                inner[i].append(j)          # i is outside j
            elif fj - fi > 0.15:
                inner[j].append(i)
    return inner


# ---------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------


def _needs(g, inners, gap, reach):
    """How far each vertex of the OUTER garment g must move outwards (along its own
    normal) so that every inner garment sits at least *gap* below it.

    Only places where one layer really lies OVER another count: everything is
    tested with rays along the surface normals, so a sleeve passing through an
    armhole, or a shirt seen through an open front, is left alone.

    1. each vertex of g: ray inwards hits the inner layer closer than *gap*, or ray
       outwards hits it from behind (g has sunk below the inner layer);
    2. each vertex of an inner layer: ray outwards hits a face of g closer than
       *gap*, or ray inwards hits g from the front (the inner layer pokes out).
       The hit face's corners take the push, so large triangles are covered too."""
    n = len(g.co)
    vn = g.vertex_normals()
    need = np.zeros(n)
    eps = 1e-5
    for h in inners:
        gh = getattr(h, "gap", gap)
        for i in range(n):
            v = Vector(g.co[i])
            d = Vector(vn[i])
            loc, nrm, _f, dist = h.bvh.ray_cast(v, -d, reach)
            if loc is not None and nrm.dot(d) > 0.0 and gh - dist > need[i]:
                need[i] = gh - dist                      # above h, too close
            loc, nrm, _f, dist = h.bvh.ray_cast(v + d * eps, d, reach)
            if loc is not None and nrm.dot(d) > 0.0 and dist + gh > need[i]:
                need[i] = dist + gh                      # sunk below h
        hn = h.vn
        for k in range(len(h.co)):
            pv = Vector(h.co[k])
            d = Vector(hn[k])
            loc, nrm, fi, dist = g.bvh.ray_cast(pv + d * eps, d, reach)
            if loc is not None and nrm.dot(d) > 0.0:
                r = gh - dist                            # g is above p, too close
            else:
                loc, nrm, fi, dist = g.bvh.ray_cast(pv - d * eps, -d, reach)
                if loc is not None and nrm.dot(d) > 0.0:
                    r = dist + gh                        # p pokes out through g
                else:
                    continue
            if r > 0.0:
                for q in g.tris[fi]:
                    if r > need[q]:
                        need[q] = r
    return need, vn


def _findings_proxy(obs):
    """One temporary mesh object holding the world-space geometry of the findings."""
    import bmesh
    bm = bmesh.new()
    for o in obs:
        tmp = bmesh.new()
        tmp.from_mesh(o.data)
        bmesh.ops.transform(tmp, matrix=o.matrix_world, verts=tmp.verts)
        t = bpy.data.meshes.new("_p")
        tmp.to_mesh(t)
        tmp.free()
        bm.from_mesh(t)
        bpy.data.meshes.remove(t)
    me = bpy.data.meshes.new("_stitcher_btn_proxy")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("_stitcher_btn_proxy", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def separate_layers(objs, gap_mm, max_push_mm=25.0, passes=8, smooth=6, unit=0.001, log=None,
                    findings=None, finding_gap_mm=1.0):
    """Push the outer garments out until they clear the inner ones by *gap_mm*.
    Returns a list of per-garment report dicts."""
    gap = gap_mm * unit
    max_push = max_push_mm * unit
    search = max_push + gap * 2
    gs = [_G(o) for o in objs]
    for g in gs:
        g.build_bvh()
    inner = layer_order(gs, near=max(search, 0.03))
    # inner-most first, so each layer clears an already settled neighbour
    order = sorted(range(len(gs)), key=lambda i: len(inner[i]))
    # buttons and other findings count as extra inner geometry for every garment that
    # sits OUTSIDE the garment they are sewn on, so a coat clears the vest buttons
    proxies = {}
    if findings:
        owners = {}
        for f in findings:
            owners.setdefault(f.get("stitcher_garment", ""), []).append(f)
        for gi, g in enumerate(gs):
            fl = owners.get(g.ob.name)
            if fl:
                px = _G(_findings_proxy(fl))
                px.gap = finding_gap_mm * unit
                px.build_bvh()
                proxies[gi] = px
    reports = []
    for i in order:
        g = gs[i]
        inn = [gs[j] for j in inner[i]] + [proxies[j] for j in inner[i] if j in proxies]
        rep = {"name": g.ob.name, "inner": [gs[j].ob.name for j in inner[i]],
               "before": 0, "after": 0, "max_mm": 0.0, "capped": 0, "moved": 0}
        if not inn:
            reports.append(rep)
            continue
        total = np.zeros(len(g.co))
        for p in range(passes):
            for h in inn:
                h.vn = h.vertex_normals()
            need, vn = _needs(g, inn, gap, search)
            bad = need > 1e-6
            if p == 0:
                rep["before"] = int(bad.sum())
            if not bad.any():
                break
            capped = need > max_push
            need = np.minimum(need, max_push)
            # spread: dilate one ring, blur, never go below what is needed
            d = g.dilate(need)
            for _ in range(smooth):
                d = 0.5 * d + 0.5 * g.blur(d)
            d = np.maximum(d, need)
            # push outwards along the garment's own (smoothed) normals
            dirs = vn
            for _ in range(2):
                dirs = 0.5 * dirs + 0.5 * g.blur(dirs)
            ln = np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs = dirs / np.maximum(ln, 1e-12)
            step = np.minimum(d, max_push - total)
            step = np.maximum(step, 0.0)
            g.co = g.co + dirs * step[:, None]
            total += step
            rep["capped"] = max(rep["capped"], int(capped.sum()))
            g.build_bvh()
        for h in inn:
            h.vn = h.vertex_normals()
        need, _ = _needs(g, inn, gap, search)
        rep["after"] = int((need > 1e-6).sum())
        rep["max_mm"] = float(total.max() / unit) if len(total) else 0.0
        rep["moved"] = int((total > 1e-6).sum())
        g.write_back()
        reports.append(rep)
        if log:
            log(rep)
    for px in proxies.values():
        me = px.ob.data
        bpy.data.objects.remove(px.ob, do_unlink=True)
        bpy.data.meshes.remove(me)
    return reports


# ---------------------------------------------------------------------------
# operator
# ---------------------------------------------------------------------------


def _final(obj):
    """The final mesh that was made of a retopo, if it is on screen."""
    made = bpy.data.objects.get(obj.name + "_Finished")
    return made if made is not None and made.get("stitcher_finished") == obj.name and made.visible_get() else None


def garments(context):
    """The layers of the outfit: the selected garments, or all on screen if fewer than two
    are selected. A final mesh stands for the retopo it was made of."""
    found = [o for o in context.view_layer.objects if o.type == "MESH" and "stitcher_source" in o
             and len(o.data.polygons) and (o.visible_get() or _final(o) is not None)]
    chosen = [o for o in found if o.select_get() or (_final(o) is not None and _final(o).select_get())]
    if len(chosen) >= 2:
        return chosen
    # Of several retopos of the same patterns only one can be meant: the picked or newest one
    order = {o.name: i for i, o in enumerate(bpy.context.scene.objects)}
    out, taken = [], set()
    for o in sorted(found, key=lambda o: (o in chosen, order.get(o.name, 0)), reverse=True):
        mine = {(o["stitcher_source"], p) for p in np.unique(sides.patterns_of(o.data)).tolist()} \
            if "md_pattern" in o.data.attributes else {(o.name, 0)}
        if not mine & taken:
            taken |= mine
            out.append(o)
    return sorted(out, key=lambda o: o.name)


def outfit(context):
    """There is more than one garment, so layers are worth a button."""
    seen = 0
    for o in context.view_layer.objects:
        if o.type == "MESH" and ("stitcher_finished" in o or "md_pattern" in o.data.attributes) and o.visible_get():
            seen += 1
            if seen > 1:
                return True
    return False


def gap_for(objs):
    """Room for the thickest cloth, and a millimetre of air."""
    from . import add_finish
    from .production import fabric_thickness

    return round(max(o.stitcher_finish.thickness if add_finish.modifier_of(o) is not None else fabric_thickness(o)
                     for o in objs) + 1.0, 1)


def _world(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def _buttons_of(objs):
    """(button, its garment, the point beneath it) for the trims of these garments."""
    from . import findings

    mine = {}
    for o in objs:
        for name in (o.name, o["stitcher_source"], o.name + "_Finished"):
            mine.setdefault(name, []).append(o)
    points = {o.name: _world(o) for o in objs}
    out = []
    for f in findings._all_findings():
        near = mine.get(f.parent.name if f.parent else "", [])
        at = np.array(f.matrix_world.translation)
        best = min(((float(((points[o.name] - at) ** 2).sum(1).min()), o.name) for o in near), default=None)
        if best is not None:
            point = int(((points[best[1]] - at) ** 2).sum(1).argmin())
            out.append((f, bpy.data.objects[best[1]], point))
            f["stitcher_garment"] = best[1]
    return out, points


def _unit(context):
    return 0.001 / max(context.scene.unit_settings.scale_length, 1e-9)


class STITCHER_OT_layer_clearance(bpy.types.Operator):
    """Push outer garments off the ones underneath, so that no layer pokes through. Works on all garments on screen,
or on those selected. The innermost garment never moves"""

    bl_idname = "stitcher.layer_clearance"
    bl_label = "Separate Layers"
    bl_options = {"REGISTER", "UNDO"}

    gap_mm: FloatProperty(
        name="Layer Gap (mm)", default=3.0, min=0.0, max=30.0, precision=1,
        description="Clear space between the surfaces of two stacked garments. It starts at the "
                    "thickness of the thickest cloth plus a millimetre")
    max_push_mm: FloatProperty(
        name="Max Push (mm)", default=25.0, min=1.0, max=200.0, precision=0,
        description="Never move a vertex further than this")
    smooth: IntProperty(
        name="Falloff", default=6, min=0, max=30,
        description="How widely the push is spread. Higher is softer and keeps the shape better")

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self, context, _event):
        objs = garments(context)
        if len(objs) > 1:
            self.gap_mm = gap_for(objs)
        return self.execute(context)  # at once; the numbers can be changed afterwards

    def execute(self, context):
        from mathutils import Matrix

        from . import add_finish
        from .production import _hold, prepare_for_export

        objs = garments(context)
        if len(objs) < 2:
            waiting = [o for o in context.visible_objects
                       if o.type == "MESH" and "md_layout_scale" in o and "stitcher_source" not in o]
            self.report({"WARNING"}, f"Press Retopo on {waiting[0].name} first: layers are separated on the quads"
                        if waiting and len(waiting) + len(objs) > 1 else "There is only one garment here")
            return {"CANCELLED"}
        buttons, before = _buttons_of(objs)
        reps = separate_layers(objs, self.gap_mm, self.max_push_mm, smooth=self.smooth, unit=_unit(context),
                               findings=[f for f, _o, _p in buttons] or None)
        after = {o.name: _world(o) for o in objs}
        for f, o, point in buttons:
            step = after[o.name][point] - before[o.name][point]
            if step.any():
                f.matrix_world = Matrix.Translation(step) @ f.matrix_world
        moved = [r for r in reps if r["moved"]]
        active, chosen = context.view_layer.objects.active, list(context.selected_objects)
        active, chosen = active.name if active else "", [o.name for o in chosen]
        for r in moved:
            o = bpy.data.objects[r["name"]]
            if add_finish.modifier_of(o) is None:
                continue
            add_finish.refresh(o)
            old = _final(o)
            if old is not None:  # make it anew, with what hangs on it
                hanging = list(old.children)
                new = add_finish.realise(o)
                prepare_for_export(new)
                for child in hanging:
                    _hold(child, new)
        for o in context.view_layer.objects:
            o.select_set(o.name in chosen)
        if active in context.view_layer.objects:
            context.view_layer.objects.active = context.view_layer.objects[active]
        left = sum(r["after"] for r in reps)
        if not moved:
            text = "Layers already clear, nothing moved"
        else:
            text = f"Gap {self.gap_mm:.1f} mm. " + "; ".join(
                f"{r['name']} moved off {', '.join(r['inner'])}, up to {r['max_mm']:.1f} mm" for r in moved)
        if left:
            text += f". {left} points still touch: raise Max Push"
        self.report({"WARNING"} if left else {"INFO"}, text)
        return {"FINISHED"}


def draw_button(layout, context, always=False):
    if always or outfit(context):
        layout.operator("stitcher.layer_clearance", icon="MOD_OFFSET")


def _in_menu(self, context):
    if context.mode == "OBJECT" and outfit(context):
        draw_button(self.layout, context)
        self.layout.separator()


def register():
    safe_register_classes((STITCHER_OT_layer_clearance,))
    bpy.types.VIEW3D_MT_object_context_menu.prepend(_in_menu)


def unregister():
    try:
        bpy.types.VIEW3D_MT_object_context_menu.remove(_in_menu)
    except (AttributeError, ValueError):
        pass
    safe_unregister_classes((STITCHER_OT_layer_clearance,))
