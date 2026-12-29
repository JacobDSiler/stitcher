"""Pack the retopo UVs: one 0-1 tile, one UDIM tile per garment, or automatic
UDIM tiles from a texel-density target, with extra texel density where the
garment is detailed (driven by the Density weights)."""
import math

import bpy
from . import uv_fill
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty
from ..reg import safe_register_classes, safe_unregister_classes


# ---------------------------------------------------------------------------
# Rectangle packer (MaxRects, best short side fit)
# ---------------------------------------------------------------------------

class _MaxRects:
    def __init__(self, w, h):
        self.free = [(0, 0, w, h)]

    def insert(self, w, h, rotate, mode=0):
        best = None
        for fx, fy, fw, fh in self.free:
            opts = ((w, h, 0), (h, w, 1)) if rotate else ((w, h, 0),)
            for rw, rh, r in opts:
                if rw <= fw and rh <= fh:
                    if mode == 0:      # best short side fit
                        sc = (min(fw - rw, fh - rh), max(fw - rw, fh - rh))
                    elif mode == 1:    # best area fit
                        sc = (fw * fh - rw * rh, min(fw - rw, fh - rh))
                    else:              # bottom-left
                        sc = (fy + rh, fx)
                    if best is None or sc < best[0]:
                        best = (sc, fx, fy, rw, rh, r)
        if best is None:
            return None
        _, x, y, rw, rh, r = best
        new = []
        for fx, fy, fw, fh in self.free:
            if x >= fx + fw or x + rw <= fx or y >= fy + fh or y + rh <= fy:
                new.append((fx, fy, fw, fh))
                continue
            if x > fx:
                new.append((fx, fy, x - fx, fh))
            if x + rw < fx + fw:
                new.append((x + rw, fy, fx + fw - (x + rw), fh))
            if y > fy:
                new.append((fx, fy, fw, y - fy))
            if y + rh < fy + fh:
                new.append((fx, y + rh, fw, fy + fh - (y + rh)))
        keep = []
        for i, a in enumerate(new):
            inside = False
            for j, b in enumerate(new):
                if i != j and a[0] >= b[0] and a[1] >= b[1] and \
                        a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3]:
                    if a != b or j < i:
                        inside = True
                        break
            if not inside:
                keep.append(a)
        self.free = keep
        return x, y, rw, rh, r


def _pack_tile(rects, res, rotate):
    """rects: list of (key, w, h) in pixels. Tries several orderings/heuristics and
    keeps the best. Returns (placed {key: (x,y,rot)}, leftover)."""
    orders = (lambda r: -max(r[1], r[2]), lambda r: -r[1] * r[2], lambda r: -r[2])
    best = None
    for order in orders:
        for mode in (0, 1, 2):
            bin_ = _MaxRects(res, res)
            placed, left = {}, []
            for key, w, h in sorted(rects, key=order):
                hit = bin_.insert(int(math.ceil(w)), int(math.ceil(h)), rotate, mode)
                if hit is None:
                    left.append((key, w, h))
                else:
                    placed[key] = (hit[0], hit[1], hit[4])
            miss = sum(w * h for _k, w, h in left)
            if best is None or miss < best[0]:
                best = (miss, placed, left)
            if not left:
                return placed, left
    return best[1], best[2]


def _fit_scale(rects, res, rotate, pad):
    """Largest uniform scale at which all rects fit one tile."""
    area = sum(w * h for _k, w, h in rects) or 1.0
    hi = math.sqrt(res * res * 0.95 / area)
    lo = 0.02 * hi
    best = None
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        rr = [(k, w * mid + pad, h * mid + pad) for k, w, h in rects]
        placed, left = _pack_tile(rr, res, rotate)
        if not left:
            best, lo = (mid, placed), mid
        else:
            hi = mid
    return best


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _tile_offset(i):
    """Tile index (0-based) -> (u, v) offset; UDIM number is 1001 + u + 10 v."""
    return i % 10, i // 10


def _pattern_detail(obj):
    """Per-pattern mean Density weight (0..1) read from the source garment."""
    import numpy as np
    src = bpy.data.objects.get(obj.get("stitcher_source", ""))
    if src is None:
        return {}
    vg = src.vertex_groups.get("Density")
    pa = src.data.attributes.get("md_pattern")
    if vg is None or pa is None:
        return {}
    me = src.data
    n = len(me.vertices)
    w = np.zeros(n)
    gi = vg.index
    for v in me.vertices:
        for g in v.groups:
            if g.group == gi:
                w[v.index] = g.weight
                break
    nl = len(me.loops)
    lv = np.empty(nl, np.int32)
    me.loops.foreach_get("vertex_index", lv)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    fp = np.array([pa.data[i].value for i in range(len(me.polygons))], np.int64)
    lp = np.repeat(fp, lt)
    out = {}
    for p in np.unique(fp):
        out[int(p)] = float(w[np.unique(lv[lp == p])].mean())
    return out


def _islands(obj):
    """{island id: dict(loops idx array, min, size)} from the object's UVs, in metres.

    Islands are the MD patterns, or `stitcher_island` when present (a thickened garment
    keeps its inner layer in separate islands). UVs are converted to metres per island
    from the true 3D size, so an already-packed (0-1) layout can be packed again."""
    import numpy as np
    me = obj.data
    uv = me.uv_layers.active.data
    a = np.empty(len(uv) * 2, np.float64)
    uv.foreach_get("uv", a)
    a = a.reshape(-1, 2)
    pa = me.attributes.get("stitcher_island") or me.attributes["md_pattern"]
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    ls = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    fp = np.empty(len(me.polygons), np.int64)
    pa.data.foreach_get("value", fp)
    a3 = np.empty(len(me.polygons), np.float64)
    me.polygons.foreach_get("area", a3)
    lp = np.repeat(fp, lt)
    # per-face UV area (shoelace) for the scale estimate
    uva = np.zeros(len(me.polygons))
    for k in range(int(lt.max()) if len(lt) else 0):
        m = lt > k
        i0 = ls[m] + k
        i1 = ls[m] + (k + 1) % lt[m]
        uva[m] += 0.5 * (a[i0, 0] * a[i1, 1] - a[i1, 0] * a[i0, 1])
    uva = np.abs(uva)
    isl = {}
    for p in np.unique(lp):
        idx = np.nonzero(lp == p)[0]
        fm = (fp == p) & (uva > 1e-14)
        if fm.any() and a3[fm].sum() > 1e-14:
            sc = float(np.sqrt(uva[fm].sum() / a3[fm].sum()))
            if sc > 1e-9:
                a[idx] = a[idx] / sc
        mn, mx = a[idx].min(0), a[idx].max(0)
        fmm = np.nonzero(fm)[0]
        isl[int(p)] = dict(idx=idx, mn=mn, size=np.maximum(mx - mn, 1e-6),
                           fstart=np.searchsorted(idx, ls[fmm]), flen=lt[fmm],
                           area=float(a3[fm].sum()) if fm.any() else 1e-9)
    return a, isl


def pack_from_cfg(objs, c):
    """Pack with a settings dict like the one stored in `stitcher_pack_cfg`."""
    return pack_objects(objs, c["mode"], c["res"], c["density_cm"], c["detail_boost"],
                        c.get("rotate", False), c["padding"], c.get("uniform", True),
                        c.get("fill", "RECT"), c.get("rotation", "FLIP"))


def pack_objects_with_relax(objs, mode, res, rotation="FLIP", fill="TIGHT", relax=True,
                            density_cm=10.0, detail_boost=1.5, padding=8, uniform=True):
    """Relax stretch, then pack. Returns the pack report plus the settings used (`cfg`)."""
    if relax:
        from . import uv_relax
        for o in objs:
            uv_relax.relax_object_uvs(o, 20, 1.0)
    rep = pack_objects(objs, mode, res, density_cm, detail_boost, False, padding, uniform, fill, rotation)
    rep["cfg"] = dict(mode=mode, res=int(res), density_cm=density_cm, detail_boost=detail_boost,
                      rotate=False, padding=padding, uniform=uniform, fill=fill, rotation=rotation)
    return rep


def pack_objects(objs, mode="PER_GARMENT", res=2048, density_cm=10.0, detail_boost=1.5,
                 rotate=False, padding=8, uniform=True, fill="RECT", rotation="FLIP"):
    """Re-lay out the UVs of the given retopo objects. Returns a report dict."""
    data = read_islands(objs, detail_boost)
    plan = plan_layout(data, mode, res, density_cm, rotate, padding, uniform, fill, rotation)
    return write_layout(objs, data, plan, res, detail_boost)


def read_islands(objs, detail_boost=1.5):
    """[(UVs, islands)] per object."""
    from . import add_finish
    data = []
    for ob in objs:
        a, isl = _islands(ob)
        if add_finish.modifier_of(ob) is not None:
            _make_room(ob, a, isl, *add_finish.room(ob))
        det = _pattern_detail(ob)
        dmax = max(det.values()) if det else 0.0
        for p, d in isl.items():
            n = (det.get(p % 1000, 0.0) / dmax) if dmax > 1e-9 else 0.0
            d["mult"] = (1.0 + (detail_boost - 1.0) * n) * d.get("smaller", 1.0)
        data.append((a, isl))
    return data


def _make_room(ob, a, isl, strips, inside, smaller):
    """Islands of a garment with a finish: its edges lie around each pattern, and the
    inside has mirrored islands of its own, numbered from 1000."""
    import numpy as np
    me = ob.data
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    ls = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    before = np.empty(len(a) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", before)
    before = before.reshape(-1, 2)
    face = np.repeat(np.arange(len(lt)), lt)
    size = np.empty(len(lt))
    me.polygons.foreach_get("area", size)
    for p, d in list(isl.items()):
        idx = d["idx"]
        if inside is not None:
            mine = idx[inside[face[idx]]]
            if len(mine):
                faces = np.unique(face[mine])
                flat = a[mine] * (-1.0, 1.0)  # seen from the inside
                low = flat.min(0)
                isl[p + 1000] = dict(idx=mine, P=flat - low, mn=low, size=np.maximum(np.ptp(flat, axis=0), 1e-6),
                                     fstart=np.searchsorted(mine, ls[faces]), flen=lt[faces],
                                     area=max(float(size[faces].sum()), 1e-9), smaller=smaller.get(p, 1.0), inside=True)
        polygons = strips.get(p)
        if polygons:
            scale = np.ptp(before[idx], axis=0).max() / max(float(d["size"].max()), 1e-9)
            more = np.concatenate(polygons) / scale
            count = np.array([len(q) for q in polygons])
            P = np.concatenate([a[idx], more])
            low = P.min(0)
            d.update(P=P - low, mn=low, size=np.maximum(np.ptp(P, axis=0), 1e-6),
                     fstart=np.concatenate([d["fstart"], len(idx) + np.cumsum(count) - count]),
                     flen=np.concatenate([d["flen"], count]))


def plan_layout(data, mode, res, density_cm=10.0, rotate=False, padding=8, uniform=True,
                fill="TIGHT", rotation="FLIP"):
    """Find a place for every island. Does not touch Blender's data."""
    def rects_of(items, scale):
        return [((i, p), d["size"][0] * d["mult"] * scale, d["size"][1] * d["mult"] * scale)
                for i, p, d in items]

    all_items = [(i, p, d) for i, (_a, isl) in enumerate(data) for p, d in isl.items()]
    placements = {}           # (obj i, pattern) -> (tile, x, y, rot, scale_px_per_m)
    tiles_used = {}
    shaped = fill == "TIGHT"
    angles = uv_fill.ROTATIONS.get(rotation, [0.0])
    if shaped:
        for i, (a, isl) in enumerate(data):
            for p, d in isl.items():
                d.setdefault("P", a[d["idx"]] - d["mn"])
                d["hires"], d["cm"] = uv_fill.build_hires(d["P"], d["fstart"], d["flen"])

    def sh_items(items):
        return [((i, p), d) for i, p, d in items]

    def commit_group(items, scale_pxm, tile_base, tiles_hint=None):
        """Pack items at a fixed px/m scale into as many tiles as needed."""
        if shaped:
            its = sh_items(items)
            t = 0
            while its:
                placed, left = uv_fill.pack_best(its, res, padding, angles, scale_pxm, 384)
                if not placed:
                    # nothing fits: shrink the largest island until it does
                    big = max(its, key=lambda kd: kd[1]["area"])
                    big[1]["mult"] *= 0.8
                    placements.setdefault("shrunk", []).append(big[0])
                    continue
                for k, (x, y, ang) in placed.items():
                    placements[k] = (tile_base + t, x, y, ang, scale_pxm)
                tiles_used[tile_base + t] = True
                lk = set(left)
                its = [kd for kd in its if kd[0] in lk]
                t += 1
            return t
        rr = [(k, w + padding, h + padding) for k, w, h in rects_of(items, scale_pxm)]
        t = 0
        while rr:
            placed, left = _pack_tile(rr, res, rotate)
            if not placed:
                # island larger than a tile: shrink that one to fit
                k, w, h = rr[0]
                f = (res - 2 * padding) / max(w, h)
                rr[0] = (k, w * f, h * f)
                placements.setdefault("shrunk", []).append(k)
                continue
            for k, (x, y, r) in placed.items():
                placements[k] = (tile_base + t, x + padding * 0.5, y + padding * 0.5, r, scale_pxm)
            tiles_used[tile_base + t] = True
            rr = left
            t += 1
        return t

    def fit(items):
        rect_s = _fit_scale(rects_of(items, 1.0), res, rotate, padding)[0]
        if shaped:
            return uv_fill.fit_scale(sh_items(items), res, padding, angles, rect_s)
        return rect_s

    if mode == "SINGLE":
        commit_group(all_items, fit(all_items), 0)
    elif mode == "PER_GARMENT":
        fits = []
        for i in range(len(data)):
            its = [x for x in all_items if x[0] == i]
            fits.append(fit(its))
        common = min(fits)
        for i in range(len(data)):
            its = [x for x in all_items if x[0] == i]
            commit_group(its, common if uniform else fits[i], i)
    else:  # AUTO_UDIM
        base = 0
        for i in range(len(data)):
            its = [x for x in all_items if x[0] == i]
            base += commit_group(its, density_cm * 100.0, base)

    return placements, tiles_used, shaped


def write_layout(objs, data, plan, res, detail_boost=1.5):
    """Put a planned layout on the meshes. Returns a report dict."""
    import numpy as np
    from . import add_finish
    placements, tiles_used, shaped = plan
    for i, (ob, (a, isl)) in enumerate(zip(objs, data)):
        out = a.copy()
        inner = np.zeros_like(a)
        for p, d in isl.items():
            tile, x, y, rot, s = placements[(i, p)]
            local = d.get("P", a[d["idx"]] - d["mn"]) * d["mult"] * s
            if shaped:
                c_, s_ = math.cos(rot), math.sin(rot)
                local = local @ np.array([[c_, -s_], [s_, c_]]).T
                local = local - local.min(0)
            elif rot:
                local = np.stack([local[:, 1], local[:, 0]], 1)
            px = local + np.array([x, y])
            tu, tv = _tile_offset(tile)
            (inner if d.get("inside") else out)[d["idx"]] = px[:len(d["idx"])] / res + np.array([tu, tv])
        ob.data.uv_layers.active.data.foreach_set("uv", out.reshape(-1))
        ob.data.update()
        ob["stitcher_udim_tiles"] = sorted(1001 + t[0] + 10 * t[1] for t in
                                            {_tile_offset(placements[(i, p)][0]) for p in isl})
        ob["stitcher_uv_res"] = int(res)
        if add_finish.modifier_of(ob) is not None:
            if any(d.get("inside") for d in isl.values()):
                add_finish.write_inside(ob, inner)
            add_finish.refresh(ob)
            ob.stitcher_finish.laid_out_for = add_finish.uv_wish(ob)
    tiles = sorted(tiles_used)
    sc = [v[4] for k, v in placements.items() if k != "shrunk"]
    used = sum(d["area"] * d["mult"] ** 2 * placements[(i, p)][4] ** 2
               for i, (_a, isl) in enumerate(data) for p, d in isl.items())
    coverage = used / (max(len(tiles), 1) * res * res)
    return dict(coverage=float(coverage), tiles=[1001 + t[0] + 10 * t[1] for t in map(_tile_offset, tiles)],
                px_per_cm=float(np.mean(sc)) / 100.0, detail_boost=detail_boost,
                shrunk=len(placements.get("shrunk", [])))


class STITCHER_OT_pack_uvs(bpy.types.Operator):
    """Lay out the retopo UVs on one tile or on UDIM tiles"""

    bl_idname = "stitcher.pack_uvs"
    bl_label = "Pack UVs / UDIMs"
    bl_options = {"REGISTER", "UNDO"}

    mode: EnumProperty(
        name="Layout", default="PER_GARMENT",
        items=[("SINGLE", "Single 0-1 Tile", "Everything on one tile at the largest uniform texel density that fits"),
               ("PER_GARMENT", "One Tile per Garment", "UDIM: each garment gets its own tile (1001, 1002, ...)"),
               ("AUTO_UDIM", "Auto UDIM from Density", "Set a texel density; as many tiles per garment as it needs")])
    resolution: EnumProperty(
        name="Tile Size", default="2048",
        items=[(s, f"{s} px", "") for s in ("512", "1024", "2048", "4096", "8192")])
    density_cm: FloatProperty(
        name="Texel Density", default=10.0, min=0.5, max=100.0,
        description="Pixels per cm (Auto UDIM). ~5 mobile, ~10 game, ~20 hero, ~40 cinematic")
    detail_boost: FloatProperty(
        name="Detail Boost", default=1.5, min=1.0, max=3.0,
        description="Extra texel density on patterns with high Density weights (1 = uniform)")
    uniform: BoolProperty(
        name="Match Garments", default=True,
        description="Same texel density on every garment (otherwise each fills its own tile)")
    fill: EnumProperty(
        name="Fill", default="TIGHT",
        items=[("TIGHT", "Tight Fit (nest shapes)", "Nest the real pattern shapes and scale up to fill the tile, like a manual UV artist"),
               ("RECT", "Boxes (fast)", "Pack the bounding boxes only")])
    rotation: EnumProperty(
        name="Rotation", default="FLIP",
        items=[("NONE", "None", "Keep every piece upright (best for directional fabric)"),
               ("FLIP", "Flip 180°", "Pieces may turn upside down; grain stays vertical"),
               ("R90", "90° steps", "Tighter, but turns the grain sideways"),
               ("FREE", "Free (30° steps)", "Tightest, ignores grain")])
    rotate: BoolProperty(
        name="Allow 90° Rotation", default=False,
        description="Better packing but breaks the fabric grain direction in the UVs")
    padding: IntProperty(name="Padding (px)", default=8, min=2, max=64)
    relax: BoolProperty(
        name="Relax Stretch First", default=True,
        description="Remove the stretch the draped garment has compared to the flat pattern "
                    "before packing (recommended)")

    @classmethod
    def poll(cls, context):
        return any(o.type == "MESH" and "stitcher_source" in o for o in context.selected_objects)

    def execute(self, context):
        objs = sorted((o for o in context.selected_objects
                       if o.type == "MESH" and "stitcher_source" in o), key=lambda o: o.name)
        # In the UV Editor the garment is in Edit Mode: the mesh data is stale and
        # edits to it get overwritten when Edit Mode is left. Leave Edit Mode first
        # and restore it afterwards so the UV editor refreshes.
        edit_objs = [o for o in context.objects_in_mode] if hasattr(context, "objects_in_mode") else []
        edit_objs = [o for o in edit_objs if o.type == "MESH"]
        restore_edit = bool(edit_objs)
        if restore_edit:
            if context.view_layer.objects.active not in edit_objs:
                context.view_layer.objects.active = edit_objs[0]
            bpy.ops.object.mode_set(mode="OBJECT")
        for o in objs:
            if o.mode != "OBJECT":
                o.update_from_editmode()
        try:
            if self.relax:
                from . import uv_relax
                for o in objs:
                    uv_relax.relax_object_uvs(o, 20, 1.0)
            rep = pack_objects(objs, self.mode, int(self.resolution), self.density_cm,
                               self.detail_boost, self.rotate, self.padding, self.uniform,
                               self.fill, self.rotation)
        finally:
            if restore_edit:
                bpy.ops.object.mode_set(mode="EDIT")
        import json
        cfg = json.dumps(dict(mode=self.mode, res=int(self.resolution), density_cm=self.density_cm,
                              detail_boost=self.detail_boost, rotate=self.rotate,
                              padding=self.padding, uniform=self.uniform,
                              fill=self.fill, rotation=self.rotation))
        for o in objs:
            o["stitcher_pack_cfg"] = cfg
        tl = rep["tiles"]
        tiles = f"{tl[0]}" if len(tl) == 1 else f"{tl[0]}-{tl[-1]}"
        self.report({"INFO"}, f"Packed {len(objs)} garment(s) into {len(tl)} tile(s) ({tiles}), "
                              f"~{rep['px_per_cm']:.1f} px/cm, {rep['coverage'] * 100:.0f}% of the tile used"
                              + (f", {rep['shrunk']} island(s) shrunk to fit" if rep["shrunk"] else ""))
        return {"FINISHED"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=340)


def register():
    safe_register_classes((STITCHER_OT_pack_uvs,))


def unregister():
    safe_unregister_classes((STITCHER_OT_pack_uvs,))
