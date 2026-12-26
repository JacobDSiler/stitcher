"""Add Thickness: turn a single-layer retopo garment into a closed, production-ready
shell (outer + inner surface + rim), with UVs, as a NEW object.

Why not just a Solidify modifier?  Stitcher knows which borders are sewn seams
(welded vertices, no rim there) and which are free edges (rim), and it keeps the
UV layout, pattern ids and garment ids on every new face.
"""
import math
import bpy
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, IntProperty,
                       StringProperty)
from ..reg import safe_register_classes, safe_unregister_classes

# Typical single-layer fabric thicknesses in millimetres (starting points, editable).
FABRIC_PRESETS = [
    ("CUSTOM", "Custom", "Use the thickness value below"),
    ("CHIFFON", "Chiffon / Voile (0.3 mm)", "Sheer, very light fabrics"),
    ("SILK", "Silk / Satin (0.4 mm)", "Fine dress fabrics, linings"),
    ("COTTON", "Cotton Shirting (0.6 mm)", "Shirts, light cotton"),
    ("LINEN", "Linen / Twill (0.8 mm)", "Light trousers, summer jackets"),
    ("DENIM", "Denim (1.0 mm)", "Jeans and workwear"),
    ("CANVAS", "Canvas (1.2 mm)", "Heavy cotton, aprons, bags"),
    ("LEATHER", "Leather (1.5 mm)", "Thin garment leather"),
    ("WOOL", "Wool Suiting (2.0 mm)", "Waistcoats, coats, suiting"),
    ("TWEED", "Heavy Wool / Felt (3.0 mm)", "Thick coats, felt, melton"),
    ("PADDED", "Padded / Quilted (6.0 mm)", "Quilting, puffer base layer"),
]
PRESET_MM = {"CHIFFON": 0.3, "SILK": 0.4, "COTTON": 0.6, "LINEN": 0.8, "DENIM": 1.0,
             "CANVAS": 1.2, "LEATHER": 1.5, "WOOL": 2.0, "TWEED": 3.0, "PADDED": 6.0}
_BUSY = [False]


def _preset_update(self, context):
    if _BUSY[0] or self.fabric == "CUSTOM":
        return
    _BUSY[0] = True
    try:
        self.thickness_mm = PRESET_MM[self.fabric]
    finally:
        _BUSY[0] = False


def _thickness_edit(self, context):
    if not _BUSY[0] and self.fabric != "CUSTOM" \
            and abs(self.thickness_mm - PRESET_MM[self.fabric]) > 1e-6:
        _BUSY[0] = True
        try:
            self.fabric = "CUSTOM"
        finally:
            _BUSY[0] = False


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def _face_data(V, faces):
    import numpy as np
    fn = np.zeros((len(faces), 3))
    fa = np.zeros(len(faces))
    for i, f in enumerate(faces):
        p = V[f]
        c = p.mean(0)
        n = np.zeros(3)
        for k in range(len(f)):
            n += np.cross(p[k] - c, p[(k + 1) % len(f)] - c)
        a = np.linalg.norm(n)
        fa[i] = a * 0.5
        fn[i] = n / a if a > 1e-20 else (0, 0, 1)
    return fn, fa


def _vertex_normals(V, faces, fn):
    """Angle-weighted vertex normals."""
    import numpy as np
    vn = np.zeros_like(V)
    for i, f in enumerate(faces):
        m = len(f)
        for k in range(m):
            a, b, c = V[f[k - 1]], V[f[k]], V[f[(k + 1) % m]]
            e1, e2 = a - V[f[k]], c - V[f[k]]
            l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
            if l1 < 1e-20 or l2 < 1e-20:
                continue
            ang = math.acos(max(-1.0, min(1.0, float(e1 @ e2) / (l1 * l2))))
            vn[f[k]] += fn[i] * ang
    ln = np.linalg.norm(vn, axis=1)
    ln[ln < 1e-20] = 1.0
    return vn / ln[:, None]


def build_thick(V, faces, fuv, fpat, t_vert, direction="CENTERED", edge="FLAT",
                round_segments=3, uv_mode="COLLAPSE", clamp=True, uv_scale=1.0,
                inner_uv="SEPARATE"):
    """Returns dict(verts, faces, face_uv, face_pat, face_part, src_vert).

    t_vert: per-vertex total thickness in mesh units.
    part: 0 outer, 1 inner, 2 rim.
    """
    import numpy as np
    nv = len(V)
    fn, fa = _face_data(V, faces)
    vn = _vertex_normals(V, faces, fn)

    # even-thickness miter factor
    acc = np.zeros(nv)
    cnt = np.zeros(nv)
    for i, f in enumerate(faces):
        for v in f:
            acc[v] += max(0.2, float(vn[v] @ fn[i]))
            cnt[v] += 1
    cnt[cnt == 0] = 1
    miter = 1.0 / np.clip(acc / cnt, 0.5, 1.0)

    if direction == "OUTWARD":
        fo, fi_ = 1.0, 0.0
    elif direction == "INWARD":
        fo, fi_ = 0.0, 1.0
    else:
        fo, fi_ = 0.5, 0.5
    d_out = t_vert * fo * miter
    d_in = t_vert * fi_ * miter

    # curvature clamp: tight convex folds squeeze the inner shell, concave the outer
    if clamp:
        big = np.full(nv, 1e30)
        lim_in, lim_out = big.copy(), big.copy()
        seen = set()
        for f in faces:
            m = len(f)
            for k in range(m):
                a, b = f[k], f[(k + 1) % m]
                key = (a, b) if a < b else (b, a)
                if key in seen:
                    continue
                seen.add(key)
                L = np.linalg.norm(V[b] - V[a])
                dn = np.linalg.norm(vn[b] - vn[a])
                if L < 1e-12 or dn < 1e-6:
                    continue
                theta = 2.0 * math.asin(min(1.0, dn / 2.0))
                r = L / (2.0 * math.sin(max(theta / 2.0, 1e-6)))
                convex = float((vn[b] - vn[a]) @ (V[b] - V[a])) > 0
                for v in key:
                    if convex:
                        lim_in[v] = min(lim_in[v], 0.9 * r)
                    else:
                        lim_out[v] = min(lim_out[v], 0.9 * r)
        d_in = np.minimum(d_in, lim_in)
        d_out = np.minimum(d_out, lim_out)

    Vo = V + vn * d_out[:, None]
    Vi = V - vn * d_in[:, None]

    verts = [Vo, Vi]
    out_faces, out_uv, out_pat, out_part, out_isl = [], [], [], [], []
    for i, f in enumerate(faces):
        out_faces.append([v for v in f])
        out_uv.append(list(fuv[i]))
        out_pat.append(fpat[i])
        out_part.append(0)
        out_isl.append(int(fpat[i]))
    for i, f in enumerate(faces):
        # Turned over, but starting at the same corner: both layers then split
        # a bent quad along the same diagonal and cannot poke through
        out_faces.append([v + nv for v in (f[0], *reversed(f[1:]))])
        uvs = [fuv[i][0], *reversed(fuv[i][1:])]
        out_uv.append(uvs)
        out_pat.append(fpat[i])
        out_part.append(1)
        # own UV island (packed separately) unless the inner layer shares the outer UVs
        out_isl.append(int(fpat[i]) + (1000 if inner_uv == "SEPARATE" else 0))

    # --- rim on free borders ---
    ecount = {}
    for i, f in enumerate(faces):
        m = len(f)
        for k in range(m):
            a, b = f[k], f[(k + 1) % m]
            key = (a, b) if a < b else (b, a)
            ecount[key] = ecount.get(key, 0) + 1
    border = []        # (a, b, face index, loop k)
    for i, f in enumerate(faces):
        m = len(f)
        for k in range(m):
            a, b = f[k], f[(k + 1) % m]
            key = (a, b) if a < b else (b, a)
            if ecount[key] == 1:
                border.append((a, b, i, k))

    seg = 1 if edge == "FLAT" else max(2, int(round_segments))
    bulge = 0.0 if edge == "FLAT" else 1.0
    bverts = sorted({v for a, b, _i, _k in border for v in (a, b)})
    # outward in-plane direction per border vertex
    wsum = {v: np.zeros(3) for v in bverts}
    for a, b, i, k in border:
        w = np.cross(V[b] - V[a], fn[i])
        l = np.linalg.norm(w)
        if l > 1e-20:
            w /= l
            wsum[a] += w
            wsum[b] += w
    ring = {}     # (vertex, k) -> new vertex index
    extra_src = []
    base = 2 * nv
    extra = []
    for v in bverts:
        w = wsum[v]
        l = np.linalg.norm(w)
        w = w / l if l > 1e-20 else w
        n = vn[v]
        w = w - n * float(w @ n)
        l = np.linalg.norm(w)
        w = w / l if l > 1e-20 else w
        h = 0.5 * (d_out[v] + d_in[v])
        c = V[v] + n * 0.5 * (d_out[v] - d_in[v])
        for k in range(seg + 1):
            if k == 0:
                ring[(v, k)] = v
                continue
            if k == seg:
                ring[(v, k)] = v + nv
                continue
            th = math.pi * k / seg
            p = c + n * h * math.cos(th) + w * h * math.sin(th) * bulge
            ring[(v, k)] = base + len(extra)
            extra.append(p)
            extra_src.append(v)

    W = (math.pi * 0.5 if edge != "FLAT" else 1.0)
    for a, b, i, k in border:
        f = faces[i]
        m = len(f)
        ua = np.array(fuv[i][k], float)
        ub = np.array(fuv[i][(k + 1) % m], float)
        # UV outward direction (right of the edge for a CCW face in UV space)
        uvs = np.array(fuv[i], float)
        area = 0.5 * sum(uvs[j][0] * uvs[(j + 1) % m][1] - uvs[(j + 1) % m][0] * uvs[j][1]
                         for j in range(m))
        e = ub - ua
        el = np.linalg.norm(e)
        if el > 1e-20:
            dirv = np.array([e[1], -e[0]]) / el
            if area < 0:
                dirv = -dirv
        else:
            dirv = np.zeros(2)
        tw = 0.5 * (t_vert[a] + t_vert[b]) * uv_scale * W
        for j in range(seg):
            # ring j (outer side) -> ring j+1 (inner side); winding gives outward normal
            qa0, qa1 = ring[(a, j)], ring[(a, j + 1)]
            qb0, qb1 = ring[(b, j)], ring[(b, j + 1)]
            out_faces.append([qb0, qa0, qa1, qb1])
            if uv_mode == "UNROLL":
                f0, f1 = j / seg, (j + 1) / seg
                uu = [ub + dirv * tw * f0, ua + dirv * tw * f0,
                      ua + dirv * tw * f1, ub + dirv * tw * f1]
            else:
                uu = [ub, ua, ua, ub]
            out_uv.append([tuple(x) for x in uu])
            out_pat.append(fpat[i])
            out_part.append(2)
            out_isl.append(int(fpat[i]))

    allv = np.vstack(verts + ([np.array(extra)] if extra else []))
    src = np.concatenate([np.arange(nv), np.arange(nv)] +
                         ([np.array(extra_src, np.int64)] if extra else []))
    return dict(verts=allv, faces=out_faces, face_uv=out_uv, face_pat=out_pat,
                face_part=out_part, face_island=out_isl, src_vert=src, n_border=len(border))


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------

def _read_mesh(ob):
    import numpy as np
    me = ob.data
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    faces, fuv, pat, garm = [], [], [], []
    uvl = me.uv_layers.active
    uvd = None
    if uvl is not None:
        uvd = np.empty(len(me.loops) * 2)
        uvl.data.foreach_get("uv", uvd)
        uvd = uvd.reshape(-1, 2)
    pa = me.attributes.get("md_pattern")
    ga = me.attributes.get("md_garment")
    for p in me.polygons:
        ls = list(p.loop_indices)
        faces.append([me.loops[l].vertex_index for l in ls])
        fuv.append([tuple(uvd[l]) if uvd is not None else (0.0, 0.0) for l in ls])
        pat.append(pa.data[p.index].value if pa else 0)
        garm.append(ga.data[p.index].value if ga else 0)
    return V, faces, fuv, pat, garm


def _orient_consistent(faces, fuv):
    """Flip faces so neighbours agree on winding (seams between mirrored patterns can
    disagree). The orientation of the majority of the original faces is kept."""
    from collections import deque
    edge_faces = {}
    for i, f in enumerate(faces):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            edge_faces.setdefault((a, b) if a < b else (b, a), []).append(i)
    flip = [None] * len(faces)
    for s0 in range(len(faces)):
        if flip[s0] is not None:
            continue
        flip[s0] = False
        comp = [s0]
        dq = deque([s0])
        while dq:
            i = dq.popleft()
            f = faces[i] if not flip[i] else faces[i][::-1]
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                sharing = edge_faces[(a, b) if a < b else (b, a)]
                if len(sharing) > 2:
                    continue  # three layers in one seam: no right answer
                for j in sharing:
                    if j == i:
                        continue
                    g = faces[j]
                    fw = any(g[m] == a and g[(m + 1) % len(g)] == b for m in range(len(g)))
                    # neighbours must traverse the shared edge in opposite directions
                    need_flip = fw
                    if flip[j] is None:
                        flip[j] = need_flip
                        comp.append(j)
                        dq.append(j)
        nflip = sum(1 for j in comp if flip[j])
        if nflip * 2 > len(comp):
            for j in comp:
                flip[j] = not flip[j]
    out_f, out_u = [], []
    for i, f in enumerate(faces):
        if flip[i]:
            out_f.append(f[::-1])
            out_u.append(fuv[i][::-1])
        else:
            out_f.append(f)
            out_u.append(fuv[i])
    return out_f, out_u, sum(1 for x in flip if x)


class STITCHER_OT_add_thickness(bpy.types.Operator):
    """Build a closed, thickened garment shell (outer + inner surface + rim) as a new object"""
    bl_idname = "stitcher.add_thickness"
    bl_label = "Add Thickness"
    bl_options = {"REGISTER", "UNDO"}

    fabric: EnumProperty(name="Fabric", items=FABRIC_PRESETS, default="WOOL",
                         update=_preset_update)
    thickness_mm: FloatProperty(name="Thickness (mm)", default=2.0, min=0.05, max=50.0,
                                precision=2, step=10, update=_thickness_edit,
                                description="Total fabric thickness in millimetres")
    direction: EnumProperty(
        name="Offset", default="CENTERED",
        items=[("CENTERED", "Centered", "Half the thickness each side of the retopo surface"),
               ("OUTWARD", "Outward", "Retopo surface becomes the inner (body side) layer"),
               ("INWARD", "Inward", "Retopo surface becomes the outer (visible) layer")])
    edge: EnumProperty(
        name="Free Edge", default="FLAT",
        items=[("FLAT", "Flat Cut", "Straight cut edge, cheapest (game default)"),
               ("ROUNDED", "Rounded", "Softly rounded cut edge (hero / film)")])
    round_segments: IntProperty(name="Edge Segments", default=3, min=2, max=8)
    uv_mode: EnumProperty(
        name="Edge UVs", default="COLLAPSE",
        items=[("COLLAPSE", "Collapsed", "Edge faces take the border texel (no UV space used)"),
               ("UNROLL", "Unrolled", "Edge faces get a real UV strip along the border")])
    inner_uv: EnumProperty(
        name="Inner Layer UVs", default="SEPARATE",
        items=[("SEPARATE", "Separate Islands", "Inner surface gets its own UV islands (no overlap); "
                "Pack UVs lays them out next to the outer ones"),
               ("SHARED", "Shared (Overlapping)", "Inner surface re-uses the outer UVs: saves texture "
                "space, but inside and outside share texels")])
    clamp: BoolProperty(name="Prevent Fold Intersections", default=True,
                        description="Limit thickness where the surface curves tighter than the fabric is thick")
    weight_group: StringProperty(name="Thickness Group", default="Thickness",
                                 description="Optional vertex group that scales thickness (0..1 of full)")
    hide_source: BoolProperty(name="Hide Retopo", default=True)

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and "md_pattern" in ob.data.attributes \
            and context.mode == "OBJECT"

    def draw(self, context):
        lay = self.layout
        col = lay.column(align=True)
        col.prop(self, "fabric")
        col.prop(self, "thickness_mm")
        col.prop(self, "direction")
        col.separator()
        col.prop(self, "edge")
        if self.edge == "ROUNDED":
            col.prop(self, "round_segments")
        col.prop(self, "uv_mode")
        col.prop(self, "inner_uv")
        col.separator()
        col.prop(self, "clamp")
        col.prop(self, "weight_group")
        col.prop(self, "hide_source")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=340)

    def execute(self, context):
        import numpy as np
        ob = context.active_object
        me = ob.data
        V, faces, fuv, pat, garm = _read_mesh(ob)
        if not faces:
            self.report({"ERROR"}, "Mesh has no faces")
            return {"CANCELLED"}

        faces, fuv, nfix = _orient_consistent(faces, fuv)

        scale_len = context.scene.unit_settings.scale_length or 1.0
        osc = float(np.mean(np.abs(ob.matrix_world.to_scale()))) or 1.0
        t_local = self.thickness_mm * 0.001 / scale_len / osc
        t_vert = np.full(len(V), t_local)
        vg = ob.vertex_groups.get(self.weight_group) if self.weight_group else None
        if vg is not None:
            w = np.zeros(len(V))
            for v in me.vertices:
                for g in v.groups:
                    if g.group == vg.index:
                        w[v.index] = g.weight
            t_vert = t_vert * np.clip(w, 0.0, 1.0)
            t_vert[t_vert < t_local * 0.02] = t_local * 0.02

        # UV units per mesh unit (so unrolled strips match the texel density)
        _fn, fa = _face_data(V, faces)
        uva = 0.0
        for uvs in fuv:
            m = len(uvs)
            uva += abs(0.5 * sum(uvs[j][0] * uvs[(j + 1) % m][1] - uvs[(j + 1) % m][0] * uvs[j][1]
                                 for j in range(m)))
        uv_scale = math.sqrt(uva / max(float(fa.sum()), 1e-20))

        r = build_thick(V, faces, fuv, pat, t_vert, self.direction, self.edge,
                        self.round_segments, self.uv_mode, self.clamp, uv_scale, self.inner_uv)

        new = bpy.data.meshes.new(ob.name + "_Thick")
        new.from_pydata(r["verts"].tolist(), [], r["faces"])
        new.update()
        new.polygons.foreach_set("use_smooth", [True] * len(new.polygons))
        uv = new.uv_layers.new(name="UVMap")
        flat = np.array([c for f in r["face_uv"] for c in f], np.float32)
        uv.data.foreach_set("uv", flat.reshape(-1))
        nf = len(new.polygons)
        a = new.attributes.new("md_pattern", "INT", "FACE")
        a.data.foreach_set("value", np.array(r["face_pat"], np.int32))
        a = new.attributes.new("stitcher_island", "INT", "FACE")
        a.data.foreach_set("value", np.array(r["face_island"], np.int32))
        a = new.attributes.new("stitcher_base_vert", "INT", "POINT")
        a.data.foreach_set("value", np.array(r["src_vert"], np.int32))
        a = new.attributes.new("stitcher_part", "INT", "FACE")
        a.data.foreach_set("value", np.array(r["face_part"], np.int32))
        garm_all = np.array(garm + garm + [garm[0]] * (nf - 2 * len(garm)), np.int32)
        # rim faces inherit the garment of their border face: recompute below
        parts = np.array(r["face_part"])
        gi = 0
        rim_pat = np.array(r["face_pat"])
        g_of_pat = {}
        for p_, g_ in zip(pat, garm):
            g_of_pat.setdefault(p_, g_)
        garm_all = np.array([g_of_pat.get(int(p_), 0) for p_ in rim_pat], np.int32)
        a = new.attributes.new("md_garment", "INT", "FACE")
        a.data.foreach_set("value", garm_all)

        nobj = bpy.data.objects.new(ob.name + "_Thick", new)
        for k in ob.keys():
            try:
                nobj[k] = ob[k]
            except Exception:
                pass
        repacked = False
        if "stitcher_pack_cfg" in nobj and self.inner_uv == "SEPARATE":
            # the inner layer now has islands of its own: lay everything out again
            import json
            from . import uv_pack
            c = json.loads(nobj["stitcher_pack_cfg"])
            for k_ in ("stitcher_udim_tiles", "stitcher_uv_res"):
                if k_ in nobj:
                    del nobj[k_]
            try:
                uv_pack.pack_from_cfg([nobj], c)
                repacked = True
            except Exception:
                pass
        nobj["stitcher_thickness_mm"] = float(self.thickness_mm)
        nobj["stitcher_thick_source"] = ob.name
        nobj.matrix_world = ob.matrix_world.copy()
        cols = ob.users_collection or [context.scene.collection]
        for c in cols:
            c.objects.link(nobj)
        for m in ob.data.materials:
            new.materials.append(m)
        if self.hide_source:
            ob.hide_set(True)
        for o in context.selected_objects:
            o.select_set(False)
        nobj.select_set(True)
        context.view_layer.objects.active = nobj
        self.report({"INFO"}, f"Thick shell: {nf} faces ({int(np.sum(parts == 2))} edge faces), "
                              f"{self.thickness_mm:.2f} mm"
                              + (f"; re-oriented {nfix} face(s) for consistent normals" if nfix else "")
                              + ("; UVs re-packed with separate inner islands" if repacked else
                                 ("; run Pack UVs to lay out the inner layer" if self.inner_uv == "SEPARATE" else "")))
        return {"FINISHED"}


def register():
    safe_register_classes((STITCHER_OT_add_thickness,))


def unregister():
    safe_unregister_classes((STITCHER_OT_add_thickness,))
