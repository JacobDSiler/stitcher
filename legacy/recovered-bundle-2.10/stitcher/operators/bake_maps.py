"""Bake texture maps from the draped MD garment onto the retopo mesh.

Baking is done pattern by pattern (each retopo pattern is baked only from its
own source pattern), so layered garments never pick up the wrong layer. Output
is one PNG per map and UDIM tile, named like  Garment_Normal.1001.png  which
Substance Painter and Blender both read as UDIM sets.
"""
import math
import os

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, StringProperty

MAP_ITEMS = [
    ("NORMAL", "Normal", "Tangent-space normal map: wrinkles and folds of the MD drape"),
    ("AO", "Ambient Occlusion", "Occlusion from the detailed garment"),
    ("CURVATURE", "Curvature", "Convex/concave map derived from the baked normals (0.5 = flat)"),
    ("CAVITY", "Cavity", "Concave-only creases, derived from the baked normals"),
    ("THICKNESS", "Thickness", "Local thickness / depth of folds (inside-AO)"),
    ("POSITION", "Position", "Object-space position, normalised to the garment bounds"),
    ("ID", "Pattern ID", "Flat colour per MD pattern piece, for masks"),
    ("BASECOLOR", "Base Color", "The MD fabric textures / colours baked onto the new UVs"),
]
NICE = {"NORMAL": "Normal", "AO": "AO", "CURVATURE": "Curvature", "CAVITY": "Cavity",
        "THICKNESS": "Thickness", "POSITION": "Position", "ID": "ID", "BASECOLOR": "BaseColor"}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _face_pattern(me):
    import numpy as np
    a = me.attributes["md_pattern"].data
    out = np.empty(len(me.polygons), np.int32)
    a.foreach_get("value", out)
    return out


def _split_pattern_objects(src, patterns):
    """One temporary mesh object per pattern, copied from the source garment."""
    import numpy as np
    me = src.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    fp = _face_pattern(me)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    out = {}
    for p in patterns:
        sel = np.nonzero(fp == p)[0]
        if not len(sel):
            continue
        faces = [lv[ls[i]:ls[i] + lt[i]].tolist() for i in sel]
        used = np.unique(np.concatenate([np.array(f) for f in faces]))
        remap = {int(v): k for k, v in enumerate(used)}
        m = bpy.data.meshes.new(f"_bake_hi_{p}")
        m.from_pydata(co[used].tolist(), [], [[remap[v] for v in f] for f in faces])
        m.update()
        if "MD_Fabric" in me.uv_layers and len(me.materials):
            fu = np.empty(len(me.loops) * 2, np.float64)
            me.uv_layers["MD_Fabric"].data.foreach_get("uv", fu)
            fu = fu.reshape(-1, 2)
            loops = np.concatenate([np.arange(ls[i], ls[i] + lt[i]) for i in sel])
            nu = m.uv_layers.new(name="MD_Fabric")
            nu.data.foreach_set("uv", fu[loops].reshape(-1))
            for mat_ in me.materials:
                m.materials.append(mat_)
            mi = np.empty(len(me.polygons), np.int32)
            me.polygons.foreach_get("material_index", mi)
            m.polygons.foreach_set("material_index", mi[sel])
        ob = bpy.data.objects.new(f"_bake_hi_{p}", m)
        bpy.context.scene.collection.objects.link(ob)
        ob.matrix_world = src.matrix_world
        out[p] = ob
    return out


# ---------------------------------------------------------------------------
# miss repair: closest-point projection
# ---------------------------------------------------------------------------
# Ray casting along the surface normal misses the cloth where a piece folds steeply
# or reaches its border, leaving holes. A cage does not cure that (the rays are the
# same, only shifted). Every texel of an island lies within a few mm of its own
# pattern, so those texels are re-projected to the NEAREST point of that pattern.

def _srgb_encode(c):
    c = max(0.0, min(1.0, float(c)))
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _make_sampler(mat):
    """uv -> (r, g, b) in the image's own (sRGB) encoding, for a material's base colour."""
    import numpy as np
    img = None
    col = (0.5, 0.5, 0.5)
    if mat is not None and mat.use_nodes:
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is not None:
            c = bsdf.inputs["Base Color"].default_value
            col = tuple(_srgb_encode(c[i]) for i in range(3))
            for l in mat.node_tree.links:
                if l.to_node == bsdf and l.to_socket.name == "Base Color" and l.from_node.type == "TEX_IMAGE":
                    img = l.from_node.image
    if img is None or img.size[0] == 0:
        return lambda uv: col
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[..., :3]

    def sample(uv):
        x = uv[0] * w - 0.5
        y = uv[1] * h - 0.5
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        a = px[y0 % h, x0 % w]
        b = px[y0 % h, (x0 + 1) % w]
        c = px[(y0 + 1) % h, x0 % w]
        d = px[(y0 + 1) % h, (x0 + 1) % w]
        return tuple((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
    return sample


def repair_basecolor(low, orig_uv_name, highs, bvhs, tile_off, res, px, plist):
    """Fill the texels the bake missed. `px`: (res, res, 4) float array (bottom-up rows,
    alpha > 0 = baked). Returns number of repaired texels."""
    import numpy as np
    me = low.data
    src_uv = np.empty(len(me.loops) * 2, np.float64)
    me.uv_layers[orig_uv_name].data.foreach_get("uv", src_uv)
    src_uv = src_uv.reshape(-1, 2) - np.asarray(tile_off, np.float64)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    fpat = _face_pattern(me)
    # face-id raster (bottom-up rows), plain numpy so no extra packages are needed
    ids = np.zeros((res, res), np.int64)
    for fi in np.nonzero(np.isin(fpat, plist))[0]:
        loops = range(ls[fi], ls[fi] + lt[fi])
        P = src_uv[list(loops)] * res
        for k in range(1, len(P) - 1):
            a, b, c = P[0], P[k], P[k + 1]
            x0 = max(int(np.floor(min(a[0], b[0], c[0]))), 0)
            x1 = min(int(np.ceil(max(a[0], b[0], c[0]))) + 1, res)
            y0 = max(int(np.floor(min(a[1], b[1], c[1]))), 0)
            y1 = min(int(np.ceil(max(a[1], b[1], c[1]))) + 1, res)
            if x1 <= x0 or y1 <= y0:
                continue
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-12:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            u = ((gx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (gy - a[1])) / det
            v = ((b[0] - a[0]) * (gy - a[1]) - (gx - a[0]) * (b[1] - a[1])) / det
            inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            sub = ids[y0:y1, x0:x1]
            sub[inside] = int(fi) + 1
    miss = (ids > 0) & (px[..., 3] < 0.5)
    ys, xs = np.nonzero(miss)
    if not len(ys):
        return 0
    samplers = {}
    fixed = 0
    mw_low = low.matrix_world
    for y, x in zip(ys.tolist(), xs.tolist()):
        fi = int(ids[y, x]) - 1
        loops = list(range(ls[fi], ls[fi] + lt[fi]))
        p = np.array([(x + 0.5) / res, (y + 0.5) / res])
        best = None
        for k in range(1, len(loops) - 1):
            a, b, c = src_uv[loops[0]], src_uv[loops[k]], src_uv[loops[k + 1]]
            m = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
            det = np.linalg.det(m)
            if abs(det) < 1e-18:
                continue
            s, t = np.linalg.solve(m, p - a)
            neg = min(s, t, 1 - s - t)
            if best is None or neg > best[0]:
                best = (neg, k, s, t)
        if best is None:
            continue
        _n, k, s, t = best
        P3 = ((1 - s - t) * co[lv[loops[0]]] + s * co[lv[loops[k]]] + t * co[lv[loops[k + 1]]])
        pat = int(fpat[fi])
        h = highs.get(pat)
        if h is None:
            continue
        from mathutils import Vector
        P_h = h.matrix_world.inverted() @ (mw_low @ Vector(P3.tolist()))
        loc, _nrm, hf, _dist = bvhs[pat].find_nearest(P_h)
        if loc is None:
            continue
        hm = h.data
        poly = hm.polygons[hf]
        hl = list(poly.loop_indices)
        hv = [hm.vertices[hm.loops[l].vertex_index].co for l in hl]
        fuv = hm.uv_layers["MD_Fabric"].data
        # barycentric on the (triangle) high face
        A, B, C = hv[0], hv[1], hv[2]
        v0, v1, v2 = B - A, C - A, loc - A
        d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
        d20, d21 = v2.dot(v0), v2.dot(v1)
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-18:
            continue
        v_ = (d11 * d20 - d01 * d21) / den
        w_ = (d00 * d21 - d01 * d20) / den
        u_ = 1 - v_ - w_
        uvh = (u_ * np.array(fuv[hl[0]].uv) + v_ * np.array(fuv[hl[1]].uv) + w_ * np.array(fuv[hl[2]].uv))
        mi = poly.material_index
        key = (pat, mi)
        if key not in samplers:
            samplers[key] = _make_sampler(hm.materials[mi] if mi < len(hm.materials) else None)
        r, g, b_ = samplers[key](uvh)
        px[y, x, 0], px[y, x, 1], px[y, x, 2], px[y, x, 3] = r, g, b_, 1.0
        fixed += 1
    return fixed


def _emission_material(kind, bounds=None, dist=0.05, samples=32):
    mat = bpy.data.materials.new(f"_bake_{kind}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    if kind == "THICKNESS":
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.inside = True
        ao.only_local = False
        ao.samples = samples
        ao.inputs["Distance"].default_value = dist
        inv = nt.nodes.new("ShaderNodeMath")
        inv.operation = "SUBTRACT"
        inv.inputs[0].default_value = 1.0
        nt.links.new(ao.outputs["AO"], inv.inputs[1])
        nt.links.new(inv.outputs[0], em.inputs["Color"])
    elif kind == "POSITION":
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        mn, mx = bounds
        sub = nt.nodes.new("ShaderNodeVectorMath")
        sub.operation = "SUBTRACT"
        sub.inputs[1].default_value = tuple(mn)
        div = nt.nodes.new("ShaderNodeVectorMath")
        div.operation = "DIVIDE"
        div.inputs[1].default_value = tuple(max(x, 1e-6) for x in (mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]))
        nt.links.new(geo.outputs["Position"], sub.inputs[0])
        nt.links.new(sub.outputs[0], div.inputs[0])
        nt.links.new(div.outputs[0], em.inputs["Color"])
    return mat


def _bake_target_material(img):
    mat = bpy.data.materials.new("_bake_target")
    mat.use_nodes = True
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.nodes.active = tex
    return mat, tex


def _id_material(low):
    """Emission material reading the per-corner 'stitcher_id' colour attribute."""
    mat = bpy.data.materials.new("_bake_id")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "stitcher_id"
    nt.links.new(at.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _write_id_colors(low, fp):
    import colorsys
    import numpy as np
    me = low.data
    ca = me.color_attributes.get("stitcher_id") or me.color_attributes.new(
        "stitcher_id", "FLOAT_COLOR", "CORNER")
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    per_face = np.array([colorsys.hsv_to_rgb((int(p) * 0.61803398875) % 1.0, 0.55, 0.85) + (1.0,)
                         for p in fp], np.float32)
    cols = np.repeat(per_face, lt, axis=0)
    ca.data.foreach_set("color", cols.reshape(-1))


# ---------------------------------------------------------------------------
# derived maps (from the baked tangent normals)
# ---------------------------------------------------------------------------

def _derive_curvature(px, strength):
    """px: (H,W,4) tangent normal map (alpha = coverage). Returns signed curvature in [-1,1]
    and the valid mask."""
    import numpy as np
    cover = px[..., 3] > 0.5
    n = px[..., :3] * 2.0 - 1.0
    nx, ny = n[..., 0], n[..., 1]
    # divergence of the normal field (convex -> positive)
    dnx = np.zeros_like(nx)
    dny = np.zeros_like(ny)
    dnx[:, 1:-1] = (nx[:, 2:] - nx[:, :-2]) * 0.5
    dny[1:-1, :] = (ny[2:, :] - ny[:-2, :]) * 0.5
    c = dnx + dny
    valid = cover.copy()
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            valid &= np.roll(np.roll(cover, dy, 0), dx, 1)
    c = np.where(valid, c, 0.0)
    if valid.any():
        # light blur removes per-pixel noise before scaling
        k = c.copy()
        for _ in range(2):
            k = 0.5 * k + 0.125 * (np.roll(k, 1, 0) + np.roll(k, -1, 0) + np.roll(k, 1, 1) + np.roll(k, -1, 1))
        c = np.where(valid, k, 0.0)
        s = np.percentile(np.abs(c[valid]), 98) or 1e-6
        c = np.clip(c / s * strength, -1.0, 1.0)
    return c, valid, cover


def _pick_device(sc, want):
    """Return 'GPU' or 'CPU'. 'AUTO' uses the GPU only when one is enabled in Preferences."""
    if want == "CPU":
        return "CPU"
    try:
        cp = bpy.context.preferences.addons["cycles"].preferences
        if cp.compute_device_type != "NONE":
            try:
                cp.get_devices()
            except Exception:
                pass
            if any(d.use for d in cp.devices if d.type != "CPU"):
                return "GPU"
    except Exception:
        pass
    return "CPU"


def _conflict_batches(src, low, fp, plist, radius):
    """Group patterns that can be baked in the same pass: patterns whose detailed
    surfaces lie within `radius` of each other stay in different passes, so a ray
    can only ever hit its own pattern's layer."""
    import numpy as np
    from mathutils import Vector
    from mathutils.kdtree import KDTree
    if len(plist) <= 1:
        return [list(plist)]
    me = src.data
    sfp = _face_pattern(me)
    lt = np.empty(len(me.polygons), np.int32)
    ls = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    me.polygons.foreach_get("loop_start", ls)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    vpat = np.full(len(me.vertices), -1, np.int32)
    vpat[lv] = np.repeat(sfp, lt)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    keep = np.nonzero(np.isin(vpat, plist))[0]
    kd = KDTree(len(keep))
    for k, v in enumerate(keep.tolist()):
        kd.insert(Vector(co[v].tolist()), k)
    kd.balance()
    kpat = vpat[keep]
    lme = low.data
    lco = np.empty(len(lme.vertices) * 3, np.float32)
    lme.vertices.foreach_get("co", lco)
    lco = lco.reshape(-1, 3)
    llv = np.empty(len(lme.loops), np.int32)
    lme.loops.foreach_get("vertex_index", llv)
    llt = np.empty(len(lme.polygons), np.int32)
    lme.polygons.foreach_get("loop_total", llt)
    lvp = np.full(len(lme.vertices), -1, np.int32)
    lvp[llv] = np.repeat(fp, llt)
    # src and low share the object transform (retopo is built in the source's space)
    adj = {p: set() for p in plist}
    for p in plist:
        vs = np.nonzero(lvp == p)[0]
        if len(vs) > 400:
            vs = vs[:: max(1, len(vs) // 400)]
        for v in vs.tolist():
            for _co, k, _d in kd.find_range(Vector(lco[v].tolist()), radius):
                q = int(kpat[k])
                if q != p:
                    adj[p].add(q)
                    adj.setdefault(q, set()).add(p)
    colour = {}
    for p in sorted(plist, key=lambda x: -len(adj[x])):
        used = {colour[q] for q in adj[p] if q in colour}
        c = 0
        while c in used:
            c += 1
        colour[p] = c
    nb = max(colour.values()) + 1
    return [[p for p in plist if colour[p] == c] for c in range(nb)]


def _save(img, path, sc):
    img.filepath_raw = path
    img.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    img.save()


def resolve_output_dir(raw):
    """Where "//stitcher_bake/" really points. Relative paths are relative to the
    saved .blend; for an unsaved scene they go to Documents/stitcher_bake."""
    raw = raw or "//stitcher_bake/"
    if raw.startswith("//") and not bpy.data.filepath:
        rest = raw[2:].strip("/\\") or "stitcher_bake"
        return os.path.join(os.path.expanduser("~"), "Documents", rest)
    return os.path.abspath(bpy.path.abspath(raw))


def bake_object_steps(P, context, low, src, outdir, bk, sc, written, progress):
    """Generator: sets up one bake pass, yields its Cycles bake type, resumes after
    the pass finished. `progress(frac, text)` reports to the UI."""
    import numpy as np
    from mathutils import Vector
    from . import uv_pack
    if "stitcher_udim_tiles" not in low:
        uv_pack.pack_objects([low], "SINGLE", int(P.resolution))
    res = int(low.get("stitcher_uv_res", int(P.resolution)))
    tiles = [int(t) for t in low["stitcher_udim_tiles"]]
    me = low.data
    fp = _face_pattern(me)
    patterns = sorted(int(p) for p in np.unique(fp))
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    lpat = np.repeat(fp, lt)
    uvl = me.uv_layers.active
    orig_uv_name = uvl.name
    uv0 = np.empty(len(uvl.data) * 2, np.float64)
    uvl.data.foreach_get("uv", uv0)
    uv0 = uv0.reshape(-1, 2)
    ptile = {}
    for p in patterns:
        c = uv0[lpat == p].mean(0)
        ptile[p] = 1001 + int(math.floor(c[0])) + 10 * int(math.floor(c[1]))
    progress(0.0, f"{low.name}: preparing")
    highs = _split_pattern_objects(src, patterns)
    # Cycles re-syncs the whole scene for every pass. Hide everything that is not
    # part of this bake (the 500k-face source, other garments) so a pass is cheap.
    keep = {low.name} | {h.name for h in highs.values()}
    hidden = {}
    for o in bpy.data.objects:
        if o.name not in keep and not o.hide_render:
            hidden[o.name] = True
            o.hide_render = True
    bake_uv = me.uv_layers.new(name="_stitcher_bake_uv")
    old_mats = [s.material for s in low.material_slots]
    smooth0 = np.empty(len(me.polygons), bool)
    me.polygons.foreach_get("use_smooth", smooth0)
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    low.data.materials.clear()
    want = P.maps
    corners = [src.matrix_world @ Vector(c) for c in src.bound_box]
    bmn = [min(v[i] for v in corners) for i in range(3)]
    bmx = [max(v[i] for v in corners) for i in range(3)]
    normals_cache = {}
    bvhs = {}
    order = []
    if "BASECOLOR" in want and len(src.data.materials):
        order.append("BASECOLOR")
    if want & {"NORMAL", "CURVATURE", "CAVITY"}:
        order.append("NORMAL")
    for m in ("AO", "THICKNESS", "POSITION", "ID"):
        if m in want:
            order.append(m)
    # plan the passes so progress is meaningful
    radius = P.ray_distance + P.cage_extrusion + 0.005
    plan = {}
    for tile in tiles:
        plist = [p for p in patterns if ptile[p] == tile]
        plan[tile] = _conflict_batches(src, low, fp, plist, radius) if plist else []
    total = sum((1 if k == "ID" else len(plan[t])) for k in order for t in tiles) or 1
    done = 0
    try:
        bk.use_selected_to_active = True
        bk.cage_extrusion = P.cage_extrusion
        bk.max_ray_distance = P.ray_distance
        bk.margin = P.margin
        bk.use_clear = False
        bk.margin_type = "EXTEND"
        bk.normal_space = "TANGENT"
        for kind in order:
            float_img = kind == "NORMAL"
            emit_mat = None
            if kind == "BASECOLOR":
                bk.use_pass_direct = False
                bk.use_pass_indirect = False
                bk.use_pass_color = True
            if kind in ("THICKNESS", "POSITION"):
                emit_mat = _emission_material(kind, (bmn, bmx), P.thickness_distance, P.ao_samples)
                for h in highs.values():
                    h.data.materials.clear()
                    h.data.materials.append(emit_mat)
            if kind == "ID":
                _write_id_colors(low, fp)
                emit_mat = _id_material(low)
            for tile in tiles:
                img = bpy.data.images.new(f"_bake_{kind}_{tile}", res, res, alpha=True,
                                          float_buffer=float_img)
                img.generated_color = ((0.5, 0.5, 1.0, 0.0) if kind == "NORMAL" else
                                       (1.0, 1.0, 1.0, 0.0) if kind == "AO" else (0.0, 0.0, 0.0, 0.0))
                img.colorspace_settings.name = "sRGB" if kind in ("ID", "BASECOLOR") else "Non-Color"
                mat, _tex = _bake_target_material(img)
                low.data.materials.clear()
                low.data.materials.append(mat)
                sc.cycles.samples = P.ao_samples if kind == "AO" else P.samples
                off = np.array([(tile - 1001) % 10, (tile - 1001) // 10], np.float64)
                plist = [p for p in patterns if ptile[p] == tile]
                if kind == "ID":
                    buf = uv0 - off
                    buf[~np.isin(lpat, plist)] = -10.0
                    bake_uv.data.foreach_set("uv", buf.reshape(-1))
                    me.uv_layers.active = bake_uv
                    low.data.materials.clear()
                    low.data.materials.append(emit_mat)
                    low.data.materials.append(mat)
                    nt = emit_mat.node_tree
                    tex = nt.nodes.new("ShaderNodeTexImage")
                    tex.image = img
                    nt.nodes.active = tex
                    bk.use_selected_to_active = False
                    bpy.ops.object.select_all(action="DESELECT")
                    low.select_set(True)
                    context.view_layer.objects.active = low
                    progress(done / total, f"{low.name}: {NICE[kind]} {tile}")
                    yield "EMIT"
                    done += 1
                    bk.use_selected_to_active = True
                    low.data.materials.clear()
                    low.data.materials.append(mat)
                else:
                    for batch in plan[tile]:
                        buf = uv0 - off
                        buf[~np.isin(lpat, batch)] = -10.0
                        bake_uv.data.foreach_set("uv", buf.reshape(-1))
                        me.uv_layers.active = bake_uv
                        bpy.ops.object.select_all(action="DESELECT")
                        # occlusion maps: only the pattern itself may shade itself. Other layers of the
                        # garment (facings, linings, straps underneath) would put black blobs on it.
                        own_only = kind in ("AO", "THICKNESS") and not getattr(P, "layer_occlusion", False)
                        for q, h in highs.items():
                            h.hide_render = bool(own_only and q not in batch)
                        for p in batch:
                            highs[p].select_set(True)
                        low.select_set(True)
                        context.view_layer.objects.active = low
                        progress(done / total, f"{low.name}: {NICE[kind]} {tile} "
                                               f"({done + 1}/{total})")
                        yield {"NORMAL": "NORMAL", "AO": "AO", "BASECOLOR": "DIFFUSE"}.get(kind, "EMIT")
                        done += 1
                path = os.path.join(outdir, f"{low.name}_{NICE[kind]}.{tile}.png")
                if kind == "NORMAL":
                    px = np.empty(res * res * 4, np.float32)
                    img.pixels.foreach_get(px)
                    arr = px.reshape(res, res, 4).copy()
                    if P.clean_normals:
                        bad = (arr[..., 3] > 0.5) & (arr[..., 2] < 0.55)
                        arr[bad, 0] = arr[bad, 1] = 0.5
                        arr[bad, 2] = 1.0
                        img.pixels.foreach_set(arr.reshape(-1))
                    normals_cache[tile] = arr
                    if "NORMAL" in want:
                        sc.render.image_settings.color_depth = "16"
                        _save(img, path, sc)
                        written.append(path)
                else:
                    if kind == "BASECOLOR":
                        from mathutils.bvhtree import BVHTree
                        if not bvhs:
                            dg = context.evaluated_depsgraph_get()
                            for q, h in highs.items():
                                bvhs[q] = BVHTree.FromObject(h, dg)
                        px = np.empty(res * res * 4, np.float32)
                        img.pixels.foreach_get(px)
                        arr = px.reshape(res, res, 4)
                        try:
                            nfix = repair_basecolor(low, orig_uv_name, highs, bvhs, off, res, arr, plist)
                        except Exception as e:      # never lose the bake over the cosmetic repair
                            import traceback
                            traceback.print_exc()
                            print("Stitcher: Base Color hole repair skipped:", e)
                            nfix = 0
                        if nfix:
                            img.pixels.foreach_set(arr.reshape(-1))
                            if os.environ.get("STITCHER_PROFILE"):
                                print("   repaired %d missed texels" % nfix)
                    if kind == "AO" and getattr(P, "ao_floor", 0.0) > 0.0:
                        px = np.empty(res * res * 4, np.float32)
                        img.pixels.foreach_get(px)
                        arr = px.reshape(res, res, 4)
                        fl = float(P.ao_floor)
                        arr[..., :3] = fl + (1.0 - fl) * arr[..., :3]
                        img.pixels.foreach_set(arr.reshape(-1))
                    sc.render.image_settings.color_depth = "8"
                    _save(img, path, sc)
                    written.append(path)
                bpy.data.images.remove(img)
                bpy.data.materials.remove(mat)
            if emit_mat is not None:
                bpy.data.materials.remove(emit_mat)
        progress(0.97, f"{low.name}: writing derived maps")
        for tile, px in normals_cache.items():
            if not (want & {"CURVATURE", "CAVITY"}):
                break
            c, valid, _cover = _derive_curvature(px, P.curvature_strength)
            for kind in ("CURVATURE", "CAVITY"):
                if kind not in want:
                    continue
                if kind == "CURVATURE":
                    g = np.where(valid, 0.5 + 0.5 * c, 0.5)
                else:
                    g = np.where(valid, 1.0 - np.clip(-c, 0.0, 1.0), 1.0)
                out = np.empty((res, res, 4), np.float32)
                out[..., 0] = out[..., 1] = out[..., 2] = g
                out[..., 3] = 1.0
                img = bpy.data.images.new(f"_bake_{kind}_{tile}", res, res, alpha=True)
                img.colorspace_settings.name = "Non-Color"
                img.pixels.foreach_set(out.reshape(-1))
                sc.render.image_settings.color_depth = "8"
                path = os.path.join(outdir, f"{low.name}_{NICE[kind]}.{tile}.png")
                _save(img, path, sc)
                written.append(path)
                bpy.data.images.remove(img)
    finally:
        for nm in hidden:
            o = bpy.data.objects.get(nm)
            if o is not None:
                o.hide_render = False
        try:
            me.uv_layers.active = me.uv_layers[orig_uv_name]
            me.uv_layers.remove(me.uv_layers["_stitcher_bake_uv"])
        except Exception:
            pass
        me.polygons.foreach_set("use_smooth", smooth0)
        low.data.materials.clear()
        for m in old_mats:
            if m is not None:
                low.data.materials.append(m)
        for h in highs.values():
            mesh = h.data
            bpy.data.objects.remove(h)
            bpy.data.meshes.remove(mesh)


class _Job:
    """Everything a bake run needs, copied out of the operator so it can outlive it."""

    def __init__(self, P, objs, outdir, restore_edit):
        self.P, self.objs, self.outdir, self.restore_edit = P, objs, outdir, restore_edit
        self.written, self.problems = [], []
        self.n = max(1, len(objs))
        self.status = ""
        self.frac = 0.0

    def steps(self, context):
        sc = context.scene
        bk = sc.render.bake
        saved = dict(engine=sc.render.engine, depth=sc.render.image_settings.color_depth,
                     fmt=sc.render.image_settings.file_format, mode=sc.render.image_settings.color_mode,
                     samples=sc.cycles.samples, device=sc.cycles.device)
        saved_bake = {k: getattr(bk, k) for k in
                      ("margin", "use_selected_to_active", "cage_extrusion", "max_ray_distance",
                       "use_clear", "normal_space", "margin_type", "use_cage",
                       "use_pass_direct", "use_pass_indirect", "use_pass_color")}
        sel0 = [o for o in context.view_layer.objects if o.select_get()]
        act0 = context.view_layer.objects.active
        sc.render.engine = "CYCLES"
        sc.render.image_settings.file_format = "PNG"
        sc.cycles.device = _pick_device(sc, self.P.device)
        try:
            for i, ob in enumerate(self.objs):
                src = bpy.data.objects.get(ob["stitcher_source"])
                if src is None:
                    self.problems.append(f"{ob.name}: source garment missing")
                    continue

                def progress(f, text, i=i):
                    self.frac = (i + f) / self.n
                    self.status = text
                yield from bake_object_steps(self.P, context, ob, src, self.outdir, bk, sc,
                                             self.written, progress)
        finally:
            sc.render.engine = saved["engine"]
            sc.render.image_settings.color_depth = saved["depth"]
            sc.render.image_settings.file_format = saved["fmt"]
            sc.render.image_settings.color_mode = saved["mode"]
            sc.cycles.samples = saved["samples"]
            sc.cycles.device = saved["device"]
            for k, v in saved_bake.items():
                setattr(bk, k, v)
            try:
                bpy.ops.object.select_all(action="DESELECT")
                for o in sel0:
                    o.select_set(True)
                context.view_layer.objects.active = act0
            except Exception:
                pass


_JOB = [None]
_AFTER = [None]      # callable run once after the (async) bake job has ended


def _leave_edit_mode(context):
    """Baking needs Object Mode (the UV editor keeps meshes in Edit Mode)."""
    objs = [o for o in getattr(context, "objects_in_mode", []) if o.type == "MESH"]
    if not objs:
        return False
    if context.view_layer.objects.active not in objs:
        context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="OBJECT")
    return True


class STITCHER_OT_bake_maps(bpy.types.Operator):
    """Bake normal, AO, curvature, cavity, thickness, position and ID maps from the
    MD garment onto the retopo mesh (UDIM-ready PNGs). Runs in the background: the
    viewport stays usable and the status bar shows progress"""

    bl_idname = "stitcher.bake_maps"
    bl_label = "Bake Maps"
    bl_options = {"REGISTER"}

    maps: EnumProperty(
        name="Maps", options={"ENUM_FLAG"},
        items=MAP_ITEMS, default={"NORMAL", "AO", "CURVATURE", "THICKNESS", "ID", "BASECOLOR"})
    resolution: EnumProperty(
        name="Tile Size (if not packed)", default="2048",
        items=[(s, f"{s} px", "") for s in ("1024", "2048", "4096", "8192")],
        description="Used only if the UVs have not been packed yet (single 0-1 tile)")
    device: EnumProperty(
        name="Device", default="AUTO",
        items=[("AUTO", "Auto", "GPU if one is enabled in Preferences > System, else CPU"),
               ("CPU", "CPU", ""), ("GPU", "GPU", "Needs a GPU enabled in Preferences > System")])
    samples: IntProperty(name="Samples", default=8, min=1, max=512,
                         description="Cycles samples for normal / ID / position")
    ao_samples: IntProperty(name="AO Samples", default=64, min=4, max=1024)
    ray_distance: FloatProperty(
        name="Ray Distance", default=0.01, min=0.001, max=1.0, unit="LENGTH",
        description="How far rays search for the detailed surface (only that pattern's own layer is hit)")
    cage_extrusion: FloatProperty(
        name="Cage", default=0.004, min=0.0, max=1.0, unit="LENGTH",
        description="How far the cage is pushed out from the retopo surface")
    thickness_distance: FloatProperty(name="Thickness Distance", default=0.05, min=0.002, max=1.0,
                                      unit="LENGTH")
    curvature_strength: FloatProperty(name="Curvature Strength", default=1.0, min=0.1, max=4.0)
    clean_normals: BoolProperty(
        name="Flatten Bad Normals", default=True,
        description="Where rays missed (very tight folds) or hit the far side of a fold, write a flat "
                    "normal instead of garbage")
    ao_floor: FloatProperty(
        name="AO Darkest", default=0.25, min=0.0, max=1.0,
        description="Lift pure black AO to this level (0 = leave as baked)")
    layer_occlusion: BoolProperty(
        name="Occlusion from Other Layers", default=False,
        description="AO / thickness also see the other garment layers (facings, linings). Off gives clean "
                    "maps; on darkens whatever is underneath another piece")
    margin: IntProperty(name="Margin (px)", default=4, min=0, max=32,
                        description="Edge padding; keep below half the UV packing padding")

    @classmethod
    def poll(cls, context):
        return any(o.type == "MESH" and "stitcher_source" in o for o in context.selected_objects)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=380)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "maps")
        col.prop(context.scene, "stitcher_bake_dir")
        col.label(text="-> " + resolve_output_dir(context.scene.stitcher_bake_dir), icon="FILE_FOLDER")
        col.prop(self, "resolution")
        col.prop(self, "device")
        col.prop(self, "ray_distance")
        col.prop(self, "cage_extrusion")
        col.prop(self, "samples")
        col.prop(self, "ao_samples")
        col.prop(self, "thickness_distance")
        col.prop(self, "curvature_strength")
        col.prop(self, "clean_normals")
        col.prop(self, "ao_floor")
        col.prop(self, "layer_occlusion")
        col.prop(self, "margin")

    def execute(self, context):
        import types
        was_edit = _leave_edit_mode(context)
        objs = sorted((o for o in context.selected_objects
                       if o.type == "MESH" and "stitcher_source" in o), key=lambda o: o.name)
        outdir = resolve_output_dir(context.scene.stitcher_bake_dir)
        try:
            os.makedirs(outdir, exist_ok=True)
            probe = os.path.join(outdir, ".stitcher_write_test")
            with open(probe, "w") as f:
                f.write("ok")
            os.remove(probe)
        except OSError as e:
            self.report({"ERROR"}, f"Cannot write to '{outdir}' ({e}). Set another Output Folder "
                                   "in the Stitcher panel.")
            return {"CANCELLED"}
        P = types.SimpleNamespace(**{k: getattr(self, k) for k in (
            "maps", "resolution", "device", "samples", "ao_samples", "ray_distance",
            "cage_extrusion", "thickness_distance", "curvature_strength", "clean_normals", "margin",
            "layer_occlusion", "ao_floor")})
        P.maps = set(P.maps)
        job = _Job(P, objs, outdir, was_edit)
        if bpy.app.background or context.window is None:
            # headless / scripted: run the passes one after another
            import time as _t
            _t0 = _t.time()
            for btype in job.steps(context):
                _t1 = _t.time()
                bpy.ops.object.bake(type=btype)
                if os.environ.get("STITCHER_PROFILE"):
                    print("   bake pass %s %.2fs (since start %.1fs)" % (btype, _t.time() - _t1, _t.time() - _t0))
            return self._finish(self, job)
        _JOB[0] = job
        bpy.ops.stitcher.bake_modal("INVOKE_DEFAULT")
        return {"FINISHED"}

    @staticmethod
    def _finish(op, job, report=None):
        rep = report or op.report
        if job.problems:
            rep({"WARNING"}, "; ".join(job.problems))
        rep({"INFO"}, f"Baked {len(job.written)} texture file(s) into {job.outdir}")
        return {"FINISHED"} if job.written else {"CANCELLED"}


class STITCHER_OT_bake_modal(bpy.types.Operator):
    """Runs the baking passes one after another as background jobs"""
    bl_idname = "stitcher.bake_modal"
    bl_label = "Baking Maps"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        self.job = _JOB[0]
        if self.job is None:
            return {"CANCELLED"}
        self.gen = self.job.steps(context)
        self.cancel_req = False
        self.started = False
        wm = context.window_manager
        wm.progress_begin(0, 1000)
        self.timer = wm.event_timer_add(0.25, window=context.window)
        wm.modal_handler_add(self)
        self.report({"INFO"}, "Baking maps... (Esc to cancel after the current pass)")
        return {"RUNNING_MODAL"}

    def _end(self, context, why=None):
        wm = context.window_manager
        wm.event_timer_remove(self.timer)
        wm.progress_end()
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass
        try:
            self.gen.close()
        except Exception:
            pass
        job = self.job
        _JOB[0] = None
        if job.restore_edit:
            try:
                bpy.ops.object.mode_set(mode="EDIT")
            except Exception:
                pass
        if why:
            self.report({"WARNING"}, why)
        STITCHER_OT_bake_maps._finish(self, job)
        after, _AFTER[0] = _AFTER[0], None
        if after is not None:
            try:
                after(context, job)
            except Exception as e:
                self.report({"WARNING"}, f"Follow-up step failed: {e}")
        return {"FINISHED"}

    def modal(self, context, event):
        if event.type == "ESC":
            self.cancel_req = True
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        wm = context.window_manager
        wm.progress_update(int(self.job.frac * 1000))
        try:
            context.workspace.status_text_set(f"Stitcher bake: {self.job.status}   (Esc = cancel)")
        except Exception:
            pass
        if bpy.app.is_job_running("OBJECT_BAKE"):
            return {"RUNNING_MODAL"}
        if self.cancel_req:
            return self._end(context, "Baking cancelled")
        try:
            btype = next(self.gen)
        except StopIteration:
            return self._end(context)
        except Exception as e:
            self.job.problems.append(str(e))
            return self._end(context, f"Bake failed: {e}")
        try:
            bpy.ops.object.bake("INVOKE_DEFAULT", type=btype)
        except Exception:
            try:
                bpy.ops.object.bake(type=btype)       # blocking fallback
            except Exception as e:
                self.job.problems.append(str(e))
                return self._end(context, f"Bake failed: {e}")
        return {"RUNNING_MODAL"}


def register():
    bpy.types.Scene.stitcher_bake_dir = StringProperty(
        name="Bake Folder", subtype="DIR_PATH", default="//stitcher_bake/",
        description="Where baked maps are written. '//' means next to the saved .blend file "
                    "(for an unsaved scene: Documents/stitcher_bake)")
    bpy.utils.register_class(STITCHER_OT_bake_maps)
    bpy.utils.register_class(STITCHER_OT_bake_modal)


def unregister():
    bpy.utils.unregister_class(STITCHER_OT_bake_modal)
    bpy.utils.unregister_class(STITCHER_OT_bake_maps)
    del bpy.types.Scene.stitcher_bake_dir
