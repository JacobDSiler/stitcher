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

from .. import jobs
from ..fabrics import UV_NAME
from ..reg import safe_register_classes, safe_unregister_classes

MAP_ITEMS = [
    ("NORMAL", "Normal", "Tangent-space normal map: wrinkles and folds of the MD drape"),
    ("AO", "Ambient Occlusion", "Occlusion from the detailed garment"),
    ("CURVATURE", "Curvature", "Convex/concave map derived from the baked normals (0.5 = flat)"),
    ("CAVITY", "Cavity", "Concave-only creases, derived from the baked normals"),
    ("THICKNESS", "Thickness", "Local thickness / depth of folds (inside-AO)"),
    ("POSITION", "Position", "Object-space position, normalised to the garment bounds"),
    ("ID", "Pattern ID", "Flat colour per MD pattern piece, for masks"),
    ("BASECOLOR", "Base Color", "The MD fabric textures / colours baked onto the new UVs"),
    ("ROUGHNESS", "Roughness", "From the MD fabrics"),
    ("METALLIC", "Metallic", "From the MD fabrics. Skipped when nothing is metal"),
    ("OPACITY", "Opacity", "Lace, mesh and sheer fabrics. Skipped when everything is solid"),
]
# Which shader input a fabric map is read from
FABRIC_MAPS = {"BASECOLOR": "Base Color", "ROUGHNESS": "Roughness", "METALLIC": "Metallic", "OPACITY": "Alpha"}
SURFACE = ("ROUGHNESS", "METALLIC", "OPACITY")
NICE = {"NORMAL": "Normal", "AO": "AO", "CURVATURE": "Curvature", "CAVITY": "Cavity",
        "THICKNESS": "Thickness", "POSITION": "Position", "ID": "ID", "BASECOLOR": "BaseColor",
        "ROUGHNESS": "Roughness", "METALLIC": "Metallic", "OPACITY": "Opacity"}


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
        m.polygons.foreach_set("use_smooth", np.ones(len(sel), bool))
        m.update()
        if UV_NAME in me.uv_layers and len(me.materials):
            fu = np.empty(len(me.loops) * 2, np.float64)
            me.uv_layers[UV_NAME].data.foreach_get("uv", fu)
            fu = fu.reshape(-1, 2)
            loops = np.concatenate([np.arange(ls[i], ls[i] + lt[i]) for i in sel])
            nu = m.uv_layers.new(name=UV_NAME)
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


def _make_sampler(mat, kind):
    """points on the cloth -> (n, 3) values of one fabric map, as stored in the image.

    Reads the materials ``fabrics.make_material`` builds: a texture labelled
    with its kind, placed by a mapping node, maybe tinted."""
    import numpy as np
    flat = np.array([0.5, 0.5, 0.5])
    nodes = mat.node_tree.nodes if mat is not None and mat.use_nodes else ()
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return lambda uv: np.tile(flat, (len(uv), 1))
    socket = bsdf.inputs[FABRIC_MAPS[kind]]
    if kind == "BASECOLOR":
        flat = np.array([_srgb_encode(c) for c in socket.default_value[:3]])
    else:
        flat = np.full(3, float(socket.default_value))
    label = {"BASECOLOR": "Color"}.get(kind, kind.title())
    tex = next((n for n in nodes if n.type == "TEX_IMAGE" and n.label == label and n.image), None)
    channel = None
    if tex is None and kind == "OPACITY" and socket.is_linked:  # alpha of the color texture
        tex, channel = next((n for n in nodes if n.type == "TEX_IMAGE" and n.label == "Color"), None), 3
    if tex is None or not socket.is_linked or tex.image.size[0] == 0:
        return lambda uv: np.tile(flat, (len(uv), 1))
    w, h = tex.image.size
    px = np.empty(w * h * 4, np.float32)
    tex.image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    px = px[..., :3] if channel is None else np.repeat(px[..., channel:channel + 1], 3, axis=2)
    place = tex.inputs["Vector"].links[0].from_node if tex.inputs["Vector"].is_linked else None
    offset, angle, size = np.zeros(2), 0.0, np.ones(2)
    if place is not None and place.type == "MAPPING":
        offset = np.array(place.inputs["Location"].default_value[:2])
        angle = place.inputs["Rotation"].default_value[2]
        size = np.array(place.inputs["Scale"].default_value[:2])
    tint = np.ones(3)
    first = socket.links[0].from_node
    if first.type == "MIX":
        tint = np.array([_srgb_encode(c) for c in first.inputs[7].default_value[:3]])
    elif first.type == "MATH":
        tint = np.full(3, first.inputs[1].default_value)
    c, s_ = math.cos(angle), math.sin(angle)
    turn = np.array([[c, s_], [-s_, c]])

    def sample(uv):
        q = ((np.asarray(uv) - offset) @ turn.T) / size
        x, y = q[:, 0] * w - 0.5, q[:, 1] * h - 0.5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = (x - x0)[:, None], (y - y0)[:, None]
        return ((px[y0 % h, x0 % w] * (1 - fx) + px[y0 % h, (x0 + 1) % w] * fx) * (1 - fy)
                + (px[(y0 + 1) % h, x0 % w] * (1 - fx) + px[(y0 + 1) % h, (x0 + 1) % w] * fx) * fy) * tint
    return sample


def texel_places(low, orig_uv_name, highs, tile_off, res, plist, missing):
    """Where on the detailed cloth each unbaked texel belongs.

    Returns (rows, columns, pattern, material index, cloth coordinates)."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    me = low.data
    uv = np.empty(len(me.loops) * 2, np.float64)
    me.uv_layers[orig_uv_name].data.foreach_get("uv", uv)
    uv = (uv.reshape(-1, 2) - np.asarray(tile_off, np.float64)) * res
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tl = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tl)
    tl = tl.reshape(-1, 3)
    tv = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("vertices", tv)
    tv = tv.reshape(-1, 3)
    tp = np.empty(nt, np.int32)
    me.loop_triangles.foreach_get("polygon_index", tp)
    tpat = _face_pattern(me)[tp]
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    out = []
    todo = missing.copy()
    for p in plist:
        rows, cols, spots = [], [], []
        for t in np.nonzero(tpat == p)[0]:
            a, b, c = uv[tl[t]]
            x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1, res)
            if x1 <= x0 or y1 <= y0:
                continue
            ys, xs = np.nonzero(todo[y0:y1, x0:x1])
            if not len(ys):
                continue
            gx, gy = xs + x0 + 0.5, ys + y0 + 0.5
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-12:
                continue
            u = ((gx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (gy - a[1])) / det
            v = ((b[0] - a[0]) * (gy - a[1]) - (gx - a[0]) * (b[1] - a[1])) / det
            ok = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            if not ok.any():
                continue
            A, B, C = co[tv[t]]
            u, v, ys, xs = u[ok, None], v[ok, None], ys[ok] + y0, xs[ok] + x0
            todo[ys, xs] = False
            rows.append(ys)
            cols.append(xs)
            spots.append((1 - u - v) * A + u * B + v * C)
        h = highs.get(p)
        if not rows or h is None:
            continue
        rows, cols, spots = map(np.concatenate, (rows, cols, spots))
        hm = h.data
        hv = np.empty(len(hm.vertices) * 3, np.float64)
        hm.vertices.foreach_get("co", hv)
        hv = hv.reshape(-1, 3)
        hf = np.empty(len(hm.polygons) * 3, np.int32)
        hm.polygons.foreach_get("vertices", hf)
        hf = hf.reshape(-1, 3)
        huv = np.zeros((len(hf) * 3, 2))
        if UV_NAME in hm.uv_layers:
            buf = np.empty(len(hm.loops) * 2, np.float32)
            hm.uv_layers[UV_NAME].data.foreach_get("uv", buf)
            huv = buf.reshape(-1, 2).astype(np.float64)
        hmat = np.zeros(len(hf), np.int32)
        hm.polygons.foreach_get("material_index", hmat)
        tree = BVHTree.FromPolygons(hv.tolist(), hf.tolist(), epsilon=0.0)
        # low and high share one object space
        hits = [tree.find_nearest(q) for q in spots.tolist()]
        good = np.array([hit[2] is not None for hit in hits])
        if not good.any():
            continue
        face = np.array([hit[2] for hit in hits if hit[2] is not None])
        at = np.array([hit[0] for hit in hits if hit[2] is not None])
        A, B, C = hv[hf[face, 0]], hv[hf[face, 1]], hv[hf[face, 2]]
        v0, v1, v2 = B - A, C - A, at - A
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-24)
        v_ = ((d11 * d20 - d01 * d21) / den)[:, None]
        w_ = ((d00 * d21 - d01 * d20) / den)[:, None]
        cloth = (1 - v_ - w_) * huv[face * 3] + v_ * huv[face * 3 + 1] + w_ * huv[face * 3 + 2]
        out.append((rows[good], cols[good], p, hmat[face], cloth))
    return out


def fill_missing(px, places, materials, kind, samplers):
    """Give texels the bake missed their fabric value. Returns how many."""
    import numpy as np
    count = 0
    for rows, cols, _p, mats, cloth in places:
        for m in np.unique(mats).tolist():
            key = (kind, m)
            if key not in samplers:
                samplers[key] = _make_sampler(materials[m] if m < len(materials) else None, kind)
            sel = mats == m
            px[rows[sel], cols[sel], :3] = samplers[key](cloth[sel])
            px[rows[sel], cols[sel], 3] = 1.0
            count += int(sel.sum())
    return count


def even_values(source):
    """{map: value} for fabric values that are the same on the whole garment.

    Those need no texture."""
    if source is None:
        return {}
    used = {p.material_index for p in source.data.polygons}
    out = {}
    for kind in ("ROUGHNESS", "METALLIC", "OPACITY"):
        values = set()
        for i in used:
            mat = source.data.materials[i] if i < len(source.data.materials) else None
            shader = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) \
                if mat is not None and mat.use_nodes else None
            socket = shader.inputs[FABRIC_MAPS[kind]] if shader else None
            values.add(None if socket is None or socket.is_linked else round(float(socket.default_value), 3))
        if len(values) == 1 and None not in values:
            out[kind] = values.pop()
    return out


def _glow_materials(materials, kind):
    """Copies of the fabrics that emit one of their own inputs, so that map can
    be baked by itself. (A metal has no diffuse color to bake.)"""
    copies = []
    for mat in materials:
        copy = mat.copy() if mat is not None else bpy.data.materials.new("_bake_glow")
        copy.name = "_bake_glow"
        copy.use_nodes = True
        nt = copy.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if bsdf is not None and out is not None:
            glow = nt.nodes.new("ShaderNodeEmission")
            if kind == "SURFACE":  # three maps in one pass: red, green and blue
                both = nt.nodes.new("ShaderNodeCombineColor")
                for k, channel in enumerate(SURFACE):
                    socket = bsdf.inputs[FABRIC_MAPS[channel]]
                    if socket.is_linked:
                        nt.links.new(socket.links[0].from_socket, both.inputs[k])
                    else:
                        both.inputs[k].default_value = socket.default_value
                nt.links.new(both.outputs[0], glow.inputs["Color"])
                nt.links.new(glow.outputs["Emission"], out.inputs["Surface"])
                copies.append(copy)
                continue
            socket = bsdf.inputs[FABRIC_MAPS[kind]]
            if socket.is_linked:
                nt.links.new(socket.links[0].from_socket, glow.inputs["Color"])
            else:
                value = socket.default_value
                glow.inputs["Color"].default_value = (
                    tuple(value) if kind == "BASECOLOR" else (value, value, value, 1.0))
            nt.links.new(glow.outputs["Emission"], out.inputs["Surface"])
        copies.append(copy)
    return copies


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


def _spread_low(low, fp, shift):
    """A copy of the retopo with its patterns moved apart, looking the same.

    With nothing near each pattern but its own detail, one pass can bake them
    all. Corner normals are copied, so seams shade exactly as on the garment.
    ``shift`` is {pattern: offset}."""
    import numpy as np
    me = low.data
    nl = len(me.loops)
    if hasattr(me, "calc_normals_split"):  # before 4.1
        me.calc_normals_split()
        normals = np.empty(nl * 3, np.float32)
        me.loops.foreach_get("normal", normals)
    else:
        normals = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get("vector", normals)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    lv = np.empty(nl, np.int64)
    me.loops.foreach_get("vertex_index", lv)
    lp = np.repeat(fp, lt).astype(np.int64)
    _, first, corner = np.unique(lv * (int(fp.max()) + 1) + lp, return_index=True, return_inverse=True)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)[lv[first]] + np.array([shift[int(p)] for p in lp[first]])
    ends = np.cumsum(lt)
    corner = corner.reshape(-1).tolist()
    mesh = bpy.data.meshes.new("_bake_low")
    mesh.from_pydata(co.tolist(), [], [corner[e - t:e] for e, t in zip(ends.tolist(), lt.tolist())])
    mesh.polygons.foreach_set("use_smooth", np.ones(len(lt), bool))
    if hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.pi
    mesh.normals_split_custom_set(normals.reshape(-1, 3).tolist())
    mesh.uv_layers.new(name="_stitcher_bake_uv")
    ob = bpy.data.objects.new("_bake_low", mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = low.matrix_world
    return ob


def _softened(materials, per_metre):
    """Copies of the fabrics with their textures shrunk to the bake's own detail.

    A weave finer than one baked texel would otherwise turn into moire.
    Returns (materials, images to delete afterwards)."""
    copies, images = [], {}
    for mat in materials:
        copy = mat.copy() if mat is not None else None
        copies.append(copy)
        if copy is None or not copy.use_nodes:
            continue
        copy.name = "_bake_soft"
        for node in copy.node_tree.nodes:
            if node.type != "TEX_IMAGE" or node.image is None or not node.inputs["Vector"].is_linked:
                continue
            place = node.inputs["Vector"].links[0].from_node
            if place.type != "MAPPING":
                continue
            size = [max(place.inputs["Scale"].default_value[k], 1e-6) for k in (0, 1)]
            have = tuple(node.image.size)
            want = tuple(max(1, min(have[k], round(size[k] * per_metre))) for k in (0, 1))
            if not have[0] or (want[0] * 1.3 > have[0] and want[1] * 1.3 > have[1]):
                continue
            key = (node.image.name, want)
            if key not in images:
                small = images[key] = node.image.copy()
                small.name = "_bake_small"
                small.scale(*want)
            node.image = images[key]
    return copies, list(images.values())


def _spread_high(src, shift):
    """The detailed garment as one object, its patterns moved apart the same way.

    One object matters: Blender tests every texel against every object."""
    import numpy as np
    me = src.data
    F = np.empty(len(me.polygons) * 3, np.int64)
    me.polygons.foreach_get("vertices", F)
    F = F.reshape(-1, 3)
    fp = _face_pattern(me).astype(np.int64)
    sel = np.nonzero(np.isin(fp, list(shift)))[0]
    F, owner = F[sel], np.repeat(fp[sel], 3)
    n = len(me.vertices)
    _, first, corner = np.unique(owner * n + F.reshape(-1), return_index=True, return_inverse=True)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    table = np.zeros((int(fp.max()) + 1, 3))
    for p, offset in shift.items():
        table[p] = offset
    co = co.reshape(-1, 3)[F.reshape(-1)[first]] + table[owner[first]]
    mesh = bpy.data.meshes.new("_bake_high")
    mesh.vertices.add(len(co))
    mesh.vertices.foreach_set("co", co.astype(np.float32).reshape(-1))
    mesh.loops.add(len(F) * 3)
    mesh.loops.foreach_set("vertex_index", corner.reshape(-1).astype(np.int32))
    mesh.polygons.add(len(F))
    mesh.polygons.foreach_set("loop_start", np.arange(0, len(F) * 3, 3, dtype=np.int32))
    try:
        mesh.polygons.foreach_set("loop_total", np.full(len(F), 3, np.int32))
    except (AttributeError, TypeError, RuntimeError):
        pass  # worked out from loop_start in newer versions
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    if UV_NAME in me.uv_layers:
        uv = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers[UV_NAME].data.foreach_get("uv", uv)
        loops = (sel[:, None] * 3 + np.arange(3)).reshape(-1)
        mesh.uv_layers.new(name=UV_NAME).data.foreach_set("uv", uv.reshape(-1, 2)[loops].reshape(-1))
    for mat in me.materials:
        mesh.materials.append(mat)
    index = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", index)
    mesh.polygons.foreach_set("material_index", index[sel])
    ob = bpy.data.objects.new("_bake_high", mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = src.matrix_world
    return ob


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
    places = {}
    samplers = {}
    source_mats = list(src.data.materials)
    varied = [k for k in SURFACE if k in want and k not in even_values(src)] if source_mats else []
    order = ["BASECOLOR"] if "BASECOLOR" in want and source_mats else []
    if varied:
        order.append("SURFACE")
    if want & {"NORMAL", "CURVATURE", "CAVITY"}:
        order.append("NORMAL")
    for m in ("AO", "THICKNESS", "POSITION", "ID"):
        if m in want:
            order.append(m)
    # Patterns lie on top of each other. Maps that only concern a pattern
    # itself are baked with the patterns moved well apart, all in one pass.
    together = {"POSITION"} | ({"AO", "THICKNESS"} if getattr(P, "layer_occlusion", False) else set())
    room = 2.0 * max(low.dimensions) / max(min(abs(v) for v in low.matrix_world.to_scale()), 1e-6)
    side = math.ceil(len(patterns) ** (1 / 3))
    shift = {p: np.array([i % side, i // side % side, i // side // side]) * room
             for i, p in enumerate(patterns)}
    # baked texels per metre of cloth, and the usual length of a retopo edge
    tri = uv0[np.cumsum(lt)[:, None] - lt[:, None] + np.arange(3)]
    u, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    flat = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() * np.where(lt == 4, 2, 1).mean() / 2
    size = np.empty(len(lt))
    me.polygons.foreach_get("area", size)
    per_metre = res * math.sqrt(flat / max(size.sum(), 1e-12))
    edge = math.sqrt(size.sum() / len(lt))
    source_mats, small_images = _softened(source_mats, per_metre)
    apart = _spread_low(low, fp, shift)
    detail = _spread_high(src, shift)
    # plan the passes so progress is meaningful
    radius = P.ray_distance + P.cage_extrusion + 0.005
    plan = {}
    for tile in tiles:
        plist = [p for p in patterns if ptile[p] == tile]
        needs = plist and any(k in together for k in order)
        plan[tile] = _conflict_batches(src, low, fp, plist, radius) if needs else []
    total = sum(len(plan[t]) if k in together else 1 for k in order for t in tiles) or 1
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
            glow = _glow_materials(source_mats, kind) if kind in ("BASECOLOR", "SURFACE") else []
            if glow:
                for h in (detail, *highs.values()):
                    for i, m in enumerate(glow):
                        h.data.materials[i] = m
            if kind not in ("BASECOLOR", "SURFACE") and source_mats:
                for h in (detail, *highs.values()):
                    for i, m in enumerate(source_mats):
                        h.data.materials[i] = m
            if kind in ("THICKNESS", "POSITION"):
                emit_mat = _emission_material(kind, (bmn, bmx), P.thickness_distance, P.ao_samples)
                for h in (detail, *highs.values()):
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
                    low.hide_render = False
                    apart.hide_render = detail.hide_render = True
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
                    spread = kind not in together
                    target = apart if spread else low
                    target.data.materials.clear()
                    target.data.materials.append(mat)
                    low.hide_render = spread
                    apart.hide_render = detail.hide_render = not spread
                    # Folds between two retopo points can be deep. With the
                    # patterns apart, a longer reach cannot hit another layer
                    bk.cage_extrusion = max(P.cage_extrusion, 0.5 * edge) if spread else P.cage_extrusion
                    bk.max_ray_distance = max(P.ray_distance, 1.5 * edge) if spread else P.ray_distance
                    for batch in [plist] if spread else plan[tile]:
                        buf = uv0 - off
                        buf[~np.isin(lpat, batch)] = -10.0
                        target.data.uv_layers["_stitcher_bake_uv"].data.foreach_set("uv", buf.reshape(-1))
                        target.data.uv_layers.active = target.data.uv_layers["_stitcher_bake_uv"]
                        bpy.ops.object.select_all(action="DESELECT")
                        # occlusion maps: only the pattern itself may shade itself. Other layers of the
                        # garment (facings, linings, straps underneath) would put black blobs on it.
                        for h in highs.values():
                            h.hide_render = spread
                        for h in [detail] if spread else [highs[p] for p in batch]:
                            h.select_set(True)
                        target.select_set(True)
                        context.view_layer.objects.active = target
                        progress(done / total, f"{low.name}: {NICE.get(kind, 'Surface')} "
                                               f"({done + 1}/{total})")
                        yield {"NORMAL": "NORMAL", "AO": "AO"}.get(kind, "EMIT")
                        done += 1
                path = os.path.join(outdir, f"{low.name}_{NICE.get(kind)}.{tile}.png")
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
                    if glow:
                        px = np.empty(res * res * 4, np.float32)
                        img.pixels.foreach_get(px)
                        arr = px.reshape(res, res, 4)
                        try:
                            if tile not in places:
                                places[tile] = texel_places(
                                    low, orig_uv_name, highs, off, res, plist, arr[..., 3] < 0.5)
                            nfix = 0 if kind == "SURFACE" else fill_missing(arr, places[tile], source_mats, kind, samplers)
                        except Exception as e:      # never lose the bake over the cosmetic repair
                            import traceback
                            traceback.print_exc()
                            print("Stitcher: filling missed texels skipped:", e)
                            nfix = 0
                        if nfix:
                            img.pixels.foreach_set(arr.reshape(-1))
                            if os.environ.get("STITCHER_PROFILE"):
                                print("   repaired %d missed texels" % nfix)
                    if kind == "SURFACE":
                        sc.render.image_settings.color_depth = "8"
                        for k in varied:
                            one = arr.copy()
                            one[..., :3] = arr[..., SURFACE.index(k), None]
                            try:
                                fill_missing(one, places.get(tile, ()), source_mats, k, samplers)
                            except Exception:
                                import traceback
                                traceback.print_exc()
                            img.pixels.foreach_set(one.reshape(-1))
                            path = os.path.join(outdir, f"{low.name}_{NICE[k]}.{tile}.png")
                            _save(img, path, sc)
                            written.append(path)
                        bpy.data.images.remove(img)
                        bpy.data.materials.remove(mat)
                        continue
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
            for m in glow:
                bpy.data.materials.remove(m)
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
        low.hide_render = False
        for o in (apart, detail):
            mesh = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(mesh)
        for m in source_mats:
            if m is not None:
                bpy.data.materials.remove(m)
        for i in small_images:
            bpy.data.images.remove(i)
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
                # The bake is for the garment itself; its finish gets its part afterwards
                from . import add_finish
                finish = add_finish.modifier_of(ob)
                shown = finish and (finish.show_viewport, finish.show_render)
                if finish:
                    finish.show_viewport = finish.show_render = False
                try:
                    yield from bake_object_steps(self.P, context, ob, src, self.outdir, bk, sc,
                                                 self.written, progress)
                finally:
                    if finish:
                        finish.show_viewport, finish.show_render = shown
                progress(0.99, f"{ob.name}: edges and inside")
                finish_maps(ob, self.outdir, self.P.margin)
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


def _finish_texels(ob, res, tiles):
    """Where the texels of the edges and the inside get their picture from.

    Edges carry on from their pattern as if mirrored at the border, and the inside is
    the back of the outside. Returns {tile: (rows, columns, source tile, source x, y,
    how a slope there turns)}, or nothing if there is no finish with UVs of its own."""
    import numpy as np
    from .. import finish
    from . import add_finish
    settings = ob.stitcher_finish
    inner = add_finish._own_inside(ob) if settings.inside != "NONE" else None
    if add_finish.modifier_of(ob) is None or (settings.edge_uv == "SHARED" and inner is None):
        return {}
    look = add_finish.look_of(ob)
    _thin, done = add_finish.work_out(ob, look, inner)
    look.edge_uv = "SHARED"
    _thin, back = add_finish.work_out(ob, look, None)
    total = np.array([len(f) for f in done.faces])
    start = np.cumsum(total) - total
    own = (done.part != finish.OUTER) & ((done.part == finish.INNER) if settings.edge_uv == "SHARED" else True)
    if inner is None:
        own &= done.part != finish.INNER
    out = {t: [] for t in tiles}
    for f in np.nonzero(own)[0].tolist():
        for k in range(1, total[f] - 1):
            c = [start[f], start[f] + k, start[f] + k + 1]
            to, source = done.uv[c], back.uv[c]
            u, v = np.floor(to.mean(0)).astype(int)
            tile = 1001 + u + 10 * v
            if tile not in out:
                continue
            q = (to - (u, v)) * res
            D = np.stack([q[1] - q[0], q[2] - q[0]], 1)
            det = D[0, 0] * D[1, 1] - D[0, 1] * D[1, 0]
            if abs(det) < 1e-9:
                continue
            x0, y0 = np.maximum(np.floor(q.min(0) - 0.5).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(q.max(0) + 0.5).astype(int), res)
            if x1 <= x0 or y1 <= y0:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1]
            px, py = gx.reshape(-1) + 0.5 - q[0, 0], gy.reshape(-1) + 0.5 - q[0, 1]
            a = (px * D[1, 1] - py * D[0, 1]) / det
            b = (py * D[0, 0] - px * D[1, 0]) / det
            slack = 0.6 / max(abs(det) ** 0.5, 1.0)  # cover the texels on its border too
            ok = (a >= -slack) & (b >= -slack) & (a + b <= 1 + slack)
            if not ok.any():
                continue
            a, b = np.clip(a[ok], 0, 1), np.clip(b[ok], 0, 1)
            S = np.stack([source[1] - source[0], source[2] - source[0]], 1) * res
            J = S @ np.array([[D[1, 1], -D[0, 1]], [-D[1, 0], D[0, 0]]]) / det
            size = abs(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]) ** 0.5
            J = (J.T / max(size, 1e-9)) * (-1 if done.part[f] == finish.INNER else 1)
            at = source[0] * res + a[:, None] * S[:, 0] + b[:, None] * S[:, 1]
            n = int(ok.sum())
            out[tile].append((gy.reshape(-1)[ok], gx.reshape(-1)[ok], at, np.tile(J.reshape(-1), (n, 1))))
    return {t: [np.concatenate(x) for x in zip(*parts)] for t, parts in out.items() if parts}


def _grow(px, filled, steps):
    """Spread texels outwards a little, so that nothing bleeds in at a distance."""
    import numpy as np
    for _ in range(steps):
        total, count = np.zeros_like(px), np.zeros(filled.shape, np.float32)
        for axis, way in ((0, 1), (0, -1), (1, 1), (1, -1)):
            near = np.roll(filled, way, axis)
            total += np.roll(px, way, axis) * near[..., None]
            count += near
        new = ~filled & (count > 0)
        if not new.any():
            break
        px[new] = total[new] / count[new][:, None]
        filled |= new


def finish_maps(ob, outdir, margin=8):
    """Give the edges and the inside of a finished garment their part of the baked maps.
    Returns how many files were changed."""
    import numpy as np
    tiles = [int(t) for t in ob.get("stitcher_udim_tiles", [1001])]
    res = int(ob.get("stitcher_uv_res", 0))
    if not res:
        return 0
    where = _finish_texels(ob, res, tiles)
    if not where:
        return 0
    me = ob.data
    changed = 0
    # texels of the patterns themselves
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2).astype(np.float64)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    start = np.cumsum(lt) - lt
    covered = {}
    for tile in tiles:
        off = np.array([(tile - 1001) % 10, (tile - 1001) // 10])
        mask = np.zeros((res, res), bool)
        q = (uv - off) * res
        for s, n in zip(start.tolist(), lt.tolist()):
            for k in range(1, n - 1):
                a, b, c = q[s], q[s + k], q[s + k + 1]
                x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0)
                x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int), res)
                if x1 <= x0 or y1 <= y0:
                    continue
                gx, gy = np.arange(x0, x1) + 0.5, np.arange(y0, y1)[:, None] + 0.5
                det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
                if abs(det) < 1e-12:
                    continue
                u = ((gx - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (gy - a[1])) / det
                v = ((b[0] - a[0]) * (gy - a[1]) - (gx - a[0]) * (b[1] - a[1])) / det
                mask[y0:y1, x0:x1] |= (u >= 0) & (v >= 0) & (u + v <= 1)
        covered[tile] = mask
    for kind, nice in NICE.items():
        paths = {t: os.path.join(outdir, f"{ob.name}_{nice}.{t}.png") for t in tiles}
        if not all(os.path.isfile(p) for p in paths.values()):
            continue
        images, pixels = {}, {}
        for t, path in paths.items():
            img = images[t] = bpy.data.images.load(path, check_existing=False)
            img.name = "_bake_finish"
            img.colorspace_settings.name = "Non-Color"
            if tuple(img.size) != (res, res):
                break
            px = np.empty(res * res * 4, np.float32)
            img.pixels.foreach_get(px)
            pixels[t] = px.reshape(res, res, 4)
        if len(pixels) == len(tiles):
            first = {t: px.copy() for t, px in pixels.items()}
            for t, (rows, cols, at, turn) in where.items():
                value = np.zeros((len(rows), 4), np.float32)
                inside = np.floor(at / res).astype(int)
                source = 1001 + inside[:, 0] + 10 * inside[:, 1]
                spot = at - inside * res - 0.5
                for s in np.unique(source).tolist():
                    if s not in first:
                        continue
                    mine = source == s
                    x, y = np.clip(spot[mine], 0, res - 1.001).T
                    ix, iy = x.astype(int), y.astype(int)
                    fx, fy = (x - ix)[:, None], (y - iy)[:, None]
                    px = first[s]
                    value[mine] = ((px[iy, ix] * (1 - fx) + px[iy, ix + 1] * fx) * (1 - fy)
                                   + (px[iy + 1, ix] * (1 - fx) + px[iy + 1, ix + 1] * fx) * fy)
                if kind == "NORMAL":
                    slope = value[:, :2] * 2 - 1
                    value[:, 0] = (turn[:, 0] * slope[:, 0] + turn[:, 1] * slope[:, 1]) / 2 + 0.5
                    value[:, 1] = (turn[:, 2] * slope[:, 0] + turn[:, 3] * slope[:, 1]) / 2 + 0.5
                value[:, 3] = 1
                free = ~covered[t][rows, cols]
                px = pixels[t]
                filled = covered[t].copy()
                px[rows[free], cols[free]] = value[free]
                filled[rows[free], cols[free]] = True
                _grow(px, filled, margin)
                images[t].pixels.foreach_set(px.reshape(-1))
                images[t].filepath_raw = paths[t]
                images[t].file_format = "PNG"
                images[t].save()
                changed += 1
        for img in images.values():
            bpy.data.images.remove(img)
    return changed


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
        items=MAP_ITEMS, default={"NORMAL", "AO", "BASECOLOR", "ROUGHNESS", "METALLIC", "OPACITY"})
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
        return jobs.start(context, "Baking", bake_steps(P, objs, outdir, was_edit), self.report)


def default_settings(maps, resolution):
    """The operator's own defaults, for jobs that do not ask."""
    import types
    kinds = bpy.ops.stitcher.bake_maps.get_rna_type().properties
    values = {k: getattr(kinds[k], "default") for k in (
        "device", "samples", "ao_samples", "ray_distance", "cage_extrusion", "thickness_distance",
        "curvature_strength", "clean_normals", "margin", "layer_occlusion", "ao_floor")}
    return types.SimpleNamespace(maps=set(maps), resolution=str(resolution), **values)


def bake_steps(P, objs, outdir, restore_edit=False, low=0.0, high=1.0):
    """A job that bakes. Yields bakes; returns the message to show."""
    job = _Job(P, objs, outdir, restore_edit)
    passes = job.steps(bpy.context)
    try:
        for kind in passes:
            yield jobs.Bake(kind, job.status, low + (high - low) * job.frac)
    finally:
        passes.close()
        if restore_edit:
            try:
                bpy.ops.object.mode_set(mode="EDIT")
            except RuntimeError:
                pass
    if job.problems or not job.written:
        return {"WARNING"}, "Baking: " + ("; ".join(job.problems) or "nothing was baked")
    return {"INFO"}, f"Baked {len(job.written)} texture file(s) into {job.outdir}"


def register():
    bpy.types.Scene.stitcher_bake_dir = StringProperty(
        name="Bake Folder", subtype="DIR_PATH", default="//stitcher_bake/",
        description="Where baked maps are written. '//' means next to the saved .blend file "
                    "(for an unsaved scene: Documents/stitcher_bake)")
    safe_register_classes((STITCHER_OT_bake_maps,))


def unregister():
    safe_unregister_classes((STITCHER_OT_bake_maps,))
    del bpy.types.Scene.stitcher_bake_dir
