"""Relax UVs: remove the stretch that comes from the draped garment not matching its
flat pattern.

The UVs Stitcher builds are the flat MD pattern layout. That is a faithful 2D
pattern, but a garment draped on a body is strained (stretched one way, squeezed
the other), so a texture applied through those UVs looks stretched on the 3D mesh.
This operator re-solves every pattern's UVs as-rigid-as-possible (ARAP): each
triangle is mapped back to its true 3D shape as closely as it can be, so squares
on the texture stay squares on the garment. Texel density per pattern is kept.
"""
import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty
from .. import linalg
from ..reg import safe_register_classes, safe_unregister_classes


def _tri_lists(P3, quads_or_tris):
    """Triangulate polygons (loops of vertex ids) along the shorter 3D diagonal."""
    import numpy as np
    tris = []
    for f in quads_or_tris:
        if len(f) == 3:
            tris.append(tuple(f))
        elif len(f) == 4:
            d02 = np.linalg.norm(P3[f[0]] - P3[f[2]])
            d13 = np.linalg.norm(P3[f[1]] - P3[f[3]])
            if d02 <= d13:
                tris.append((f[0], f[1], f[2]))
                tris.append((f[0], f[2], f[3]))
            else:
                tris.append((f[1], f[2], f[3]))
                tris.append((f[1], f[3], f[0]))
        else:
            for k in range(1, len(f) - 1):
                tris.append((f[0], f[k], f[k + 1]))
    return np.array(tris, np.int64)


def arap_relax(P3, U0, tris, iters=20, cg_iters=300):
    """P3 (n,3) 3D positions, U0 (n,2) start UVs (in the target scale), tris (m,3).
    Returns relaxed UVs (n,2)."""
    import numpy as np
    n = len(P3)
    m = len(tris)
    a, b, c = P3[tris[:, 0]], P3[tris[:, 1]], P3[tris[:, 2]]
    e1, e2 = b - a, c - a
    l1 = np.linalg.norm(e1, axis=1)
    ok = l1 > 1e-12
    x = e1 / np.maximum(l1, 1e-12)[:, None]
    e2x = (e2 * x).sum(1)
    y = e2 - e2x[:, None] * x
    l2 = np.linalg.norm(y, axis=1)
    ok &= l2 > 1e-12
    # reference 2D triangles (true shape), scaled to the UV density of the start layout
    area3 = 0.5 * l1 * l2
    u = U0[tris]
    uvarea = 0.5 * ((u[:, 1, 0] - u[:, 0, 0]) * (u[:, 2, 1] - u[:, 0, 1])
                    - (u[:, 1, 1] - u[:, 0, 1]) * (u[:, 2, 0] - u[:, 0, 0]))
    good = ok & (np.abs(uvarea) > 1e-14)
    if not good.any():
        return U0
    s = float(np.sqrt(np.abs(uvarea[good]).sum() / max(area3[good].sum(), 1e-20)))
    sign = np.sign(np.where(good, np.where(uvarea == 0, 1.0, uvarea), 1.0))
    sign = np.where(sign == 0, 1.0, sign)
    q = np.zeros((m, 3, 2))
    q[:, 1, 0] = l1 * s
    q[:, 2, 0] = e2x * s
    q[:, 2, 1] = l2 * s * sign          # mirror where the start layout is mirrored
    # cotangent weights from the reference triangles
    w = np.zeros((m, 3))                # w[:,k] = weight of the edge opposite vertex k
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        p0, p1, p2 = q[:, k], q[:, i], q[:, j]
        d1, d2 = p1 - p0, p2 - p0
        cr = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        dt = (d1 * d2).sum(1)
        w[:, k] = 0.5 * dt / np.maximum(cr, 1e-18)
    w = np.maximum(w, 1e-3)
    w[~good] = 0.0
    # edges of each triangle as (i, j, weight): edge opposite k joins vertices i, j
    ei = np.stack([tris[:, 1], tris[:, 2], tris[:, 0]], 1)      # vertex i of edge opposite k
    ej = np.stack([tris[:, 2], tris[:, 0], tris[:, 1]], 1)
    qi = np.stack([q[:, 1], q[:, 2], q[:, 0]], 1)
    qj = np.stack([q[:, 2], q[:, 0], q[:, 1]], 1)
    EI, EJ, W = ei.ravel(), ej.ravel(), w.ravel()
    DQ = (qi - qj).reshape(-1, 2)

    deg = np.bincount(EI, W, n) + np.bincount(EJ, W, n)
    used = deg > 0

    def lap(X):
        Y = deg[:, None] * X
        for c_ in range(2):
            Y[:, c_] -= np.bincount(EI, W * X[EJ, c_], n) + np.bincount(EJ, W * X[EI, c_], n)
        return Y

    # pin the vertex nearest the UV centroid (fixes translation only)
    cen = U0[used].mean(0)
    pin = int(np.argmin(np.where(used, ((U0 - cen) ** 2).sum(1), 1e30)))
    free = used.copy()
    free[pin] = False

    U = U0.copy()
    tri_edges = np.arange(m * 3).reshape(m, 3)
    for _ in range(iters):
        # local step: best rotation per triangle
        du = (U[EI] - U[EJ]).reshape(m, 3, 2)
        dq = DQ.reshape(m, 3, 2)
        ww = W.reshape(m, 3)
        S = np.einsum("mk,mka,mkb->mab", ww, du, dq)             # 2x2 covariance
        # polar decomposition of a 2x2: R = rotation closest to S
        ang = np.arctan2(S[:, 1, 0] - S[:, 0, 1], S[:, 0, 0] + S[:, 1, 1])
        cs, sn = np.cos(ang), np.sin(ang)
        R = np.stack([np.stack([cs, -sn], 1), np.stack([sn, cs], 1)], 1)
        rq = np.einsum("mab,mkb->mka", R, dq) * ww[:, :, None]   # (m,3,2) rotated, weighted
        rhs = np.zeros((n, 2))
        for c_ in range(2):
            rhs[:, c_] = np.bincount(EI, rq[:, :, c_].ravel(), n) - np.bincount(EJ, rq[:, :, c_].ravel(), n)
        # global step: L U = rhs with U[pin] fixed (CG on the free vertices)
        X = U.copy()
        r = rhs - lap(X)
        r[~free] = 0.0
        p = r.copy()
        rs = (r * r).sum(0)
        tol = 1e-14 * max(1.0, float(rs.sum()))
        for _it in range(cg_iters):
            if rs.sum() < tol:
                break
            Ap = lap(p)
            Ap[~free] = 0.0
            den = (p * Ap).sum(0)
            alpha = np.where(den > 1e-30, rs / np.maximum(den, 1e-30), 0.0)
            X += alpha * p
            r -= alpha * Ap
            rs_new = (r * r).sum(0)
            beta = np.where(rs > 1e-30, rs_new / np.maximum(rs, 1e-30), 0.0)
            p = r + beta * p
            p[~free] = 0.0
            rs = rs_new
        U = X
    # keep the original orientation: rigid (rotation + translation) alignment to the start
    A0 = U0[used] - U0[used].mean(0)
    A1 = U[used] - U[used].mean(0)
    H = A1.T @ A0
    ang = np.arctan2(H[1, 0] - H[0, 1], H[0, 0] + H[1, 1])
    cs, sn = np.cos(ang), np.sin(ang)
    Rg = np.array([[cs, -sn], [sn, cs]])
    out = U0.copy()
    out[used] = (U[used] - U[used].mean(0)) @ Rg.T + U0[used].mean(0)
    return out


def stretch_stats(P3, U, tris):
    """Per-triangle anisotropy (sigma1/sigma2) and scale of the UV -> 3D map."""
    import numpy as np
    dP = np.stack([P3[tris[:, 1]] - P3[tris[:, 0]], P3[tris[:, 2]] - P3[tris[:, 0]]], 2)   # (m,3,2)
    dU = np.stack([U[tris[:, 1]] - U[tris[:, 0]], U[tris[:, 2]] - U[tris[:, 0]]], 2)       # (m,2,2)
    det = dU[:, 0, 0] * dU[:, 1, 1] - dU[:, 0, 1] * dU[:, 1, 0]
    ok = np.abs(det) > 1e-14
    inv = np.zeros_like(dU)
    inv[ok, 0, 0] = dU[ok, 1, 1] / det[ok]
    inv[ok, 1, 1] = dU[ok, 0, 0] / det[ok]
    inv[ok, 0, 1] = -dU[ok, 0, 1] / det[ok]
    inv[ok, 1, 0] = -dU[ok, 1, 0] / det[ok]
    J = np.einsum("mab,mbc->mac", dP, inv)
    sv = linalg.svd(J[ok], compute_uv=False)
    return sv[:, 0] / np.maximum(sv[:, 1], 1e-12), np.sqrt(sv[:, 0] * sv[:, 1])


def relax_object_uvs(ob, iterations=20, strength=1.0):
    """Relax the active UV layer of a retopo object, pattern by pattern.
    Returns (aniso_before, aniso_after) medians."""
    import numpy as np
    me = ob.data
    uvl = me.uv_layers.active
    nl = len(me.loops)
    lv = np.empty(nl, np.int32)
    me.loops.foreach_get("vertex_index", lv)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    uv = np.empty(nl * 2)
    uvl.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    pa = me.attributes["md_pattern"].data
    fpat = np.array([pa[i].value for i in range(len(me.polygons))], np.int64)
    lpat = np.repeat(fpat, lt)
    new_uv = uv.copy()
    before, after = [], []
    # Thickened garment: relax the outer layer only; inner layer and edge faces follow it.
    part_a = me.attributes.get("stitcher_part")
    base_a = me.attributes.get("stitcher_base_vert")
    part = np.zeros(len(me.polygons), np.int64)
    if part_a is not None:
        part_a.data.foreach_get("value", part)
    base = np.arange(len(me.vertices), dtype=np.int64)
    if base_a is not None:
        base_a.data.foreach_get("value", base)
    rel = {}
    for p in np.unique(fpat):
        fidx = np.nonzero((fpat == p) & (part == 0))[0]
        if not len(fidx):
            continue
        verts = np.unique(lv[np.concatenate([np.arange(ls[i], ls[i] + lt[i]) for i in fidx])])
        loc = {int(v): k for k, v in enumerate(verts)}
        P3 = co[verts]
        # one UV per vertex inside a pattern (the island is continuous)
        U0 = np.zeros((len(verts), 2))
        cntv = np.zeros(len(verts))
        for i in fidx:
            for l in range(ls[i], ls[i] + lt[i]):
                k = loc[int(lv[l])]
                U0[k] += uv[l]
                cntv[k] += 1
        U0 /= np.maximum(cntv, 1)[:, None]
        polys = [[loc[int(lv[l])] for l in range(ls[i], ls[i] + lt[i])] for i in fidx]
        tris = _tri_lists(P3, polys)
        if len(tris) < 2:
            continue
        # bring the island to metres (1 UV unit = 1 m of fabric) so packing sees true sizes
        dP = np.cross(P3[tris[:, 1]] - P3[tris[:, 0]], P3[tris[:, 2]] - P3[tris[:, 0]])
        a3 = 0.5 * np.linalg.norm(dP, axis=1).sum()
        du = U0[tris[:, 1]] - U0[tris[:, 0]]
        dv = U0[tris[:, 2]] - U0[tris[:, 0]]
        au = 0.5 * np.abs(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]).sum()
        s0 = float(np.sqrt(au / max(a3, 1e-20))) or 1.0
        U0 = U0 / s0
        b, _s = stretch_stats(P3, U0, tris)
        U1 = arap_relax(P3, U0, tris, iterations)
        if strength < 1.0:
            U1 = U0 * (1 - strength) + U1 * strength
        a_, _s = stretch_stats(P3, U1, tris)
        before.append(np.median(b))
        after.append(np.median(a_))
        for i in fidx:
            for l in range(ls[i], ls[i] + lt[i]):
                new_uv[l] = U1[loc[int(lv[l])]]
        for v, k in loc.items():
            rel[(int(p), int(base[v]))] = U1[k]
    if part_a is not None:
        for i in np.nonzero(part != 0)[0]:
            for l in range(ls[i], ls[i] + lt[i]):
                r_ = rel.get((int(fpat[i]), int(base[lv[l]])))
                if r_ is not None:
                    new_uv[l] = r_       # inner layer: same layout; edge strips collapse
    uvl.data.foreach_set("uv", new_uv.reshape(-1))
    me.update()
    return (float(np.mean(before)) if before else 1.0, float(np.mean(after)) if after else 1.0)


class STITCHER_OT_relax_uvs(bpy.types.Operator):
    """Remove texture stretch: re-solve each pattern's UVs so they match the draped 3D
    shape (as-rigid-as-possible), keeping texel density. Run before Add Thickness / Pack"""
    bl_idname = "stitcher.relax_uvs"
    bl_label = "Relax UV Stretch"
    bl_options = {"REGISTER", "UNDO"}

    iterations: IntProperty(name="Iterations", default=20, min=1, max=100,
                            description="More iterations = closer to stretch-free")
    strength: FloatProperty(name="Strength", default=1.0, min=0.0, max=1.0,
                            description="0 keeps the flat MD pattern layout, 1 is fully relaxed")

    repack: BoolProperty(name="Re-pack Afterwards", default=True,
                         description="If the UVs were packed before, pack them again with the same "
                                     "settings so nothing leaves the tile or overlaps")

    @classmethod
    def poll(cls, context):
        return any(o.type == "MESH" and "md_pattern" in o.data.attributes
                   and o.data.uv_layers.active is not None for o in context.selected_objects)

    def execute(self, context):
        if context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        n, b_sum, a_sum = 0, 0.0, 0.0
        relaxed = []
        for ob in context.selected_objects:
            if ob.type != "MESH" or "md_pattern" not in ob.data.attributes \
                    or ob.data.uv_layers.active is None:
                continue
            b, a = relax_object_uvs(ob, self.iterations, self.strength)
            n += 1
            b_sum += b
            a_sum += a
            relaxed.append(ob)
        packed_msg = " Pack UVs again to lay them out."
        if self.repack:
            import json
            from . import uv_pack
            groups = {}
            for ob in relaxed:
                if "stitcher_pack_cfg" in ob:
                    groups.setdefault(ob["stitcher_pack_cfg"], []).append(ob)
            for cfgs, obs in groups.items():
                c = json.loads(cfgs)
                uv_pack.pack_from_cfg(obs, c)
            if groups:
                packed_msg = " Re-packed with your previous Pack UVs settings."
        for ob in relaxed:
            if not self.repack or "stitcher_pack_cfg" not in ob:
                for k in ("stitcher_udim_tiles", "stitcher_uv_res"):
                    if k in ob:
                        del ob[k]
        self.report({"INFO"}, f"Relaxed UVs on {n} object(s): typical stretch "
                              f"{b_sum / max(n, 1):.2f}x -> {a_sum / max(n, 1):.2f}x "
                              f"(1.00x = no stretch).{packed_msg}")
        return {"FINISHED"}


def register():
    safe_register_classes((STITCHER_OT_relax_uvs,))


def unregister():
    safe_unregister_classes((STITCHER_OT_relax_uvs,))
