"""
Native pattern-based quad retopology for imported MD garments.

How it works (all numpy, no external dependencies)
--------------------------------------------------
1. Every pattern is a flat 2D shape with an exact draped 3D twin and exact
   MD sewing (seam-welded vertex ids). That is analysed once.
2. Corners are found on each pattern border: where the seam status changes
   (sewn <-> free, or a different partner pattern) and where the outline
   turns sharply. Corners are shared across seams through the weld ids, so
   both sides of a seam are cut into identical segments.
3. Four corners per pattern are chosen to form its "plane" (the quad that
   best approximates the pattern). The segments between them form 4 sides.
4. Quad counts per segment are solved globally so that (a) opposite sides
   of every pattern have equal totals — a regular grid fits — and (b) both
   sides of every seam agree because they share the segment.
5. Each pattern is mapped onto a square (Tutte embedding with the border
   placed at the solved counts). The regular grid in the square is pulled
   back onto the flat pattern and then onto the draped 3D surface. Grid
   borders therefore follow the pattern outline exactly and seam vertices
   coincide by construction — no merge-by-distance.
6. The result gets UVs at true pattern scale, a pattern-id face attribute
   and UV seams on pattern borders.
"""

import itertools
import math

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty

from .. import facets, jobs, linalg, sides
from ..reg import safe_register_classes, safe_unregister_classes
from . import retopo_prep


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _outer_loop(F_p, L, want_all=False):
    """Ordered CCW outer boundary loop (global vertex ids) of a flat tri set.
    With want_all returns (outer, [hole loops])."""
    import numpy as np

    a = np.concatenate([F_p[:, 0], F_p[:, 1], F_p[:, 2]]).astype(np.int64)
    b = np.concatenate([F_p[:, 1], F_p[:, 2], F_p[:, 0]]).astype(np.int64)
    m = int(max(a.max(), b.max())) + 1 if len(a) else 1
    border = ~np.isin(b * m + a, a * m + b)
    nxt = {}
    for x, y in zip(a[border].tolist(), b[border].tolist()):
        nxt.setdefault(x, []).append(y)
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen and cur in nxt:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur][0]
        if len(loop) >= 3 and cur == start:
            loops.append(loop)
    if not loops:
        return None

    def area(lp):
        p = L[lp]
        return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))

    outer = max(loops, key=area)
    if want_all:
        return outer, [lp for lp in loops if lp is not outer]
    return outer


def _turn_angles(L, loop):
    """Turning angle in degrees (0 = straight) at every loop vertex."""
    import numpy as np
    p = L[loop]
    a = p - np.roll(p, 1, axis=0)
    b = np.roll(p, -1, axis=0) - p
    na = np.linalg.norm(a, axis=1) + 1e-12
    nb = np.linalg.norm(b, axis=1) + 1e-12
    cosv = np.clip((a * b).sum(1) / (na * nb), -1.0, 1.0)
    return np.degrees(np.arccos(cosv))


def _choose_four(corner_pos, loop, L, turn):
    """Pick the 4 corners (indices into the loop) forming the best 'plane'."""
    import numpy as np
    k = len(corner_pos)
    if k == 4:
        return list(corner_pos)
    cand = list(corner_pos)
    if k > 14:
        cand = sorted(cand, key=lambda i: -turn[i])[:14]
        cand.sort()
    poly = L[loop]
    parea = abs(0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1)
                                     - np.roll(poly[:, 0], -1) * poly[:, 1]))) + 1e-12
    best, best_s = None, -1e18
    for combo in itertools.combinations(cand, 4):
        q = L[[loop[i] for i in combo]]
        qa = 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        if qa <= 0:
            continue
        r = qa / parea
        sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
        balance = float(sides.min() / (sides.max() + 1e-12))
        s = 2.0 * min(r, 1.0 / r) + 0.5 * balance + float(np.clip(turn[list(combo)], 0, 120).sum()) / 480.0
        if s > best_s:
            best, best_s = combo, s
    return list(best) if best is not None else list(cand[:4])


def _tutte(Lf, tris, loop_local, bnd_uv):
    """Map a flat triangulation onto the unit square with a fixed border.

    Positive symmetric spring weights + convex border = injective map
    (Tutte). Solved by conjugate gradients, numpy only.
    """
    import numpy as np
    n = len(Lf)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    a, b = e[:, 0], e[:, 1]
    w = 1.0 / (np.linalg.norm(Lf[a] - Lf[b], axis=1) + 1e-9)
    deg = np.bincount(a, w, n) + np.bincount(b, w, n)

    X = np.zeros((n, 2))
    fixed = np.zeros(n, bool)
    fixed[loop_local] = True
    X[loop_local] = bnd_uv
    X[~fixed] = 0.5

    def lap(x):
        y = deg[:, None] * x
        for c in range(2):
            y[:, c] -= np.bincount(a, w * x[b, c], n) + np.bincount(b, w * x[a, c], n)
        return y

    # Conjugate gradients, scaled by each point's own weight
    free = ~fixed
    scale = np.where(free, 1.0 / np.maximum(deg, 1e-30), 0.0)[:, None]
    r = -lap(X)
    r[fixed] = 0.0
    z = scale * r
    p = z.copy()
    rz = (r * z).sum(0)
    goal = 1e-14 * np.maximum(rz, 1e-30)
    for _ in range(4000):
        if (rz <= goal).all():
            break
        Ap = lap(p)
        Ap[fixed] = 0.0
        alpha = rz / np.maximum((p * Ap).sum(0), 1e-30)
        X += alpha * p
        r -= alpha * Ap
        z = scale * r
        rz_new = (r * z).sum(0)
        p = z + rz_new / np.maximum(rz, 1e-30) * p
        rz = rz_new
    return X


def _pull_back(uv, tris, nu, nv):
    """Locate regular interior grid points (i/nu, j/nv) in a mapped tri set.

    Returns (tri_index, bary(3)) arrays of shape (nu-1, nv-1)."""
    import numpy as np
    ti = np.full((nu - 1, nv - 1), -1, np.int64)
    bc = np.zeros((nu - 1, nv - 1, 3))
    if nu < 2 or nv < 2:
        return ti, bc
    A = uv[tris[:, 0]]
    B = uv[tris[:, 1]]
    C = uv[tris[:, 2]]
    lo = np.minimum(np.minimum(A, B), C)
    hi = np.maximum(np.maximum(A, B), C)
    i0 = np.maximum(np.ceil(lo[:, 0] * nu - 1e-9).astype(int), 1)
    i1 = np.minimum(np.floor(hi[:, 0] * nu + 1e-9).astype(int), nu - 1)
    j0 = np.maximum(np.ceil(lo[:, 1] * nv - 1e-9).astype(int), 1)
    j1 = np.minimum(np.floor(hi[:, 1] * nv + 1e-9).astype(int), nv - 1)
    eps = 1e-9
    for t in np.nonzero((i0 <= i1) & (j0 <= j1))[0]:
        ii = np.arange(i0[t], i1[t] + 1)
        jj = np.arange(j0[t], j1[t] + 1)
        gu, gv = np.meshgrid(ii / nu, jj / nv, indexing="ij")
        v0 = B[t] - A[t]
        v1 = C[t] - A[t]
        d = v0[0] * v1[1] - v0[1] * v1[0]
        if abs(d) < 1e-18:
            continue
        pu, pv = gu - A[t, 0], gv - A[t, 1]
        s = (pu * v1[1] - pv * v1[0]) / d
        u = (v0[0] * pv - v0[1] * pu) / d
        ok = (s >= -eps) & (u >= -eps) & (s + u <= 1 + eps)
        if not ok.any():
            continue
        I, J = np.meshgrid(ii, jj, indexing="ij")
        sel = ok & (ti[I - 1, J - 1] < 0)
        ti[I[sel] - 1, J[sel] - 1] = t
        bc[I[sel] - 1, J[sel] - 1] = np.stack([1 - s[sel] - u[sel], s[sel], u[sel]], axis=1)
    miss = np.argwhere(ti < 0)
    if len(miss):
        cen = (A + B + C) / 3.0
        for i, j in miss:
            q = np.array([(i + 1) / nu, (j + 1) / nv])
            t = int(np.argmin(((cen - q) ** 2).sum(1)))
            M = np.array([B[t] - A[t], C[t] - A[t]]).T
            try:
                su = linalg.solve(M, q - A[t])
            except np.linalg.LinAlgError:
                su = np.array([1 / 3, 1 / 3])
            su = np.clip(su, 0, 1)
            if su.sum() > 1:
                su /= su.sum()
            ti[i, j] = t
            bc[i, j] = [1 - su.sum(), su[0], su[1]]
    return ti, bc


def _locate_flat(Lloc, tris, pts):
    """Barycentric location of flat points in a flat triangulation.

    Returns (tri index, bary) — tri index is -1 where a point is outside."""
    import numpy as np
    m = len(pts)
    ti = np.full(m, -1, np.int64)
    bc = np.zeros((m, 3))
    A, B, C = Lloc[tris[:, 0]], Lloc[tris[:, 1]], Lloc[tris[:, 2]]
    el = np.linalg.norm(B - A, axis=1)
    cell = max(float(np.median(el)) * 2.0, 1e-9)
    lo = np.floor(np.minimum(np.minimum(A, B), C) / cell).astype(np.int64)
    hi = np.floor(np.maximum(np.maximum(A, B), C) / cell).astype(np.int64)
    buckets = {}
    for t in range(len(tris)):
        for cx in range(lo[t, 0], hi[t, 0] + 1):
            for cy in range(lo[t, 1], hi[t, 1] + 1):
                buckets.setdefault((cx, cy), []).append(t)
    eps = 1e-9
    for k in range(m):
        c = (int(math.floor(pts[k, 0] / cell)), int(math.floor(pts[k, 1] / cell)))
        cand = buckets.get(c)
        if not cand:
            continue
        cand = np.array(cand)
        a, b, c3 = A[cand], B[cand], C[cand]
        v0, v1 = b - a, c3 - a
        d = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        d = np.where(np.abs(d) < 1e-18, 1e-18, d)
        pu, pv = pts[k, 0] - a[:, 0], pts[k, 1] - a[:, 1]
        s_ = (pu * v1[:, 1] - pv * v1[:, 0]) / d
        u_ = (v0[:, 0] * pv - v0[:, 1] * pu) / d
        ok = (s_ >= -eps) & (u_ >= -eps) & (s_ + u_ <= 1 + eps)
        if ok.any():
            q = int(np.argmax(ok))
            ti[k] = cand[q]
            bc[k] = [1 - s_[q] - u_[q], s_[q], u_[q]]
    return ti, bc


def _relax_grid(gfl, iters, square=0.6):
    """Smooth interior grid points in the flat domain: a Laplacian term keeps
    spacing even, a square-fit term (each cell pulls its corners towards the
    nearest square) removes shear and aspect distortion from tapered patterns."""
    import numpy as np
    g = gfl.copy()
    nu, nv = g.shape[0] - 1, g.shape[1] - 1
    for _ in range(iters):
        nb = 0.25 * (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
        lap = nb
        if square > 0 and nu > 1 and nv > 1:
            c00, c10, c11, c01 = g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]
            cen = 0.25 * (c00 + c10 + c11 + c01)
            rot = lambda v: np.stack([-v[..., 1], v[..., 0]], -1)
            u0, u1, u2, u3 = c00 - cen, c10 - cen, c11 - cen, c01 - cen
            R = 0.25 * (u0 - rot(u1) - u2 + rot(u3))
            ideal = [cen + R, cen + rot(R), cen - R, cen - rot(R)]
            acc = np.zeros_like(g)
            acc[:-1, :-1] += ideal[0]
            acc[1:, :-1] += ideal[1]
            acc[1:, 1:] += ideal[2]
            acc[:-1, 1:] += ideal[3]
            cntg = np.zeros(g.shape[:2])
            cntg[:-1, :-1] += 1
            cntg[1:, :-1] += 1
            cntg[1:, 1:] += 1
            cntg[:-1, 1:] += 1
            sq = (acc / cntg[..., None])[1:-1, 1:-1]
            lap = (1 - square) * nb + square * sq
        g[1:-1, 1:-1] = 0.5 * g[1:-1, 1:-1] + 0.5 * lap
    return g


def _fill_outline(border, spacing, level=None, deepest=0):
    """Even, mostly quad mesh inside any flat outline.

    For patterns no regular grid fits: crescents, long tapers, L shapes. A
    square grid, turned to follow the outline, fills the middle and triangles
    join it to the border. Returns (points, faces); the border points come
    first and are never moved, so seams still match.

    ``level`` says for points how many times the spacing is to be halved there,
    ``deepest`` times at most."""
    import numpy as np
    from mathutils.geometry import delaunay_2d_cdt

    m = len(border)
    step = np.roll(border, -1, axis=0) - border
    length = np.linalg.norm(step, axis=1)
    # the direction most of the outline follows, ignoring quarter turns
    angle = np.arctan2(step[:, 1], step[:, 0])
    turn = np.angle(np.sum(length * np.exp(4j * angle))) / 4
    c, s = math.cos(turn), math.sin(turn)
    R = np.array([[c, s], [-s, c]])
    Q = border @ R.T
    low, high = Q.min(0), Q.max(0)
    counts = np.maximum(np.round((high - low) / spacing).astype(int), 1)
    pitch = (high - low) / counts
    fine = 2 ** deepest
    ij = np.stack(np.meshgrid(*(np.arange(1, c * fine) for c in counts), indexing="ij"), -1).reshape(-1, 2)
    grid = low + ij * pitch / fine
    room = np.full(len(grid), float(spacing))
    if deepest and len(grid):
        # A finer grid is every other line of the next: where little is asked for,
        # only the lines they have in common are used
        wanted = np.clip(level(grid @ R), 0, deepest)
        first = np.full(len(grid), deepest)
        for k in range(deepest - 1, -1, -1):
            first[(ij % 2 ** (deepest - k) == 0).all(1)] = k
        use = wanted >= first
        grid, room = grid[use], spacing / 2.0 ** wanted[use]
    A, B = Q, np.roll(Q, -1, axis=0)
    keep = np.zeros(len(grid), bool)
    for at in range(0, len(grid), 4096):
        g = grid[at:at + 4096][:, None, :]
        d = B - A
        t = np.clip(((g - A) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-20), 0, 1)
        near = np.linalg.norm(g - (A + d * t[..., None]), axis=-1).min(1)
        up = (A[:, 1] <= g[..., 1]) != (B[:, 1] <= g[..., 1])
        x = A[:, 0] + (g[..., 1] - A[:, 1]) * d[:, 0] / np.where(d[:, 1] == 0, 1e-20, d[:, 1])
        inside = ((up & (g[..., 0] < x)).sum(1) % 2) == 1
        keep[at:at + 4096] = inside & (near > 0.55 * room[at:at + 4096])
    points = np.concatenate([Q, grid[keep]])
    out, _edges, tris, origin, _e, _f = delaunay_2d_cdt(
        points.tolist(), [(i, (i + 1) % m) for i in range(m)], [list(range(m))], 1, 1e-7)
    # Outlines that touch themselves can gain points: keep them as new ones
    back, extra = [], []
    for co, came in zip(out, origin):
        if came:
            back.append(came[0])
        else:
            back.append(len(points) + len(extra))
            extra.append((co[0], co[1]))
    if extra:
        points = np.concatenate([points, np.array(extra)])
    tris = [tuple(back[i] for i in f) for f in tris]
    tris = [t for t in tris if len(t) == 3 and len(set(t)) == 3]

    # join triangle pairs into the best squares first
    sides = {}
    for i, t in enumerate(tris):
        for k in range(3):
            sides.setdefault(frozenset((t[k], t[(k + 1) % 3])), []).append(i)
    options = []
    for edge, owners in sides.items():
        if len(owners) != 2:
            continue
        a, b = (tris[i] for i in owners)
        k = next(k for k in range(3) if a[k] not in edge)
        tip = next(v for v in b if v not in edge)
        quad = (a[k], a[(k + 1) % 3], tip, a[(k + 2) % 3])
        P = points[list(quad)]
        e = np.roll(P, -1, axis=0) - P
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-20)
        worst = float(np.abs((e * np.roll(e, 1, axis=0)).sum(1)).max())
        cross = e[:, 0] * np.roll(e[:, 1], -1) - e[:, 1] * np.roll(e[:, 0], -1)
        if worst < 0.72 and cross.min() > 0.1:
            options.append((worst, owners, quad))
    used, faces = set(), []
    for _worst, owners, quad in sorted(options, key=lambda o: o[0]):
        if used.isdisjoint(owners):
            used.update(owners)
            faces.append(quad)
    faces += [t for i, t in enumerate(tris) if i not in used]
    return points @ R, faces


# ---------------------------------------------------------------------------
# Main build
# ---------------------------------------------------------------------------

def _integer_repair(C, cnt, t, restarts=60, seed=1):
    """Local search with random kicks: make C @ cnt == 0, integers >= 1."""
    import numpy as np
    rng = np.random.default_rng(seed)
    best = _descend(C, cnt, t)
    for _ in range(restarts):
        if not np.any(C @ best):
            break
        cand = best.copy()
        res = C @ cand
        bad = np.nonzero(res)[0]
        for _k in range(3):
            r = int(rng.choice(bad))
            cols = np.nonzero(C[r])[0]
            c = int(rng.choice(cols))
            cand[c] = max(1, cand[c] + int(rng.choice([-1, 1, 2])))
        cand = _descend(C, cand, t)
        if np.abs(C @ cand).sum() < np.abs(C @ best).sum():
            best = cand
    return best


def _descend(C, cnt, t):
    import numpy as np
    cnt = cnt.copy()
    big = 1000.0

    def cost(res, n):
        return big * np.abs(res).sum() + ((n - t) ** 2).sum()

    res = C @ cnt
    cur = cost(res, cnt)
    # candidate moves: single +-1, and +1/-1 pairs sharing a constraint row
    singles = [(c, d) for c in range(len(cnt)) for d in (-1, 1)]
    pairs = []
    for r in range(C.shape[0]):
        cols = np.nonzero(C[r])[0]
        for a in cols:
            for b in cols:
                if a != b:
                    pairs.append(((int(a), 1), (int(b), -1)))
    for _ in range(3000):
        if not np.any(res):
            break
        best, best_c = None, cur
        for c, d in singles:
            if cnt[c] + d < 1:
                continue
            r2 = res + d * C[:, c]
            n2c = cnt[c] + d
            cc = big * np.abs(r2).sum() + ((cnt - t) ** 2).sum() - (cnt[c] - t[c]) ** 2 + (n2c - t[c]) ** 2
            if cc < best_c - 1e-9:
                best, best_c = ((c, d),), cc
        if best is None:
            for (a, da), (b, db) in pairs:
                if cnt[a] + da < 1 or cnt[b] + db < 1:
                    continue
                r2 = res + da * C[:, a] + db * C[:, b]
                n2 = cnt.copy()
                n2[a] += da
                n2[b] += db
                cc = cost(r2, n2)
                if cc < best_c - 1e-9:
                    best, best_c = ((a, da), (b, db)), cc
        if best is None:
            break
        for c, d in best:
            cnt[c] += d
            res = res + d * C[:, c]
        cur = best_c
    return cnt



def painted_density(obj, name="Density", blur=25):
    """0..1 per mesh vertex from a painted vertex group, or None."""
    import numpy as np
    vg = obj.vertex_groups.get(name) if name else None
    if vg is None:
        return None
    w = np.zeros(len(obj.data.vertices))
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == vg.index:
                w[v.index] = g.weight
                break
    if w.max() <= 0:
        return None
    # soften the painted mask over the source mesh so density grades
    ee = _ints(obj.data.edges, "vertices", len(obj.data.edges) * 2).reshape(-1, 2)
    nv = len(w)
    dg = np.bincount(ee[:, 0], minlength=nv) + np.bincount(ee[:, 1], minlength=nv)
    for _ in range(blur):
        nb = np.bincount(ee[:, 0], w[ee[:, 1]], nv) + np.bincount(ee[:, 1], w[ee[:, 0]], nv)
        w = np.maximum(w, 0.5 * w + 0.5 * nb / np.maximum(dg, 1))
    return np.clip(w, 0, 1)


def build_retopo(A, density=None, edge_length=0.04, corner_angle=40.0, relax=12,
                 density_boost=3.0, only_patterns=None, local_density=True, progress=None):
    """Work out the retopo of one garment from ``retopo_prep.analyze_garment``.

    Does not touch Blender's data, so it may run in a thread."""
    import numpy as np

    n, L, P3, F0, pid, npat, weld = (A[k] for k in ("n", "L", "P3", "F", "pid", "npat", "weld"))
    vmult = None
    if density is not None:
        vmult = 1.0 + density[A["source"]] * (density_boost - 1.0)

    # Local density: build a coarse grid (2x the edge length) per pattern, refine
    # only where the density is high (quadtree levels) and convert to all-quads
    # with a Catmull-Clark style split. Level steps become 3/5-pole step-downs.
    adaptive, vcell, maxlevel = False, None, 0
    if vmult is not None and local_density:
        maxlevel = int(np.clip(round(math.log2(max(density_boost, 1.0))), 0, 3))
        if maxlevel >= 1 and float(vmult.max()) >= 2 ** 0.5:
            adaptive, vcell, vmult = True, vmult, None
    base_len = edge_length * (2.0 if adaptive else 1.0)
    LF = 2 ** (maxlevel + 1)
    pdata, seg_poly, outlines = {}, {}, {}

    # flat-CCW triangle set per pattern (+ whether the original was CW)
    fp = pid[F0[:, 0]]
    flat_cw = np.zeros(npat, bool)
    F = F0.copy()
    for p in range(npat):
        m = fp == p
        t = F0[m]
        a, b, c = L[t[:, 0]], L[t[:, 1]], L[t[:, 2]]
        sa = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum()
        if sa < 0:
            flat_cw[p] = True
            F[np.nonzero(m)[0]] = t[:, [0, 2, 1]]

    # --- loops ----------------------------------------------------------
    loops, turns = {}, {}
    for p in range(npat):
        if only_patterns is not None and p not in only_patterns:
            continue
        lp = _outer_loop(F[fp == p], L)
        if lp is None:
            continue
        loops[p] = lp
        turns[p] = _turn_angles(L, lp)

    # --- border edge sharing (partner sets) ------------------------------
    edge_pats, edge_cnt = {}, {}
    for p, lp in loops.items():
        w = weld[lp]
        for i in range(len(lp)):
            k = (min(w[i], w[(i + 1) % len(lp)]), max(w[i], w[(i + 1) % len(lp)]))
            edge_pats.setdefault(k, set()).add(p)
            edge_cnt[k] = edge_cnt.get(k, 0) + 1

    def edge_status(p, i):
        lp = loops[p]
        w0, w1 = weld[lp[i]], weld[lp[(i + 1) % len(lp)]]
        k = (min(w0, w1), max(w0, w1))
        return (frozenset(edge_pats[k]), edge_cnt[k] > 1)

    corner_w = set()
    for p, lp in loops.items():
        m = len(lp)
        for i in range(m):
            e_in, e_out = edge_status(p, (i - 1) % m), edge_status(p, i)
            if e_in != e_out or turns[p][i] > corner_angle:
                corner_w.add(int(weld[lp[i]]))
    # patterns with < 4 corners get spread extra ones
    for p, lp in loops.items():
        pos = [i for i, v in enumerate(lp) if int(weld[v]) in corner_w]
        if len(pos) >= 4:
            continue
        pl = np.linalg.norm(P3[lp] - P3[np.roll(lp, -1)], axis=1)
        cum = np.concatenate([[0], np.cumsum(pl)])[:-1]
        total = pl.sum()
        for q in range(4):
            target = total * q / 4.0
            i = int(np.argmin(np.abs(cum - target)))
            corner_w.add(int(weld[lp[i]]))
            if len([j for j, v in enumerate(lp) if int(weld[v]) in corner_w]) >= 4:
                break
        # Those may have fallen on corners it had already: split the longest stretch
        while True:
            pos = [i for i, v in enumerate(lp) if int(weld[v]) in corner_w]
            if len(pos) >= 4 or not pos:
                break
            best = None
            for a, b in zip(pos, pos[1:] + [pos[0] + len(lp)]):
                if b - a > 1:
                    start, end = cum[a], cum[b % len(lp)] + (total if b >= len(lp) else 0)
                    if best is None or end - start > best[0]:
                        inner = [i % len(lp) for i in range(a + 1, b)]
                        half = (start + end) / 2
                        at = min(inner, key=lambda i: abs(cum[i] + (total if i < a else 0) - half))
                        best = end - start, at
            if best is None:
                break
            corner_w.add(int(weld[lp[best[1]]]))

    # --- segments & sides ------------------------------------------------
    pat_info = {}
    seg_len = {}
    seg_mult = {}
    key_inst = {}
    for p, lp in loops.items():
        m = len(lp)
        pos = [i for i, v in enumerate(lp) if int(weld[v]) in corner_w]
        if len(pos) < 3:
            continue
        four = _choose_four(pos, lp, L, turns[p])
        # rotate loop so it starts at first chosen corner
        start = four[0]
        lp2 = lp[start:] + lp[:start]
        turn2 = np.roll(turns[p], -start)
        pos2 = sorted(((i - start) % m) for i in pos)
        four2 = sorted(((i - start) % m) for i in four)
        segs = []
        for a_, b_ in zip(pos2, pos2[1:] + [pos2[0] + m]):
            idx = [(i % m) for i in range(a_, b_ + 1)]
            vs = [lp2[i] for i in idx]
            seq = tuple(int(weld[v]) for v in vs)
            rev = seq[::-1]
            key = min(seq, rev)
            segs.append(dict(a=a_, b=b_, vs=vs, key=key, rev=rev < seq))
            ln = float(np.linalg.norm(P3[vs[1:]] - P3[vs[:-1]], axis=1).sum())
            if key not in seg_len:
                seg_len[key] = ln
                if vmult is not None:
                    em = 0.5 * (vmult[vs[1:]] + vmult[vs[:-1]])
                    el = np.linalg.norm(P3[vs[1:]] - P3[vs[:-1]], axis=1)
                    seg_mult[key] = float((em * el).sum() / (el.sum() + 1e-12))
            key_inst[key] = key_inst.get(key, 0) + 1
        sides = [[], [], [], []]
        si = 0
        for sgi, sg in enumerate(segs):
            while si < len(four2) - 1 and sg["a"] >= four2[si + 1]:
                si += 1
            sides[si].append(sgi)
        pat_info[p] = dict(loop=lp2, segs=segs, sides=sides)

    # --- global quad-count solve ----------------------------------------
    keys = sorted(seg_len, key=lambda k: (len(k), k))
    kid = {k: i for i, k in enumerate(keys)}
    K = len(keys)
    t_cnt = np.array([max(1.0, seg_len[k] * seg_mult.get(k, 1.0) / base_len) for k in keys])
    side_rows = {}
    for p, info in pat_info.items():
        R_ = np.zeros((2, K))
        for q, (s_a, s_b) in enumerate(((0, 2), (1, 3))):
            for sgi in info["sides"][s_a]:
                R_[q, kid[info["segs"][sgi]["key"]]] += 1
            for sgi in info["sides"][s_b]:
                R_[q, kid[info["segs"][sgi]["key"]]] -= 1
        side_rows[p] = R_
    # A pattern whose opposite sides differ a lot would squeeze its own quads
    # and force odd counts on its neighbours: it is filled freely instead.
    filled = set()
    for p, info in pat_info.items():
        if not all(info["sides"]):  # a triangle has no opposite sides
            filled.add(p)
            continue
        want = [sum(t_cnt[kid[info["segs"][g]["key"]]] for g in sd) for sd in info["sides"]]
        if any(max(x, y) > 1.8 * min(x, y) and abs(x - y) > 3 for x, y in ((want[0], want[2]), (want[1], want[3]))):
            filled.add(p)
    unresolved = 0
    while True:
        gridded = [p for p in pat_info if p not in filled]
        C = np.concatenate([side_rows[p] for p in gridded]) if gridded else np.zeros((0, K))
        owner = np.repeat(np.array(gridded, int), 2)
        keep = np.any(C, axis=1)
        C, owner = C[keep], owner[keep]
        cnt = t_cnt.copy()
        if len(C):
            cnt = t_cnt - C.T @ linalg.lstsq(C @ C.T, C @ t_cnt, rcond=None)[0]
        # how far each segment is from the size it should have
        off = np.abs(np.log(np.maximum(cnt, 0.3) / t_cnt)) * (np.abs(cnt - t_cnt) > 2)
        if len(C) and off.max() > math.log(1.6):
            strain = (np.abs(C) * off).max(1) + 1e-3 * np.abs(C @ t_cnt)
            filled.add(int(owner[int(np.argmax(strain))]))
            continue
        cnt = np.maximum(1, np.rint(cnt)).astype(int)
        if len(C):
            cnt = _integer_repair(C, cnt, t_cnt)
            bad = np.nonzero(C @ cnt)[0]
            if len(bad):
                filled.update(owner[bad].tolist())
        break

    # --- global vertices -------------------------------------------------
    gpos = []
    corner_gid = {}
    seg_pts = {}          # key -> (ids (n+1), pts (n+1,3)) canonical direction

    def new_vertex(co):
        gpos.append(co)
        return len(gpos) - 1

    def canon_points(key, vs_canon):
        if key in seg_pts:
            return seg_pts[key]
        nseg = int(cnt[kid[key]])
        pts3 = P3[vs_canon]
        seg_poly[key] = pts3
        d = np.linalg.norm(pts3[1:] - pts3[:-1], axis=1)
        cum = np.concatenate([[0], np.cumsum(d)])
        tot = cum[-1] if cum[-1] > 0 else 1.0
        out = np.zeros((nseg + 1, 3))
        # graded spacing: points are uniform in cumulative DENSITY, so a
        # painted area gets smaller quads that blend into its surroundings
        if vmult is not None:
            em = 0.5 * (vmult[vs_canon[1:]] + vmult[vs_canon[:-1]])
        else:
            em = np.ones(len(d))
        cumw = np.concatenate([[0], np.cumsum(d * em)])
        totw = cumw[-1] if cumw[-1] > 0 else 1.0
        sfrac = np.zeros(nseg + 1)
        for j in range(nseg + 1):
            sw = totw * j / nseg
            q = int(np.clip(np.searchsorted(cumw, sw, side="right") - 1, 0, len(d) - 1))
            fw = (sw - cumw[q]) / ((cumw[q + 1] - cumw[q]) if cumw[q + 1] > cumw[q] else 1.0)
            s = cum[q] + fw * d[q]
            sfrac[j] = s / tot
            f = fw
            out[j] = pts3[q] * (1 - f) + pts3[q + 1] * f
        ids = np.zeros(nseg + 1, np.int64)
        for j in range(nseg + 1):
            if j in (0, nseg):
                w = key[0] if j == 0 else key[-1]
                if w not in corner_gid:
                    corner_gid[w] = new_vertex(out[j])
                ids[j] = corner_gid[w]
            else:
                ids[j] = new_vertex(out[j])
        seg_pts[key] = (ids, out, sfrac)
        return seg_pts[key]

    faces, face_pat, face_uv, report_skipped = [], [], [], []
    seam_edges = set()
    fixed_total = 0
    for at_, (p, info) in enumerate(pat_info.items()):
        if progress:
            progress(at_ / len(pat_info))
        segs, sides, lp = info["segs"], info["sides"], info["loop"]
        side_cnt = [sum(int(cnt[kid[segs[g]["key"]]]) for g in s) for s in sides]
        as_grid = p not in filled and side_cnt[0] == side_cnt[2] and side_cnt[1] == side_cnt[3]
        nu, nv = side_cnt[0], side_cnt[1]

        # border points per side, in loop direction (ids, 3D, flat)
        side_ids, side_flat, loop_param = [], [], {}
        fpoly = {}
        sedge_p = [[], [], [], []]
        for si, sg_list in enumerate(sides):
            ids_s, flat_s = [], []
            c0 = 0
            for g in sg_list:
                sg = segs[g]
                vs = sg["vs"]
                nseg = int(cnt[kid[sg["key"]]])
                vs_c = vs[::-1] if sg["rev"] else vs
                ids_c, _pts, sfrac = canon_points(sg["key"], vs_c)
                for q_ in range(nseg):  # by place: a sleeve is sewn to itself, one seam with two outlines
                    fpoly[(si, len(sedge_p[si]))] = L[vs_c]
                    sedge_p[si].append((sg["key"], (nseg - 1 - q_) if sg["rev"] else q_,
                                        sg["rev"], key_inst.get(sg["key"], 0) > 1))
                # flat points along this pattern's own polyline (canonical dir)
                pts3 = P3[vs_c]
                d = np.linalg.norm(pts3[1:] - pts3[:-1], axis=1)
                cum = np.concatenate([[0], np.cumsum(d)])
                tot = cum[-1] if cum[-1] > 0 else 1.0
                fl = np.zeros((nseg + 1, 2))
                for j in range(nseg + 1):
                    s = tot * sfrac[j]
                    q = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(d) - 1))
                    f = (s - cum[q]) / (d[q] if d[q] > 0 else 1.0)
                    fl[j] = L[vs_c[q]] * (1 - f) + L[vs_c[q + 1]] * f
                if sg["rev"]:
                    ids_loop, fl_loop = ids_c[::-1], fl[::-1]
                else:
                    ids_loop, fl_loop = ids_c, fl
                # arc fraction per polyline vertex in loop direction
                pl3 = P3[vs]
                dl = np.linalg.norm(pl3[1:] - pl3[:-1], axis=1)
                cl = np.concatenate([[0], np.cumsum(dl)])
                cl = cl / (cl[-1] if cl[-1] > 0 else 1.0)
                # polyline vertex -> index space (inverse of the graded spacing)
                cc = (1.0 - cl)[::-1] if sg["rev"] else cl
                idx_c = np.interp(cc, sfrac, np.arange(nseg + 1))
                idx_l = (nseg - idx_c[::-1]) if sg["rev"] else idx_c
                for vi, v in enumerate(vs):
                    loop_param[(si, v, g)] = c0 + idx_l[vi]
                if key_inst.get(sg["key"], 0) > 1:
                    ic = ids_c.tolist()
                    for q_ in range(len(ic) - 1):
                        seam_edges.add((min(ic[q_], ic[q_ + 1]), max(ic[q_], ic[q_ + 1])))
                if ids_s:
                    ids_loop, fl_loop = ids_loop[1:], fl_loop[1:]
                ids_s.extend(ids_loop.tolist())
                flat_s.extend(fl_loop.tolist())
                c0 += nseg
            side_ids.append(np.array(ids_s, dtype=np.int64))
            side_flat.append(np.array(flat_s, dtype=float).reshape(-1, 2))  # a triangle has an empty side

        # boundary -> square, Tutte map
        Fp = F[fp == p]
        verts_p = np.unique(Fp)
        loc = {int(v): i for i, v in enumerate(verts_p)}
        Lloc, Ploc = L[verts_p], P3[verts_p]
        tl = np.searchsorted(verts_p, Fp)
        # fill inner holes with a centroid fan so the map covers the square
        _outer, holes = _outer_loop(Fp, L, want_all=True)
        if holes:
            extraL, extraP, extraT = [], [], []
            base = len(Lloc)
            for hl in holes:
                li = [loc[int(v)] for v in hl]
                extraL.append(L[hl].mean(0))
                extraP.append(P3[hl].mean(0))
                c = base + len(extraL) - 1
                for k in range(len(li)):
                    extraT.append([li[(k + 1) % len(li)], li[k], c])
            Lloc = np.vstack([Lloc, np.array(extraL)])
            Ploc = np.vstack([Ploc, np.array(extraP)])
            tl = np.vstack([tl, np.array(extraT)])
        loop_local, bnd_uv = [], []
        seen = set()
        for si, sg_list in enumerate(sides):
            T = side_cnt[si]
            for g in sg_list:
                for v in segs[g]["vs"]:
                    if v in seen:
                        continue
                    seen.add(v)
                    t = loop_param[(si, v, g)] / T
                    uv = [(t, 0.0), (1.0, t), (1.0 - t, 1.0), (0.0, 1.0 - t)][si]
                    loop_local.append(loc[int(v)])
                    bnd_uv.append(uv)
        if not as_grid and adaptive:  # once the levels along its seams are settled
            outlines[p] = dict(ids=side_ids, flat=side_flat, sedge=sedge_p, fpoly=fpoly, Lloc=Lloc, Ploc=Ploc,
                               tl=tl, verts_p=verts_p)
            continue
        if not as_grid:
            ring = np.concatenate([i[:-1] for i in side_ids]).tolist()
            pts, made = _fill_outline(np.concatenate([f[:-1] for f in side_flat]), base_len)
            inner = pts[len(ring):]
            if len(inner):
                q_ti, q_bc = _locate_flat(Lloc, tl, inner)
                lost = np.nonzero(q_ti < 0)[0]
                for k in lost:  # just outside a coarse outline: take the nearest point
                    v = int(np.argmin(((Lloc - inner[k]) ** 2).sum(1)))
                    hit = np.argwhere(tl == v)[0]
                    q_ti[k], q_bc[k] = hit[0], np.eye(3)[hit[1]]
                co3 = (Ploc[tl[q_ti]] * q_bc[:, :, None]).sum(1)
                ring += [new_vertex(co) for co in co3]
            for f in made:
                f = f[::-1] if flat_cw[p] else f
                faces.append([int(ring[i]) for i in f])
                face_uv.append([pts[i] for i in f])
                face_pat.append(p)
            continue
        X = _tutte(Lloc, tl, np.array(loop_local), np.array(bnd_uv))
        ti, bc = _pull_back(X, tl, nu, nv)

        # assemble grid
        gid = -np.ones((nu + 1, nv + 1), np.int64)
        gfl = np.zeros((nu + 1, nv + 1, 2))
        gid[:, 0], gfl[:, 0] = side_ids[0], side_flat[0]
        gid[nu, :], gfl[nu, :] = side_ids[1], side_flat[1]
        gid[:, nv], gfl[:, nv] = side_ids[2][::-1], side_flat[2][::-1]
        gid[0, :], gfl[0, :] = side_ids[3][::-1], side_flat[3][::-1]
        if nu > 1 and nv > 1:
            tri_l = tl[ti]                             # (nu-1,nv-1,3) local ids
            co3 = (Ploc[tri_l] * bc[..., None]).sum(2)
            cof = (Lloc[tri_l] * bc[..., None]).sum(2)
            if relax > 0:
                # even out the grid in the flat pattern, then re-project to 3D
                full = gfl.copy()
                full[1:nu, 1:nv] = cof
                sm = _relax_grid(full, relax)[1:nu, 1:nv]
                q_ti, q_bc = _locate_flat(Lloc, tl, sm.reshape(-1, 2))
                good = q_ti >= 0
                co3f = co3.reshape(-1, 3).copy()
                cof_f = cof.reshape(-1, 2).copy()
                if good.any():
                    tri2 = tl[q_ti[good]]
                    co3f[good] = (Ploc[tri2] * q_bc[good][:, :, None]).sum(1)
                    cof_f[good] = sm.reshape(-1, 2)[good]
                co3 = co3f.reshape(co3.shape)
                cof = cof_f.reshape(cof.shape)
            for i in range(1, nu):
                for j in range(1, nv):
                    gid[i, j] = new_vertex(co3[i - 1, j - 1])
            gfl[1:nu, 1:nv] = cof

        if adaptive:
            pdata[p] = dict(nu=nu, nv=nv, gid=gid, gfl=gfl, Lloc=Lloc, Ploc=Ploc, tl=tl,
                            verts_p=verts_p, sedge=sedge_p, X=X, fpoly=fpoly)
            continue
        flip = bool(flat_cw[p])
        for i in range(nu):
            for j in range(nv):
                q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if flip:
                    q = q[::-1]
                faces.append([int(gid[a, b]) for a, b in q])
                face_uv.append([gfl[a, b] for a, b in q])
                face_pat.append(p)

    if adaptive and (pdata or outlines):
        _emit_adaptive(np, pdata, vcell, maxlevel, LF, cnt, kid, seg_poly, new_vertex, gpos,
                       flat_cw, faces, face_pat, face_uv, seam_edges, outlines, edge_length)

    return dict(
        verts=np.array(gpos), faces=faces, face_pat=np.array(face_pat, np.int32),
        face_uv=face_uv, skipped=report_skipped, unresolved=unresolved,
        patterns=len(pat_info),
        seam_edges=seam_edges,
    )


def _emit_adaptive(np, pdata, vcell, maxlevel, LF, cnt, kid, seg_poly, new_vertex, gpos,
                   flat_cw, faces, face_pat, face_uv, seam_edges, outlines, edge_length):
    """Per-cell refinement levels, 2:1 balanced and matched across seams, then an
    all-quad split of the resulting quadtree leaves (hanging nodes -> 3/5 poles)."""
    # --- desired level per base cell from the density field -----------------
    lvl = {}
    for p, d in pdata.items():
        nu, nv, gfl = d["nu"], d["nv"], d["gfl"]
        cf = 0.25 * (gfl[:-1, :-1] + gfl[1:, :-1] + gfl[1:, 1:] + gfl[:-1, 1:])
        ti_, bc_ = _locate_flat(d["Lloc"], d["tl"], cf.reshape(-1, 2))
        vm = np.concatenate([vcell[d["verts_p"]], np.ones(len(d["Lloc"]) - len(d["verts_p"]))])
        m = np.ones(len(ti_))
        g = ti_ >= 0
        if g.any():
            m[g] = (vm[d["tl"][ti_[g]]] * bc_[g]).sum(1)
        lv = np.clip(np.floor(np.log2(np.maximum(m, 1e-6)) + 0.5), 0, maxlevel).astype(int)
        lvl[p] = lv.reshape(nu, nv)

    def balance(lv):
        while True:
            m = lv.copy()
            m[1:, :] = np.maximum(m[1:, :], lv[:-1, :] - 1)
            m[:-1, :] = np.maximum(m[:-1, :], lv[1:, :] - 1)
            m[:, 1:] = np.maximum(m[:, 1:], lv[:, :-1] - 1)
            m[:, :-1] = np.maximum(m[:, :-1], lv[:, 1:] - 1)
            if (m == lv).all():
                return lv
            lv = m

    def bcell(si, e, nu, nv):
        return ((e, 0), (nu - 1, e), (nu - 1 - e, nv - 1), (0, nv - 1 - e))[si]

    def level_at(d, points):
        """How many halvings the density asks for at flat points of a pattern."""
        ti_, bc_ = _locate_flat(d["Lloc"], d["tl"], points)
        vm = np.concatenate([vcell[d["verts_p"]], np.ones(len(d["Lloc"]) - len(d["verts_p"]))])
        m = np.ones(len(ti_))
        g = ti_ >= 0
        if g.any():
            m[g] = (vm[d["tl"][ti_[g]]] * bc_[g]).sum(1)
        for k in np.nonzero(~g)[0]:  # on the very edge
            m[k] = vm[int(np.argmin(((d["Lloc"] - points[k]) ** 2).sum(1)))]
        return np.clip(np.floor(np.log2(np.maximum(m, 1e-6)) + 0.5), 0, maxlevel).astype(int)

    # --- agree on border edge levels across seams ---------------------------
    E = {}
    for d in outlines.values():
        for si in range(4):
            fl = d["flat"][si]
            want = level_at(d, (fl[1:] + fl[:-1]) / 2)
            for e, (key, j, _rev, _sh) in enumerate(d["sedge"][si]):
                E[(key, j)] = max(int(want[e]), E.get((key, j), 0))
    for _ in range(200):
        changed = False
        for p, d in pdata.items():
            nu, nv = d["nu"], d["nv"]
            lv = balance(lvl[p])
            for si in range(4):
                for e, (key, j, _rev, _sh) in enumerate(d["sedge"][si]):
                    c = bcell(si, e, nu, nv)
                    v = max(int(lv[c]), E.get((key, j), 0))
                    if v > lv[c]:
                        lv[c] = v
                        changed = True
                    if v > E.get((key, j), 0):
                        E[(key, j)] = v
                        changed = True
            if not np.array_equal(lv, lvl[p]):
                changed = True
            lvl[p] = lv
        if not changed:
            break
    for p in pdata:
        lvl[p] = balance(lvl[p])

    # --- shared border vertices -------------------------------------------
    seg_cum = {}
    bord_ids = {}

    def border_vertex(key, j, fn):
        k3 = (key, j, fn)
        if k3 in bord_ids:
            return bord_ids[k3]
        pts = seg_poly[key]
        if key not in seg_cum:
            dd = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
            seg_cum[key] = np.concatenate([[0], np.cumsum(dd)])
        cum = seg_cum[key]
        nseg = int(cnt[kid[key]])
        s = cum[-1] * (j + fn / LF) / nseg
        q = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(cum) - 2))
        den = cum[q + 1] - cum[q]
        f = (s - cum[q]) / den if den > 0 else 0.0
        bord_ids[k3] = new_vertex(pts[q] * (1 - f) + pts[q + 1] * f)
        return bord_ids[k3]

    for p, d in pdata.items():
        nu, nv, gid, gfl = d["nu"], d["nv"], d["gid"], d["gfl"]
        sedge, lv = d["sedge"], lvl[p]

        def edge_info(u, v):
            if u[1] == 0 and v[1] == 0:
                return 0, min(u[0], v[0]) // LF
            if u[0] == nu * LF and v[0] == nu * LF:
                return 1, min(u[1], v[1]) // LF
            if u[1] == nv * LF and v[1] == nv * LF:
                return 2, nu - 1 - min(u[0], v[0]) // LF
            if u[0] == 0 and v[0] == 0:
                return 3, nv - 1 - min(u[1], v[1]) // LF
            return -1, 0

        quads, seam_pairs = [], []
        for ci in range(nu):
            for cj in range(nv):
                l = int(lv[ci, cj])
                n, s = 1 << l, LF >> l
                for a in range(n):
                    for b in range(n):
                        x0, y0 = ci * LF + a * s, cj * LF + b * s
                        poly = [(x0, y0)]
                        if b == 0 and cj > 0 and lv[ci, cj - 1] == l + 1:
                            poly.append((x0 + s // 2, y0))
                        poly.append((x0 + s, y0))
                        if a == n - 1 and ci < nu - 1 and lv[ci + 1, cj] == l + 1:
                            poly.append((x0 + s, y0 + s // 2))
                        poly.append((x0 + s, y0 + s))
                        if b == n - 1 and cj < nv - 1 and lv[ci, cj + 1] == l + 1:
                            poly.append((x0 + s // 2, y0 + s))
                        poly.append((x0, y0 + s))
                        if a == 0 and ci > 0 and lv[ci - 1, cj] == l + 1:
                            poly.append((x0, y0 + s // 2))
                        C = (x0 + s // 2, y0 + s // 2)
                        m = len(poly)
                        mids = [((poly[k][0] + poly[(k + 1) % m][0]) // 2,
                                 (poly[k][1] + poly[(k + 1) % m][1]) // 2) for k in range(m)]
                        for k in range(m):
                            quads.append((poly[k], mids[k], C, mids[k - 1]))
                            u, v = poly[k], poly[(k + 1) % m]
                            si, e = edge_info(u, v)
                            if si >= 0 and sedge[si][e][3]:
                                seam_pairs.append((u, mids[k]))
                                seam_pairs.append((mids[k], v))

        pts = sorted({q for quad in quads for q in quad})
        arr = np.array(pts, np.int64)
        ci_ = np.minimum(arr[:, 0] // LF, nu - 1)
        cj_ = np.minimum(arr[:, 1] // LF, nv - 1)
        aa = ((arr[:, 0] - ci_ * LF) / LF)[:, None]
        bb = ((arr[:, 1] - cj_ * LF) / LF)[:, None]

        def bil(G):
            return ((1 - aa) * (1 - bb) * G[ci_, cj_] + aa * (1 - bb) * G[ci_ + 1, cj_]
                    + aa * bb * G[ci_ + 1, cj_ + 1] + (1 - aa) * bb * G[ci_, cj_ + 1])

        flat_pts = bil(gfl)
        # Coarse cells that came out non-convex or inverted (tapered, curved or
        # narrow patterns) would give folded sub-quads under bilinear splitting.
        # Their points are taken straight from the injective Tutte map instead.
        g00, g10, g11, g01 = gfl[:-1, :-1], gfl[1:, :-1], gfl[1:, 1:], gfl[:-1, 1:]

        def _cr(a, b, c):
            return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
        cmin = np.minimum(np.minimum(_cr(g00, g10, g01), _cr(g10, g11, g00)),
                          np.minimum(_cr(g11, g01, g10), _cr(g01, g00, g11)))
        csc = np.sqrt(np.maximum(np.abs(0.5 * (_cr(g00, g10, g01) + _cr(g11, g01, g10))), 1e-18))
        badc = cmin < 0.15 * csc
        bad_pt = badc[ci_, cj_].copy()
        a0 = (aa[:, 0] == 0) & (ci_ > 0)
        b0 = (bb[:, 0] == 0) & (cj_ > 0)
        bad_pt |= a0 & badc[np.maximum(ci_ - 1, 0), cj_]
        bad_pt |= b0 & badc[ci_, np.maximum(cj_ - 1, 0)]
        bad_pt |= a0 & b0 & badc[np.maximum(ci_ - 1, 0), np.maximum(cj_ - 1, 0)]
        d["n_bad_cells"] = int(badc.sum())
        if bad_pt.any() and d.get("X") is not None:
            uvq = np.stack([arr[:, 0] / (nu * LF), arr[:, 1] / (nv * LF)], axis=1)[bad_pt]
            tq, bq = _locate_flat(d["X"], d["tl"], uvq)
            okq = tq >= 0
            if okq.any():
                fl_new = (d["Lloc"][d["tl"][tq[okq]]] * bq[okq][:, :, None]).sum(1)
                sel = np.nonzero(bad_pt)[0][okq]
                flat_pts[sel] = fl_new
        idmap, interior, bflat = {}, [], {}
        for k, (I, J) in enumerate(pts):
            if I % LF == 0 and J % LF == 0:
                idmap[(I, J)] = int(gid[I // LF, J // LF])
            elif J == 0 or I == nu * LF or J == nv * LF or I == 0:
                if J == 0:
                    si, e, t = 0, I // LF, I % LF
                elif I == nu * LF:
                    si, e, t = 1, J // LF, J % LF
                elif J == nv * LF:
                    ce = -(-I // LF)
                    si, e, t = 2, nu - ce, ce * LF - I
                else:
                    ce = -(-J // LF)
                    si, e, t = 3, nv - ce, ce * LF - J
                key, j, rev, _sh = sedge[si][e]
                fn_ = (LF - t) if rev else t
                idmap[(I, J)] = border_vertex(key, j, fn_)
                if (si, e) in d["fpoly"]:
                    cum_ = seg_cum[key]
                    s_ = cum_[-1] * (j + fn_ / LF) / int(cnt[kid[key]])
                    q_ = int(np.clip(np.searchsorted(cum_, s_, side="right") - 1, 0, len(cum_) - 2))
                    den_ = cum_[q_ + 1] - cum_[q_]
                    f_ = (s_ - cum_[q_]) / den_ if den_ > 0 else 0.0
                    fp_ = d["fpoly"][(si, e)]
                    bflat[k] = fp_[q_] * (1 - f_) + fp_[q_ + 1] * f_
            else:
                interior.append(k)
        if interior:
            ga = np.array(gpos)
            co_bil = bil(ga[gid])[interior]
            ti_, bc_ = _locate_flat(d["Lloc"], d["tl"], flat_pts[interior])
            good = ti_ >= 0
            co = co_bil.copy()
            if good.any():
                co[good] = (d["Ploc"][d["tl"][ti_[good]]] * bc_[good][:, :, None]).sum(1)
            for row, k in enumerate(interior):
                idmap[pts[k]] = new_vertex(co[row])
        for k, v_ in bflat.items():
            flat_pts[k] = v_
        fpos = {pt: flat_pts[k] for k, pt in enumerate(pts)}

        flip = bool(flat_cw[p])
        for quad in quads:
            q = quad[::-1] if flip else quad
            faces.append([idmap[x] for x in q])
            face_uv.append([fpos[x] for x in q])
            face_pat.append(p)
        for u, v in seam_pairs:
            a_, b_ = idmap[u], idmap[v]
            seam_edges.add((min(a_, b_), max(a_, b_)))

    # --- patterns no grid fits: the same border, filled freely ---------------
    for p, d in outlines.items():
        ring, flat = [], []
        for si in range(4):
            for e, (key, j, rev, shared) in enumerate(d["sedge"][si]):
                parts = 2 << E.get((key, j), 0)
                ids, places = [int(d["ids"][si][e])], [d["flat"][si][e]]
                for k in range(1, parts):
                    fn_ = k * LF // parts
                    fn_ = LF - fn_ if rev else fn_
                    ids.append(border_vertex(key, j, fn_))
                    cum_ = seg_cum[key]
                    s_ = cum_[-1] * (j + fn_ / LF) / int(cnt[kid[key]])
                    places.append([np.interp(s_, cum_, d["fpoly"][(si, e)][:, c]) for c in (0, 1)])
                if shared:
                    for u, v in zip(ids, ids[1:] + [int(d["ids"][si][e + 1])]):
                        seam_edges.add((min(u, v), max(u, v)))
                ring += ids
                flat += places
        pts, made = _fill_outline(np.array(flat, float), edge_length, lambda q: level_at(d, q), maxlevel)
        inner = pts[len(ring):]
        if len(inner):
            q_ti, q_bc = _locate_flat(d["Lloc"], d["tl"], inner)
            for k in np.nonzero(q_ti < 0)[0]:
                v = int(np.argmin(((d["Lloc"] - inner[k]) ** 2).sum(1)))
                hit = np.argwhere(d["tl"] == v)[0]
                q_ti[k], q_bc[k] = hit[0], np.eye(3)[hit[1]]
            ring += [new_vertex(co) for co in (d["Ploc"][d["tl"][q_ti]] * q_bc[:, :, None]).sum(1)]
        for f in made:
            f = f[::-1] if flat_cw[p] else f
            faces.append([int(ring[i]) for i in f])
            face_uv.append([pts[i] for i in f])
            face_pat.append(p)


def make_object(context, obj, res, name_suffix="_Retopo"):
    import numpy as np
    # Pinched patterns collapse a side to one point: quads touching it have a
    # repeated vertex. Turn them into triangles (or drop if fully collapsed).
    faces, fuv, fpat, seen_faces = [], [], [], set()
    for f, uvs_, pv in zip(res["faces"], res["face_uv"], res["face_pat"]):
        if len(set(f)) == len(f):
            nf_, nu_ = list(f), list(uvs_)
        else:
            nf_, nu_ = [], []
            for k, v in enumerate(f):
                if v != f[k - 1]:
                    nf_.append(v)
                    nu_.append(uvs_[k])
            if len(set(nf_)) != len(nf_) or len(nf_) < 3:
                continue
        key_ = tuple(sorted(nf_))
        if key_ in seen_faces:
            continue
        seen_faces.add(key_)
        faces.append(nf_)
        fuv.append(nu_)
        fpat.append(pv)
    res = dict(res, faces=faces, face_uv=fuv, face_pat=np.array(fpat, np.int32))
    me = bpy.data.meshes.new(obj.name + name_suffix)
    me.from_pydata(res["verts"].tolist(), [], res["faces"])
    me.update()
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    uv = me.uv_layers.new(name="UVMap")
    flat = np.array([c for f in res["face_uv"] for c in f], np.float32)
    uv.data.foreach_set("uv", flat.reshape(-1))
    at = me.attributes.new("md_pattern", "INT", "FACE")
    at.data.foreach_set("value", res["face_pat"])
    # UV seams where patterns meet or the mesh ends
    ne = len(me.edges)
    E = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    key = {}
    for fi, f in enumerate(res["faces"]):
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            key.setdefault((min(a, b), max(a, b)), set()).add(int(res["face_pat"][fi]))
    seam = np.array([len(key[(min(a, b), max(a, b))]) != 1 or False for a, b in E.tolist()])
    # edges used by one face only are borders too
    cntf = {}
    for f in res["faces"]:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            cntf[(min(a, b), max(a, b))] = cntf.get((min(a, b), max(a, b)), 0) + 1
    seam |= np.array([cntf[(min(a, b), max(a, b))] == 1 for a, b in E.tolist()])
    seam |= np.array([(min(a, b), max(a, b)) in res["seam_edges"] for a, b in E.tolist()])
    me.edges.foreach_set("use_seam", seam)
    sides.sharpen(me)
    new = bpy.data.objects.new(obj.name + name_suffix, me)
    context.scene.collection.objects.link(new)
    new.matrix_world = obj.matrix_world
    new["stitcher_source"] = obj.name
    names = list(obj.get("md_pattern_names", []))
    if names:
        new["md_pattern_names"] = names
    return new


def _square_fit_targets(np, P, quads, n, qdeg, scale_blend=0.5):
    """Per-vertex target = average over incident quads of the corner of the
    best-fit square (same centre, orientation from the quad, size blended
    between the quad's own and its neighbourhood so grading survives)."""
    q = P[quads]                                   # (m,4,3)
    c = q.mean(1)
    nrm = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    nl = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(nl, 1e-20)
    u = q - c[:, None, :]
    nx = lambda v: np.cross(nrm[:, None, :], v)
    r = np.stack([u[:, 0], -nx(u[:, 1][:, None, :])[:, 0], -u[:, 2], nx(u[:, 3][:, None, :])[:, 0]], 1)
    R = r.mean(1)                                  # dominant radius vector
    mag = np.linalg.norm(R, axis=1)
    # smooth size over same-scale neighbours only (ratio ~1), keeps 2:1 steps
    if scale_blend > 0:
        sm = np.bincount(quads.ravel(), np.repeat(mag, 4), n) / np.maximum(qdeg, 1)
        tgt = sm[quads].mean(1)
        ok = (tgt / np.maximum(mag, 1e-12) > 0.7) & (tgt / np.maximum(mag, 1e-12) < 1.4)
        newmag = np.where(ok, mag * (1 - scale_blend) + tgt * scale_blend, mag)
        R = R * (newmag / np.maximum(mag, 1e-12))[:, None]
    ideal = np.stack([R, nx(R[:, None, :])[:, 0], -R, -nx(R[:, None, :])[:, 0]], 1) + c[:, None, :]
    acc = np.zeros_like(P)
    for k in range(4):
        for ax in range(3):
            acc[:, ax] += np.bincount(quads[:, k], ideal[:, k, ax], n)
    return acc / np.maximum(qdeg, 1)[:, None]


def _ints(collection, name, count):
    import numpy as np
    out = np.empty(count, np.int32)
    collection.foreach_get(name, out)
    return out


def read_quads(retopo):
    """Everything ``relax_arrays`` needs to know about a retopo mesh."""
    import numpy as np
    me = retopo.data
    P = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", P)
    seam = np.empty(len(me.edges), bool)
    me.edges.foreach_get("use_seam", seam)
    uv = np.zeros(len(me.loops) * 2)
    if len(me.uv_layers):
        me.uv_layers[0].data.foreach_get("uv", uv)
    return dict(
        P=P.reshape(-1, 3), seam=seam, uv=uv.reshape(-1, 2),
        E=_ints(me.edges, "vertices", len(me.edges) * 2).reshape(-1, 2),
        faces=[tuple(p.vertices) for p in me.polygons],
        pat=_ints(me.attributes["md_pattern"].data, "value", len(me.polygons)),
    )


def read_surface(source):
    """The detailed garment's surface as arrays."""
    import numpy as np
    me = source.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    return dict(
        co=co.reshape(-1, 3),
        F=_ints(me.polygons, "vertices", len(me.polygons) * 3).reshape(-1, 3),
        pat=_ints(me.attributes["md_pattern"].data, "value", len(me.polygons)),
    )


def relax_snap(retopo, source, iterations=8, strength=0.6, keep_seams=False, **options):
    """Smooth a retopo mesh and snap it back onto the source garment."""
    quads = read_quads(retopo)
    P, moved = relax_arrays(quads, read_surface(source), iterations, strength, keep_seams, **options)
    retopo.data.vertices.foreach_set("co", P.reshape(-1))
    if "turned" in quads:
        _start_later(retopo.data, quads["turned"])
    retopo.data.update()
    return moved


def relax_arrays(quad_mesh, surface, iterations=8, strength=0.6, keep_seams=False, shape=True,
                 scale_blend=0.5, slide_borders=True, corner_cos=0.82, progress=None):
    """Smooth interior vertices and snap them back onto the source garment
    (each vertex only onto its own pattern's surface). Does not touch
    Blender's data, so it may run in a thread.

    Open borders always stay put; with keep_seams the pattern seams do too,
    so the result keeps matching the sewn seam lines."""
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    P, E, seam = quad_mesh["P"], quad_mesh["E"], quad_mesh["seam"]
    n, ne = len(P), len(E)

    # open-border edges: used by exactly one face
    use = np.zeros(ne, np.int32)
    ekey = {(min(a, b), max(a, b)): i for i, (a, b) in enumerate(E.tolist())}
    pat_of_v = np.full(n, -1, np.int64)
    pats_of_v = {}
    for vs, pv in zip(quad_mesh["faces"], quad_mesh["pat"].tolist()):
        for k in range(len(vs)):
            a, b = vs[k], vs[(k + 1) % len(vs)]
            ei = ekey.get((min(a, b), max(a, b)))
            if ei is not None:
                use[ei] += 1
        for v in vs:
            pat_of_v[v] = pv
            pats_of_v.setdefault(v, set()).add(pv)
    fixed = np.zeros(n, bool)
    openb = use == 1
    fixed[E[openb].reshape(-1)] = True
    slide_borders = slide_borders and not keep_seams
    if keep_seams or slide_borders:
        fixed[E[seam].reshape(-1)] = True

    # per-pattern BVH of the source surface
    sco, SF, spat = surface["co"], surface["F"], surface["pat"]
    bvhs = {}
    for pv in np.unique(quad_mesh["pat"]).tolist():
        used, local = np.unique(SF[spat == pv], return_inverse=True)
        bvhs[pv] = BVHTree.FromPolygons(sco[used].tolist(), local.reshape(-1, 3).tolist(), epsilon=0.0)

    slide = {}
    if slide_borders and shape:
        from mathutils.kdtree import KDTree
        bmask = openb | seam
        nbr = {}
        for x, y in E[bmask].tolist():
            nbr.setdefault(x, []).append(y)
            nbr.setdefault(y, []).append(x)
        for v, ns in nbr.items():
            if len(ns) != 2:
                continue
            e1, e2 = P[v] - P[ns[0]], P[ns[1]] - P[v]
            c = float(e1 @ e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-20)
            if c >= corner_cos:
                slide[v] = (ns[0], ns[1])
        # dense samples of the source's own pattern outlines: edges used once
        # within their pattern, so joined seams still count
        m = len(sco)
        ends = np.concatenate([SF[:, [0, 1]], SF[:, [1, 2]], SF[:, [2, 0]]]).astype(np.int64)
        ends.sort(axis=1)
        owner = np.tile(spat.astype(np.int64), 3)
        _, first, times = np.unique((owner * m + ends[:, 0]) * m + ends[:, 1],
                                    return_index=True, return_counts=True)
        first = first[(times == 1) & np.isin(owner[first], list(bvhs))]
        se, epat = ends[first], owner[first].tolist()
        step = float(np.median(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1))) / 6.0
        p0, p1 = sco[se[:, 0]], sco[se[:, 1]]
        parts = np.maximum(1, np.ceil(np.linalg.norm(p1 - p0, axis=1) / max(step, 1e-9))).astype(int) + 1
        s_edge = np.repeat(np.arange(len(se)), parts)
        at = np.arange(len(s_edge)) - np.repeat(np.cumsum(parts) - parts, parts)
        t_ = (at / (parts[s_edge] - 1))[:, None]
        samples = p0[s_edge] * (1 - t_) + p1[s_edge] * t_
        s_edge = s_edge.tolist()
        kd = KDTree(len(samples))
        for i, pt in enumerate(samples.tolist()):
            kd.insert(pt, i)
        kd.balance()

        def project_to_border(v, pos):
            want = pats_of_v.get(v, set())
            for co_, i, _d in kd.find_n(Vector(pos.tolist()), 12):
                ei = s_edge[i]
                if epat[ei] in want:
                    a0, d = p0[ei], p1[ei] - p0[ei]
                    t = float(np.clip(((pos - a0) @ d) / (d @ d + 1e-20), 0.0, 1.0))
                    return a0 + d * t
            return pos
        sl_v = np.array(sorted(slide), np.int64)
        sl_a = np.array([slide[v][0] for v in sl_v], np.int64)
        sl_b = np.array([slide[v][1] for v in sl_v], np.int64)

    a, b = E[:, 0], E[:, 1]
    deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    free = np.nonzero(~fixed & (deg > 0))[0]
    # A vertex may never travel further than ~1 local edge length from where the
    # pattern mapping put it. Without this, nearest-surface snapping can jump a
    # vertex of a narrow or overlapping pattern onto a neighbouring layer.
    P0 = P.copy()
    elen = np.linalg.norm(P[a] - P[b], axis=1)
    mel = (np.bincount(a, elen, n) + np.bincount(b, elen, n)) / np.maximum(deg, 1)
    cap = np.maximum(mel, 1e-6)[:, None] * 1.0

    def _clamp(idx):
        d = P[idx] - P0[idx]
        l = np.linalg.norm(d, axis=1, keepdims=True)
        k = np.minimum(1.0, cap[idx] / np.maximum(l, 1e-20))
        P[idx] = P0[idx] + d * k
    quads = np.array([f for f in quad_mesh["faces"] if len(f) == 4], np.int64)
    qdeg = np.bincount(quads.ravel(), minlength=n) if len(quads) else np.zeros(n, int)
    snap = [(v, bvhs[int(pat_of_v[v])]) for v in free.tolist() if int(pat_of_v[v]) in bvhs]
    snap_v = np.array([v for v, _b in snap], np.int64)
    for pass_ in range(iterations):
        if progress:
            progress(pass_ / iterations)
        if shape and len(quads):
            avg = _square_fit_targets(np, P, quads, n, qdeg, scale_blend)
            has = qdeg > 0
            avg[~has] = P[~has]
            # Squaring only makes sense for cells that can become square. Long thin
            # cells (narrow strips, tapered ends) would be forced to overlap their
            # neighbours, so they fall back to plain smoothing.
            q4 = P[quads]
            sl = np.linalg.norm(q4 - np.roll(q4, -1, axis=1), axis=2)
            asp = sl.max(1) / np.maximum(sl.min(1), 1e-9)
            wq = np.clip(1.0 - (asp - 1.6) / 1.6, 0.0, 1.0)
            wv = np.bincount(quads.ravel(), np.repeat(wq, 4), n) / np.maximum(qdeg, 1)
            lap = np.zeros_like(P)
            for c in range(3):
                lap[:, c] = np.bincount(a, P[b, c], n) + np.bincount(b, P[a, c], n)
            lap = lap / np.maximum(deg, 1)[:, None]
            avg = avg * wv[:, None] + lap * (1 - wv)[:, None]
        else:
            acc = np.zeros_like(P)
            for c in range(3):
                acc[:, c] = np.bincount(a, P[b, c], n) + np.bincount(b, P[a, c], n)
            avg = acc / np.maximum(deg, 1)[:, None]
        if slide:
            tv = P[sl_b] - P[sl_a]
            tv /= np.maximum(np.linalg.norm(tv, axis=1, keepdims=True), 1e-20)
            mv = ((avg[sl_v] - P[sl_v]) * tv).sum(1, keepdims=True) * tv * strength
            newp = P[sl_v] + mv
            for k_, v in enumerate(sl_v.tolist()):
                P[v] = project_to_border(v, newp[k_])
            _clamp(sl_v)
        P[free] = P[free] * (1 - strength) + avg[free] * strength
        if snap:
            P[snap_v] = [bv.find_nearest(co)[0] or co
                         for (_v, bv), co in zip(snap, P[snap_v].tolist())]
        _clamp(free)
    if "uv" in quad_mesh:
        way = {}
        if slide:
            way = {v: (lambda pos, v=v: project_to_border(v, pos)) for v in slide}
        _unpinch(P, P0, quad_mesh["faces"], quad_mesh["uv"], bvhs, quad_mesh["pat"], pat_of_v, fixed, way)
        quad_mesh["turned"] = _uncut(P, quad_mesh["faces"], bvhs, pat_of_v, fixed, way, mel)
    return P, int(len(free))


PINCHED = 0.3  # a corner this much smaller than on the pattern has collapsed


def _unpinch(P, P0, faces, uv, bvhs, pat_of_face, pat_of_v, fixed, way, rounds=12):
    """Open faces that collapsed or folded over while the mesh was smoothed.

    Every corner of a face should keep about the size it has on the flat pattern, and
    turn the way the cloth does. Where one does not, the points around it look for a
    better place on the cloth nearby. Changes P; returns how many faces stay pinched."""
    import numpy as np

    n = len(P)
    size = np.array([len(f) for f in faces])
    vert = np.concatenate([np.asarray(f, np.int64) for f in faces])
    start = np.cumsum(size) - size
    face = np.repeat(np.arange(len(faces)), size)
    nxt, prv = np.arange(len(vert)) + 1, np.arange(len(vert)) - 1
    nxt[start + size - 1], prv[start] = start, start + size - 1

    def cross(points):
        return np.cross(points[nxt] - points[np.arange(len(vert))], points[prv] - points[np.arange(len(vert))])

    solid0 = cross(P0[vert])
    flat = np.abs(cross(np.column_stack([uv, np.zeros(len(uv))]))[:, 2])
    long = np.linalg.norm(solid0, axis=1)
    good = flat > 0
    if not good.any():
        return 0
    want = flat * float(np.median(long[good] / flat[good]))
    want = np.maximum(want, 0.15 * np.bincount(face, want)[face] / size[face])  # thin corners of the pattern itself

    # Which way each face should look: as the garment's own cloth does there. The faces
    # themselves cannot tell, some are folded over from the start
    middle = np.stack([np.bincount(face, P0[vert, k]) for k in range(3)], 1) / size[:, None]
    normal0 = np.zeros((len(faces), 3))
    owner = pat_of_face.tolist()
    for f, at in enumerate(middle.tolist()):
        if owner[f] in bvhs:
            normal0[f] = bvhs[owner[f]].find_nearest(at)[1] or (0, 0, 0)

    def quality(corners, points):
        a = points[vert[corners]]
        c = np.cross(points[vert[nxt[corners]]] - a, points[vert[prv[corners]]] - a)
        return np.minimum((c * normal0[face[corners]]).sum(1) / want[corners], 1.0)

    def harm(q):
        return float((np.maximum(2 * PINCHED - np.maximum(q, -1.5), 0) ** 2).sum())

    up = np.stack([np.bincount(vert, normal0[face, k], n) for k in range(3)], 1)
    up /= np.maximum(np.linalg.norm(up, axis=1), 1e-20)[:, None]
    every = np.arange(len(vert))
    q = quality(every, P)
    bad = np.unique(face[q < PINCHED])
    if not len(bad):
        return 0
    order = np.argsort(vert, kind="stable")
    first = np.searchsorted(vert[order], np.arange(n + 1))
    turns = [(np.cos(a), np.sin(a)) for a in np.arange(8) * np.pi / 4]
    for turn in range(rounds):
        moved = False
        around = np.unique(vert[np.isin(face, bad)])
        for v in around.tolist():
            if fixed[v] and v not in way:
                continue
            mine = order[first[v]:first[v + 1]]
            corners = np.concatenate([np.arange(start[f], start[f] + size[f]) for f in face[mine]])
            was = P[v].copy()
            best, place = harm(quality(corners, P)), was
            near = np.concatenate([P[vert[nxt[mine]]], P[vert[prv[mine]]]])
            reach = float(np.median(np.sqrt(want[mine]))) * (0.5 if turn % 2 else 0.2)
            x = np.cross(up[v], (0, 0, 1) if abs(up[v][2]) < 0.9 else (1, 0, 0))
            x /= max(np.linalg.norm(x), 1e-20)
            y = np.cross(up[v], x)
            tries = [P0[v], (P0[v] + was) / 2, near.mean(0), *(was + (x * c + y * s_) * reach for c, s_ in turns)]
            surface = bvhs.get(int(pat_of_v[v]))
            for spot in tries:
                if v in way:
                    spot = np.asarray(way[v](np.asarray(spot, float)))
                elif surface is not None:
                    hit = surface.find_nearest(spot.tolist(), 2 * reach + 1e-9)[0]
                    if hit is None:
                        continue
                    spot = np.array(hit)
                P[v] = spot
                now = harm(quality(corners, P))
                if now < best - 1e-6:
                    best, place = now, spot
            P[v] = place
            moved |= place is not was
        q = quality(every, P)
        was_bad, bad = len(bad), np.unique(face[q < PINCHED])
        if not len(bad) or not moved or (turn % 2 and len(bad) > 0.97 * was_bad):
            break
    return len(bad)



def _uncut(P, faces, bvhs, pat_of_v, fixed, way, size):
    """Quads of cloth folded flat on itself may cut through each other: split them along
    their other diagonal, or move their points a little, along the cloth or off it.
    Changes P; returns the faces to split the other way."""
    import numpy as np

    mesh = facets.Facets(faces)
    if not len(mesh.uncross(P)):
        return mesh.turned
    first, spots = P.copy(), {}
    beside = {}
    for face in faces:
        for k, v in enumerate(face):
            beside.setdefault(v, set()).update((face[k - 1], face[(k + 1) % len(face)]))
    beside = {v: sorted(others) for v, others in beside.items()}

    def ids_of(ids):
        return [v for v in ids.tolist() if v in way or not fixed[v]]

    def tries(v):
        if v not in spots:
            here, reach, found = first[v], float(size[v]), []
            surface = bvhs.get(int(pat_of_v[v]))
            normal = surface.find_nearest(here.tolist())[1] if surface is not None else None
            if normal is not None:
                normal = np.array(normal)
                x = np.cross(normal, (0, 0, 1) if abs(normal[2]) < 0.9 else (1, 0, 0))
                x /= max(np.linalg.norm(x), 1e-20)
                y = np.cross(normal, x)
                for far in (0.12, 0.25):
                    if v not in way:
                        found += [here + normal * far * reach * k for k in (0.4, -0.4, 0.8, -0.8)]
                    for a in np.arange(8) * np.pi / 4:
                        spot = here + (x * np.cos(a) + y * np.sin(a)) * far * reach
                        spot = way[v](spot) if v in way else surface.find_nearest(spot.tolist())[0]
                        if spot is not None:
                            found.append(np.array(spot))
            if v not in way and len(beside.get(v, ())):  # out of line: back between its neighbours
                middle = first[beside[v]].mean(0)
                found += [middle, (middle + here) / 2]
            spots[v] = [s[None] for s in found]
        return [v], spots[v], lambda _k: None

    if len(mesh.loosen(P, ids_of, tries)):
        mesh.uncross(P)
    return mesh.turned


def _start_later(mesh, turned):
    """Quads start one corner further on, which splits them along the other diagonal."""
    import numpy as np

    faces = np.nonzero(turned)[0]
    if not len(faces):
        return
    start = _ints(mesh.polygons, "loop_start", len(mesh.polygons))[faces]
    old = start[:, None] + np.array([1, 2, 3, 0])
    new = start[:, None] + np.arange(4)
    for name in ("vertex_index", "edge_index"):
        values = _ints(mesh.loops, name, len(mesh.loops))
        values[new] = values[old]
        mesh.loops.foreach_set(name, values)
    for layer in mesh.uv_layers:
        uv = np.empty(len(mesh.loops) * 2, np.float32)
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
        uv[new] = uv[old]
        layer.data.foreach_set("uv", uv.reshape(-1))
    mesh.update()


def garment_report(obj):
    """Describe how the patterns are grouped into garments and flag risks."""
    import numpy as np
    A = retopo_prep.analyze_garment(obj, retopo_prep._project_for(bpy.context, obj))
    pid, garment, P3 = A["pid"], A["garment"], A["P3"]
    present = sorted(set(pid.tolist()))
    groups = {}
    for p in present:
        groups.setdefault(int(garment[p]), []).append(p)
    warns = []
    # duplicate / coincident patterns inside one garment
    stats = {}
    for p in present:
        pts = P3[pid == p]
        stats[p] = (len(pts), pts.min(0), pts.max(0))
    for g, ps in groups.items():
        for a in range(len(ps)):
            for b in range(a + 1, len(ps)):
                na, lo_a, hi_a = stats[ps[a]]
                nb, lo_b, hi_b = stats[ps[b]]
                size = float(np.linalg.norm(hi_a - lo_a)) + 1e-9
                if na == nb and np.linalg.norm(lo_a - lo_b) < 0.01 * size and \
                        np.linalg.norm(hi_a - hi_b) < 0.01 * size:
                    warns.append(f"Patterns {ps[a]} and {ps[b]} are identical copies in the same "
                                 f"place — are these two garments?")
    if len(groups) > 1:
        names = ", ".join(f"{len(v)} patterns" for v in groups.values())
        warns.insert(0, f"{len(groups)} separate garments found ({names}); each gets its "
                        f"own retopo result.")
    return groups, warns, A


# Quality tiers. Edge lengths assume a typical garment of ~0.8 m2 and are chosen
# so a shirt/jacket-sized garment lands in the usual quad ranges:
#   Mobile/crowd ~300-500, Game ~1.5-2.5k, Hero ~4-6k, Cinematic ~10k+
# (cf. Reallusion CC clothing guide: jackets 5-12k quads, trousers 3-7k;
#  Futureverse: LOD0 4-10k tris, LOD1 2-6k tris, LOD2 400-800 tris)
QUALITY_PRESETS = {
    "MOBILE": dict(edge_length=0.050, relax=8, snap_iterations=30, density_boost=1.0),
    "GAME": dict(edge_length=0.025, relax=12, snap_iterations=40, density_boost=2.0),
    "HERO": dict(edge_length=0.015, relax=12, snap_iterations=50, density_boost=3.0),
    "CINEMATIC": dict(edge_length=0.009, relax=16, snap_iterations=60, density_boost=4.0),
}


_PRESET_BUSY = False


def _apply_quality(self, context):
    p = QUALITY_PRESETS.get(self.quality)
    if p:
        global _PRESET_BUSY
        _PRESET_BUSY = True
        try:
            for k, v in p.items():
                setattr(self, k, v)
        finally:
            _PRESET_BUSY = False


def _edge_edited(self, context):
    if not _PRESET_BUSY and self.quality != "CUSTOM":
        self.quality = "CUSTOM"


class STITCHER_OT_retopo_native(bpy.types.Operator):
    """Seam-matched quad retopo straight from the MD pattern data"""

    bl_idname = "stitcher.retopo_native"
    bl_label = "Retopo Garment from Patterns"
    bl_options = {"REGISTER", "UNDO"}

    quality: bpy.props.EnumProperty(
        name="Quality", default="GAME", update=_apply_quality,
        items=[("MOBILE", "Mobile / Crowd", "~300-500 quads for a shirt-sized garment (LOD2)"),
               ("GAME", "Game", "~1.5-2.5k quads (standard real-time / LOD1)"),
               ("HERO", "Hero / Close-up", "~4-6k quads (AAA hero character, LOD0)"),
               ("CINEMATIC", "Cinematic / Film", "~10k+ quads (cutscenes, film, subdivision base)"),
               ("CUSTOM", "Custom", "Use the values below")],
        description="Preset that sets edge length, relax, snap and density boost")
    edge_length: FloatProperty(
        name="Edge Length", default=0.025, min=0.002, max=1.0, unit="LENGTH",
        update=_edge_edited, description="Target quad edge length on the garment")
    corner_angle: FloatProperty(
        name="Corner Angle", default=40.0, min=5.0, max=120.0,
        description="Pattern outline turns sharper than this are treated as corners")
    relax: bpy.props.IntProperty(
        name="Relax", default=12, min=0, max=100,
        description="Smoothing passes that even out the quad grid inside each pattern")
    snap_iterations: bpy.props.IntProperty(
        name="Shape & Snap", default=40, min=0, max=60,
        description="Passes that square up the quads (borders slide along seams) and re-project onto the source garment")
    density_boost: FloatProperty(
        name="Density Boost", default=3.0, min=1.0, max=10.0,
        description="Density multiplier where the 'Density' vertex group on the garment is painted to 1.0")
    local_density: BoolProperty(
        name="Local Density", default=True,
        description="Refine only the painted/detected areas and step down to the normal density "
                    "with 3/5-pole quad transitions (uses even edge counts)")
    hide_source: BoolProperty(name="Hide Source", default=True)
    hidden_patterns: BoolProperty(
        name="Include Invisible Fabric", default=False,
        description="Also build patterns whose MD fabric is fully transparent, such as a helper "
                    "petticoat that only shapes the skirt")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and (
            "md_layout" in ob.data.attributes or "md_pattern_origins" in ob)

    def invoke(self, context, event):
        obj = context.active_object
        self._warns = []
        self._area = 0.0
        try:
            _g, self._warns, _A = garment_report(obj)
            P3, Fa = _A["P3"], _A["F"]
            cr = np_cross_area(P3, Fa)
            self._area = float(cr)
        except Exception:
            self._warns = []
        if "md_weld" not in obj.data.attributes:
            self._warns.append("This mesh has no stored garment data (imported with an older "
                               "version). Seams will be re-read from the linked MD project.")
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        col = self.layout.column()
        for w in getattr(self, "_warns", []):
            for chunk in _wrap(w, 58):
                col.label(text=chunk, icon="ERROR" if w.startswith("Patterns") else "INFO")
        if getattr(self, "_warns", []):
            col.separator()
        col.prop(self, "quality")
        col.prop(self, "edge_length")
        a = getattr(self, "_area", 0.0)
        if a > 0 and self.edge_length > 0:
            edge = self.edge_length
            if self.quality != "CUSTOM":
                edge *= min(max(math.sqrt(a / 0.6), 0.2), 1.0)
                if edge < self.edge_length:
                    col.label(text=f"Small garment: {edge * 1000:.0f} mm edges", icon="INFO")
            q = a / edge ** 2
            col.label(text=f"≈ {int(q):,} quads (≈ {int(q * 2):,} tris) before local density",
                      icon="MOD_TRIANGULATE")
        col.prop(self, "corner_angle")
        col.prop(self, "relax")
        col.prop(self, "snap_iterations")
        col.prop(self, "density_boost")
        col.prop(self, "local_density")
        col.prop(self, "hide_source")
        if context.active_object.get("md_hidden_patterns"):
            col.prop(self, "hidden_patterns")

    def execute(self, context):
        obj = context.active_object
        if obj.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        settings = {k: getattr(self, k) for k in (
            "edge_length", "corner_angle", "relax", "snap_iterations", "density_boost", "local_density",
            "hidden_patterns")}
        if self.quality != "CUSTOM":
            settings["edge_length"] *= size_factor(obj)
        return jobs.start(context, "Retopo", self.steps(obj, settings, self.hide_source), self.report)

    @staticmethod
    def steps(obj, settings, hide_source):
        made = yield from retopo_steps(obj, **settings)
        finish_retopo(obj, made, hide_source)
        faces = sum(len(o.data.polygons) for o in made)
        quads = sum(1 for o in made for p in o.data.polygons if p.loop_total == 4)
        return {"INFO"}, (f"{faces:,} faces, {quads / max(faces, 1):.0%} quads"
                          + (f", in {len(made)} garments" if len(made) > 1 else ""))


def size_factor(obj):
    """Presets are meant for a jacket or dress. A bow tie or hat needs smaller quads."""
    area = sum(p.area for p in obj.data.polygons)
    return float(min(max(math.sqrt(area / 0.6), 0.2), 1.0))


def retopo_steps(obj, edge_length=0.025, corner_angle=40.0, relax=12, snap_iterations=40,
                 density_boost=3.0, local_density=True, hidden_patterns=False, low=0.0, high=1.0):
    """A job that builds the retopo of a garment. Returns the new objects."""
    A = retopo_prep.analyze_garment(obj, retopo_prep._project_for(bpy.context, obj))
    density = painted_density(obj)
    skip = set() if hidden_patterns else set(obj.get("md_hidden_patterns", []))
    groups = {}
    for p in sorted(set(A["pid"].tolist()) - skip):
        groups.setdefault(int(A["garment"][p]), []).append(p)
    if not groups:
        raise RuntimeError("this garment has no patterns to work from")

    def build(progress):
        built = []
        for i, (g, pats) in enumerate(sorted(groups.items())):
            res = build_retopo(
                A, density, edge_length, corner_angle, relax, density_boost, set(pats), local_density,
                progress=lambda share, i=i: progress((i + share) / len(groups)))
            if len(res["faces"]):
                built.append((g, res))
        return built

    middle = low + 0.7 * (high - low)
    built = yield jobs.Work("Building quads", low, middle, build)
    if not built:
        raise RuntimeError("no pattern of this garment could be meshed")
    made = [make_object(bpy.context, obj, res, f"_G{g + 1}_Retopo" if len(built) > 1 else "_Retopo")
            for g, res in built]
    if snap_iterations > 0:
        meshes, surface = [read_quads(o) for o in made], read_surface(obj)

        def smooth(progress):
            return [(relax_arrays(m, surface, snap_iterations,
                                  progress=lambda share, i=i: progress((i + share) / len(meshes)))[0], m.get("turned"))
                    for i, m in enumerate(meshes)]

        placed = yield jobs.Work("Smoothing onto the cloth", middle, high, smooth)
        for o, (P, turned) in zip(made, placed):
            o.data.vertices.foreach_set("co", P.reshape(-1))
            if turned is not None:
                _start_later(o.data, turned)
            o.data.update()
    return made


def finish_retopo(obj, made, hide_source=True):
    context = bpy.context
    if hide_source:
        obj.hide_set(True)
        obj.hide_render = True
    if context.mode == "OBJECT":
        for o in context.selected_objects:
            o.select_set(False)
        for o in made:
            o.select_set(True)
        context.view_layer.objects.active = made[0]


def np_cross_area(P3, F):
    import numpy as np
    a, b, c = P3[F[:, 0]], P3[F[:, 1]], P3[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()


def _wrap(text, width):
    words, line, out = text.split(), "", []
    for w in words:
        if len(line) + len(w) + 1 > width:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        out.append(line)
    return out


def compute_auto_density(obj, curvature=1.0, stretch=0.6, sensitivity=0.5, smooth=6):
    """Per-vertex 0..1 'intricacy' weights for the source garment.

    * curvature: how fast the surface normal turns along edges (collars,
      lapels, folds, darts) — high-bend areas need more quads;
    * stretch: draped surface area vs flat pattern area (gathering and
      pulling), where the cloth deforms most;
    sensitivity picks how much of the garment is treated as detailed.
    Weights are averaged across seam welds so both sides of a seam agree."""
    import numpy as np
    me = obj.data
    n = len(me.vertices)
    nf = len(me.polygons)
    P = np.empty(n * 3)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    F = np.empty(nf * 3, np.int64)
    me.polygons.foreach_get("vertices", F)
    F = F.reshape(-1, 3)
    ne = len(me.edges)
    E = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    a, b = E[:, 0], E[:, 1]

    # vertex normals (area weighted) and areas
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    area3 = 0.5 * np.linalg.norm(fn, axis=1)
    vn = np.zeros((n, 3))
    for c in range(3):
        for k in range(3):
            vn[:, c] += np.bincount(F[:, k], fn[:, c], n)
    vn /= np.linalg.norm(vn, axis=1)[:, None] + 1e-12

    def robust(x):
        lo, hi = np.percentile(x, 50), np.percentile(x, 98)
        return np.clip((x - lo) / max(hi - lo, 1e-12), 0.0, 1.0)

    deg = np.maximum(np.bincount(a, minlength=n) + np.bincount(b, minlength=n), 1)
    score = np.zeros(n)
    if curvature > 0:
        ang = np.arccos(np.clip((vn[a] * vn[b]).sum(1), -1, 1))
        el = np.linalg.norm(P[a] - P[b], axis=1) + 1e-9
        k = ang / el
        kv = (np.bincount(a, k, n) + np.bincount(b, k, n)) / deg
        score = np.maximum(score, curvature * robust(kv))
    L = None
    la = me.attributes.get("md_layout")
    if stretch > 0 and la is not None:
        buf = np.empty(n * 3, np.float32)
        la.data.foreach_get("vector", buf)
        L = buf.reshape(-1, 3)[:, :2].astype(np.float64)
        d1, d2 = L[F[:, 1]] - L[F[:, 0]], L[F[:, 2]] - L[F[:, 0]]
        area2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) + 1e-12
        ratio = np.abs(np.log(np.clip(area3 / area2, 1e-3, 1e3)))
        rv = sum(np.bincount(F[:, k], ratio, n) for k in range(3)) / np.maximum(
            sum(np.bincount(F[:, k], minlength=n) for k in range(3)), 1)
        score = np.maximum(score, stretch * robust(rv))

    # sensitivity: lower threshold -> more of the garment counts as detailed
    thr = 1.0 - sensitivity
    w = np.clip((score - 0.5 * thr) / max(1.0 - 0.5 * thr, 1e-6), 0.0, 1.0)

    # smooth over the mesh, then make seam welds agree
    for _ in range(smooth):
        nb = (np.bincount(a, w[b], n) + np.bincount(b, w[a], n)) / deg
        w = np.maximum(w, 0.5 * w + 0.5 * nb)
    wa = me.attributes.get("md_weld")
    if wa is not None:
        wid = np.empty(n, np.int32)
        wa.data.foreach_get("value", wid)
        _, inv = np.unique(wid, return_inverse=True)
        mx = np.zeros(inv.max() + 1)
        np.maximum.at(mx, inv, w)
        w = mx[inv]
    return w


def write_density_group(obj, w, name="Density"):
    import numpy as np
    vg = obj.vertex_groups.get(name)
    if vg is not None:
        obj.vertex_groups.remove(vg)
    vg = obj.vertex_groups.new(name=name)
    q = np.round(np.clip(w, 0, 1) * 20).astype(int)
    for level in range(1, 21):
        idx = np.nonzero(q == level)[0]
        if len(idx):
            vg.add(idx.tolist(), level / 20.0, "REPLACE")
    obj.vertex_groups.active_index = vg.index
    return vg



class STITCHER_OT_retopo_relax(bpy.types.Operator):
    """Square-up quads (shape relaxation) and snap back onto the source garment.
    Seam and border vertices slide along their MD curve"""

    bl_idname = "stitcher.retopo_relax"
    bl_label = "Relax & Snap to Garment"
    bl_options = {"REGISTER", "UNDO"}

    iterations: bpy.props.IntProperty(name="Passes", default=40, min=1, max=500)
    strength: FloatProperty(name="Strength", default=1.0, min=0.05, max=1.0)
    keep_seams: BoolProperty(
        name="Pin Seams", default=False,
        description="Freeze seam and border vertices. Off: they slide along their MD seam/outline "
                    "curve (staying exactly on it) so quads along seams can even out")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return (ob is not None and ob.type == "MESH" and "stitcher_source" in ob
                and bpy.data.objects.get(ob["stitcher_source"]) is not None)

    def execute(self, context):
        ob = context.active_object
        if ob.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        src = bpy.data.objects[ob["stitcher_source"]]
        n = relax_snap(ob, src, self.iterations, self.strength, self.keep_seams)
        self.report({"INFO"}, f"Relaxed {n} vertices")
        return {"FINISHED"}


class STITCHER_OT_retopo_density_group(bpy.types.Operator):
    """Create the 'Density' weight group on the garment and start painting"""

    bl_idname = "stitcher.retopo_density_group"
    bl_label = "Paint Retopo Density"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "MESH"

    def execute(self, context):
        ob = context.active_object
        src = bpy.data.objects.get(ob.get("stitcher_source", "")) or ob
        if src.vertex_groups.get("Density") is None:
            src.vertex_groups.new(name="Density")
        src.vertex_groups.active_index = src.vertex_groups["Density"].index
        src.hide_set(False)
        for o in context.selected_objects:
            o.select_set(False)
        src.select_set(True)
        context.view_layer.objects.active = src
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        self.report({"INFO"}, "Paint weight 1.0 where you want more quads, then run Retopo again")
        return {"FINISHED"}


class STITCHER_OT_retopo_auto_density(bpy.types.Operator):
    """Detect intricate areas (tight curvature, gathering) and fill the Density weights"""

    bl_idname = "stitcher.retopo_auto_density"
    bl_label = "Auto Density"
    bl_options = {"REGISTER", "UNDO"}

    curvature: FloatProperty(
        name="Curvature", default=1.0, min=0.0, max=1.0,
        description="Weight of surface bending (collars, lapels, folds, darts)")
    stretch: FloatProperty(
        name="Stretch", default=0.6, min=0.0, max=1.0,
        description="Weight of draped-vs-flat area change (gathers, pulled cloth)")
    sensitivity: FloatProperty(
        name="Sensitivity", default=0.5, min=0.05, max=1.0,
        description="Higher = more of the garment counts as detailed")
    smooth: IntProperty(
        name="Blend", default=6, min=0, max=40,
        description="How far the detail spreads into the surroundings")

    @classmethod
    def poll(cls, context):
        ob = context.active_object
        return ob is not None and ob.type == "MESH" and "md_layout" in ob.data.attributes

    def execute(self, context):
        ob = context.active_object
        src = bpy.data.objects.get(ob.get("stitcher_source", "")) or ob
        if src.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        w = compute_auto_density(src, self.curvature, self.stretch, self.sensitivity, self.smooth)
        write_density_group(src, w)
        self.report({"INFO"}, f"Auto Density: {int((w > 0.5).sum())} of {len(w)} vertices "
                    "flagged — refine in weight paint, then run Retopo")
        return {"FINISHED"}


classes = (STITCHER_OT_retopo_native, STITCHER_OT_retopo_relax,
           STITCHER_OT_retopo_density_group, STITCHER_OT_retopo_auto_density)


def register():
    safe_register_classes(classes)


def unregister():
    safe_unregister_classes(classes)
