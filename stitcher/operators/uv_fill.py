"""Shape-aware UV packing ("Tight Fit").

The rectangle packer treats every island as its bounding box, which wastes about half
of a tile for garment pieces (curved, tapered, notched). A manual artist nests the
actual shapes against each other and then scales the whole layout up until the tile is
full, so the texels are as dense as the tile allows. This module does the same:

* every island is rasterised once (its true silhouette),
* for a given scale the silhouette is resampled (and rotated) onto a coarse tile grid and
  grown by half the padding,
* shapes are placed largest first at the position that grows the used area least,
  found for all positions at once with an FFT cross-correlation against the tile's
  occupancy,
* the scale is searched so the tile ends up as full as possible.
"""
import math


def build_hires(P, fstart, flen, ncell=160):
    """Rasterise an island (P: loop UVs in metres, min at 0) into a boolean mask.
    Returns (mask[iy, ix], cell size in metres)."""
    import numpy as np
    size = P.max(0)
    cm = max(float(size.max()), 1e-6) / ncell
    W = int(math.ceil(size[0] / cm)) + 2
    H = int(math.ceil(size[1] / cm)) + 2
    mask = np.zeros((H, W), bool)
    Q = P / cm
    for s, l in zip(fstart.tolist(), flen.tolist()):
        pts = Q[s:s + l]
        for k in range(1, l - 1):
            a, b, c = pts[0], pts[k], pts[k + 1]
            x0 = int(math.floor(min(a[0], b[0], c[0])))
            x1 = int(math.floor(max(a[0], b[0], c[0])))
            y0 = int(math.floor(min(a[1], b[1], c[1])))
            y1 = int(math.floor(max(a[1], b[1], c[1])))
            xs = np.arange(x0, x1 + 1) + 0.5
            ys = np.arange(y0, y1 + 1) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(d) < 1e-12:
                continue
            u = ((gx - a[0]) * (c[1] - a[1]) - (gy - a[1]) * (c[0] - a[0])) / d
            v = ((b[0] - a[0]) * (gy - a[1]) - (b[1] - a[1]) * (gx - a[0])) / d
            e = 0.35 / max(abs(d) ** 0.5, 1.0)       # small tolerance so cells touching an edge count
            ins = (u >= -e) & (v >= -e) & (u + v <= 1 + e)
            iy, ix = np.nonzero(ins)
            mask[np.clip(y0 + iy, 0, H - 1), np.clip(x0 + ix, 0, W - 1)] = True
        cx, cy = pts.mean(0)
        mask[min(max(int(cy), 0), H - 1), min(max(int(cx), 0), W - 1)] = True
    return mask, cm


def variant_mask(isl, scale, angle, g, dp):
    """Silhouette of an island at `scale` px/m rotated by `angle`, on a grid of g-pixel
    cells, grown by dp cells. Returns (mask[ny, nx], rotated min corner in px)."""
    import numpy as np
    sc = scale * isl["mult"]
    P = isl["P"] * sc
    c, s = math.cos(angle), math.sin(angle)
    Rm = np.array([[c, -s], [s, c]])
    rot = P @ Rm.T
    bmin, bmax = rot.min(0), rot.max(0)
    nx = int(math.ceil((bmax[0] - bmin[0]) / g)) + 1
    ny = int(math.ceil((bmax[1] - bmin[1]) / g)) + 1
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny))
    hi, cm = isl["hires"], isl["cm"]
    H, W = hi.shape
    out = np.zeros((ny, nx), bool)
    for ox, oy in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
        C = np.stack([bmin[0] + (ix + ox) * g, bmin[1] + (iy + oy) * g], -1)
        p = (C @ Rm) / sc
        jx = np.floor(p[..., 0] / cm).astype(int)
        jy = np.floor(p[..., 1] / cm).astype(int)
        ok = (jx >= 0) & (jy >= 0) & (jx < W) & (jy < H)
        out |= ok & hi[np.clip(jy, 0, H - 1), np.clip(jx, 0, W - 1)]
    if dp > 0:
        m = np.pad(out, dp)
        for _ in range(dp):
            n = m.copy()
            n[1:, :] |= m[:-1, :]
            n[:-1, :] |= m[1:, :]
            n[:, 1:] |= m[:, :-1]
            n[:, :-1] |= m[:, 1:]
            n[1:, 1:] |= m[:-1, :-1]
            n[:-1, :-1] |= m[1:, 1:]
            n[1:, :-1] |= m[:-1, 1:]
            n[:-1, 1:] |= m[1:, :-1]
            m = n
        out = m
    return out, bmin


def pack_tile(items, res, padding, angles, scale, G, strat=0):
    """items: list of (key, island). Returns (placed {key: (x, y, angle)}, left [keys]).
    x, y are the pixel position of the rotated island's min corner (padding excluded)."""
    import numpy as np
    g = res / G
    dp = max(1, int(math.ceil(padding * 0.5 / g)))
    S = G  # only places wholly inside the tile are looked at, so nothing wraps round
    prepared = []
    for key, isl in items:
        vs = []
        for a in angles:
            m, _b = variant_mask(isl, scale, a, g, dp)
            if m.shape[0] <= G and m.shape[1] <= G:
                vs.append((a, m))
        prepared.append((key, isl, vs, max((int(v[1].sum()) for v in vs), default=0)))
    if strat == 2:      # tall pieces first
        prepared.sort(key=lambda t: -max(t[1]["P"].max(0)))
    else:
        prepared.sort(key=lambda t: -t[3])
    occ = np.zeros((G, G), np.float32)
    placed, left = {}, []
    for key, isl, vs, _ar in prepared:
        if not vs:
            left.append(key)
            continue
        F = np.fft.rfft2(occ, s=(S, S))
        best = None
        for a, m in vs:
            h, w = m.shape
            corr = np.fft.irfft2(F * np.conj(np.fft.rfft2(m.astype(np.float32), s=(S, S))), s=(S, S))
            ok = corr[:G - h + 1, :G - w + 1] < 0.5
            if not ok.any():
                continue
            ys, xs = np.nonzero(ok)
            if strat == 1:      # fill columns left to right
                score = xs * (8 * G) + ys
            elif strat == 3:    # fill rows bottom to top
                score = ys * (8 * G) + xs
            else:
                score = np.maximum(xs + w, ys + h) * (8 * G) + (ys + xs)
            k = int(np.argmin(score))
            if best is None or score[k] < best[0]:
                best = (float(score[k]), a, m, int(xs[k]), int(ys[k]))
        if best is None:
            left.append(key)
            continue
        _s, a, m, gx, gy = best
        h, w = m.shape
        occ[gy:gy + h, gx:gx + w] = np.maximum(occ[gy:gy + h, gx:gx + w], m.astype(np.float32))
        placed[key] = ((gx + dp) * g, (gy + dp) * g, a)
    return placed, left


STRATS = (0, 1, 3, 2)


def pack_best(items, res, padding, angles, scale, G):
    """Try the placement strategies; first full fit wins, else the one that places most."""
    best = None
    for st in STRATS:
        pl, left = pack_tile(items, res, padding, angles, scale, G, st)
        if not left:
            return pl, left
        miss = sum(isl["area"] for k, isl in items if k in set(left))
        if best is None or miss < best[0]:
            best = (miss, pl, left)
    return best[1], best[2]

ROTATIONS = {
    "NONE": [0.0],
    "FLIP": [0.0, math.pi],
    "R90": [0.0, math.pi / 2, math.pi, 1.5 * math.pi],
    "FREE": [math.radians(a) for a in range(0, 360, 30)],
}


def fit_scale(items, res, padding, angles, s_lo, G_coarse=192, G_fine=384):
    """Largest uniform scale (px/m) at which all items fit one tile."""
    area = sum(isl["area"] * isl["mult"] ** 2 for _k, isl in items) or 1e-9
    hi = math.sqrt(0.97 * res * res / area)
    lo = max(min(s_lo, hi), 0.02 * hi)

    def fits(s, G):
        _pl, left = pack_best(items, res, padding, angles, s, G)
        return not left

    # the rectangle packing scale is a safe floor (shapes never need more than their box)
    for _ in range(12):
        if fits(lo, G_coarse):
            break
        lo *= 0.95
    a, b = lo, hi
    for _ in range(7):
        mid = 0.5 * (a + b)
        if fits(mid, G_coarse):
            a = mid
        else:
            b = mid
    s = a
    for _ in range(14):
        if fits(s, G_fine):
            break
        s *= 0.985
    return s
