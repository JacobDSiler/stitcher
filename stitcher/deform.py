"""Deformation analysis: how much, and in which direction, a character's surface is strained when
it is put through the extremes of its range of motion.

Pure numpy (no bpy) so it can be vendored anywhere. Pipeline:

  fit_humanoid   landmarks from the mesh -> a humanoid skeleton (T-pose, Z up)
  skin_weights   soft distance-based weights, top-4 bones per vertex, side aware (works on any
                 point set: loose shells, overlapping clothing layers, non-manifold input)
  pose_library   joint-limit poses (single-joint extremes in both directions, plus combined moves)
  skin           linear blend skinning of the rest mesh into a pose
  strain         per-triangle deformation gradient rest -> pose: principal stretches (sigma1 >= sigma2)
                 and the principal direction in the rest tangent plane
  analyse        accumulates the worst case over all poses into maps a retopologiser can use:
                 density multiplier, anisotropy, direction field (4-RoSy), bending

The strain is a function of the skinning weights, so the maps are an approximation of what a game
rig will do; they are meant to place density and loops (joints, shoulders, hips, spine), not to
replace a real rig. Nothing here depends on the Quadriflow / QuadWild back end.
"""
import math
import time

import numpy as np

from . import linalg

HUMANOID_BONES = [
    # name, parent, head(key), tail(key)  -- keys are landmark names filled in by fit_humanoid
    ("pelvis", None, "hip_c", "spine1"),
    ("spine1", "pelvis", "spine1", "spine2"),
    ("spine2", "spine1", "spine2", "chest"),
    ("chest", "spine2", "chest", "neck_base"),
    ("neck", "chest", "neck_base", "head_base"),
    ("head", "neck", "head_base", "head_top"),
]
SIDES = ("L", "R")          # L = +X, R = -X in the canonical frame (T-pose, Z up, front = -Y)


class Skeleton:
    """Bones in rest pose (canonical frame). joint pivot = bone head."""

    def __init__(self, bones, scale):
        self.names = [b[0] for b in bones]
        self.parent = [self.names.index(b[1]) if b[1] else -1 for b in bones]
        self.head = np.array([b[2] for b in bones], float)
        self.tail = np.array([b[3] for b in bones], float)
        self.side = [b[4] for b in bones]               # 0 centre, +1 left (+X), -1 right (-X)
        self.sigma = np.array([b[5] for b in bones], float)  # blend width at the bone's head
        self.scale = scale

    def index(self, name):
        return self.names.index(name)


# ---------------------------------------------------------------------------- canonical frame

def to_canonical(front=(0.0, -1.0, 0.0)):
    """3x3 rotation taking world coordinates to the canonical frame (front -> -Y, up stays +Z)."""
    f = np.array([front[0], front[1], 0.0], float)
    n = np.linalg.norm(f)
    f = f / n if n > 1e-9 else np.array([0.0, -1.0, 0.0])
    ang = math.atan2(f[1], f[0]) - math.atan2(-1.0, 0.0)       # rotate f onto -Y
    c, s = math.cos(-ang), math.sin(-ang)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------- skeleton fit

def fit_humanoid(V):
    """V: (n,3) vertices in the canonical frame (Z up, front -Y, T-pose, arms along X).
    Landmarks come from the mesh where it is measurable (height, arm line, hand tips, head top)
    and from standard proportions where it is not (legs under a skirt, hip joint)."""
    z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
    H = z1 - z0
    ax = np.abs(V[:, 0])
    xmax = float(ax.max())
    far = ax > 0.35 * H
    arm_z = float(np.median(V[far, 2])) if far.sum() > 20 else z0 + 0.78 * H
    # the arm line should be in the upper half of the body; guard against odd input
    if not (z0 + 0.6 * H < arm_z < z0 + 0.92 * H):
        arm_z = z0 + 0.78 * H
    sh_x = 0.11 * H
    hand_end = xmax if xmax > sh_x + 0.1 * H else sh_x + 0.4 * H
    el_x = sh_x + 0.45 * (hand_end - sh_x)
    wr_x = sh_x + 0.76 * (hand_end - sh_x)
    cy = 0.0
    lm = dict(
        hip_c=(0, cy, z0 + 0.515 * H),
        spine1=(0, cy, z0 + 0.60 * H),
        spine2=(0, cy, z0 + 0.69 * H),
        chest=(0, cy, arm_z - 0.012 * H),
        neck_base=(0, cy, arm_z + 0.03 * H),
        head_base=(0, cy, z1 - 0.135 * H),
        head_top=(0, cy, z1),
    )
    bones = []
    sg = 0.015 * H
    for name, par, h, t in HUMANOID_BONES:
        bones.append((name, par, lm[h], lm[t], 0, sg * (1.6 if name in ("spine1", "spine2", "chest") else 1.0)))
    for sd, sgn in (("L", 1.0), ("R", -1.0)):
        sh = (sgn * sh_x, cy, arm_z)
        el = (sgn * el_x, cy, arm_z)
        wr = (sgn * wr_x, cy, arm_z)
        he = (sgn * hand_end, cy, arm_z)
        bones.append(("upperarm." + sd, "chest", sh, el, int(sgn), sg * 1.8))
        bones.append(("forearm." + sd, "upperarm." + sd, el, wr, int(sgn), sg))
        bones.append(("hand." + sd, "forearm." + sd, wr, he, int(sgn), sg))
        hip = (sgn * 0.05 * H, cy, z0 + 0.515 * H)
        kn = (sgn * 0.05 * H, cy, z0 + 0.285 * H)
        an = (sgn * 0.05 * H, cy, z0 + 0.05 * H)
        to = (sgn * 0.05 * H, cy - 0.09 * H, z0 + 0.02 * H)
        bones.append(("thigh." + sd, "pelvis", hip, kn, int(sgn), sg * 2.0))
        bones.append(("shin." + sd, "thigh." + sd, kn, an, int(sgn), sg * 1.4))
        bones.append(("foot." + sd, "shin." + sd, an, to, int(sgn), sg))
    return Skeleton(bones, H)


# ---------------------------------------------------------------------------- garment-only fit

def fit_humanoid_garments(V):
    """Skeleton for a point set that is only CLOTHING (no head, hands or feet) and whose arms may hang
    in an A-pose. V in the canonical frame (Z up, front -Y).

    The sleeves give the arm line z = z0 + s*|x| (least squares over the outer half of the arm span).
    With standard proportions (shoulder joint 0.11 H out from the centre line and at 0.818 H high, arm
    length shoulder->wrist 0.33 H) that line fixes the stature H and the floor level, and everything
    else (hips, knees, spine, neck) follows from H. Works for T-pose (s ~ 0) too."""
    ax = np.abs(V[:, 0])
    xmax = float(ax.max())
    zs, xs = [], []
    for sgn in (1.0, -1.0):
        sel = sgn * V[:, 0] > 0.45 * xmax
        if sel.sum() < 30:
            continue
        x = sgn * V[sel, 0]
        z = V[sel, 2]
        edges = np.linspace(x.min(), x.max(), 9)
        for a, b in zip(edges[:-1], edges[1:]):
            m = (x >= a) & (x <= b)
            if m.sum() > 5:
                xs.append(float(x[m].mean()))
                zs.append(float(z[m].mean()))
    if len(xs) >= 4:
        s_, z0 = linalg.polyfit(xs, zs, 1)
    else:
        s_, z0 = 0.0, float(np.percentile(V[:, 2], 90)) * 0.9
    s_ = float(np.clip(s_, -1.8, 0.4))
    H = float(z0 / max(0.818 - 0.11 * s_, 0.3))
    H = float(np.clip(H, 0.6, 3.0))
    sh_x = 0.11 * H
    z_sh = z0 + s_ * sh_x
    z_f = z_sh - 0.818 * H                       # body floor level
    cy = 0.0
    d = np.array([1.0, 0.0, s_])
    d /= np.linalg.norm(d)
    lm = dict(
        hip_c=(0, cy, z_f + 0.515 * H), spine1=(0, cy, z_f + 0.60 * H), spine2=(0, cy, z_f + 0.69 * H),
        chest=(0, cy, z_sh - 0.012 * H), neck_base=(0, cy, z_sh + 0.03 * H),
        head_base=(0, cy, z_f + 0.865 * H), head_top=(0, cy, z_f + H),
    )
    bones = []
    sg = 0.015 * H
    for name, par, h, t in HUMANOID_BONES:
        bones.append((name, par, lm[h], lm[t], 0, sg * (1.6 if name in ("spine1", "spine2", "chest") else 1.0)))
    for sd, sgn in (("L", 1.0), ("R", -1.0)):
        dv = np.array([sgn * d[0], 0.0, d[2]])
        sh = np.array([sgn * sh_x, cy, z_sh])
        wr = sh + dv * 0.33 * H
        el = sh + dv * 0.33 * H * 0.55
        he = wr + dv * 0.09 * H
        bones.append(("upperarm." + sd, "chest", tuple(sh), tuple(el), int(sgn), sg * 1.8))
        bones.append(("forearm." + sd, "upperarm." + sd, tuple(el), tuple(wr), int(sgn), sg))
        bones.append(("hand." + sd, "forearm." + sd, tuple(wr), tuple(he), int(sgn), sg))
        hip = (sgn * 0.05 * H, cy, z_f + 0.515 * H)
        kn = (sgn * 0.05 * H, cy, z_f + 0.285 * H)
        an = (sgn * 0.05 * H, cy, z_f + 0.05 * H)
        to = (sgn * 0.05 * H, cy - 0.09 * H, z_f + 0.02 * H)
        bones.append(("thigh." + sd, "pelvis", hip, kn, int(sgn), sg * 2.0))
        bones.append(("shin." + sd, "thigh." + sd, kn, an, int(sgn), sg * 1.4))
        bones.append(("foot." + sd, "shin." + sd, an, to, int(sgn), sg))
    return Skeleton(bones, H)


# ---------------------------------------------------------------------------- body (avatar) fit

def fit_humanoid_body(V, G=None):
    """Skeleton fitted to a BODY mesh (the garment's avatar). V in the canonical frame (Z up, front -Y).
    Works for T- and A-pose: the arm direction is measured from the outer arm, the hip joint from
    where the legs separate (crotch), the rest from standard proportions of the measured stature."""
    z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
    H = z1 - z0
    ax = np.abs(V[:, 0])
    # crotch: highest slice level that still has an empty gap on the centre line
    crotch = z0 + 0.45 * H
    for zl in np.arange(z0 + 0.60 * H, z0 + 0.30 * H, -0.004 * H):
        sl = np.abs(V[:, 2] - zl) < 0.006 * H
        if sl.sum() > 20 and not np.any(ax[sl] < 0.012 * H):
            crotch = float(zl)
            break
    z_hip = crotch + 0.045 * H
    z_sh = z0 + 0.818 * H
    sh_x = 0.11 * H
    cy = 0.0
    lm = dict(
        hip_c=(0, cy, z_hip), spine1=(0, cy, z_hip + 0.085 * H), spine2=(0, cy, z_hip + 0.175 * H),
        chest=(0, cy, z_sh - 0.012 * H), neck_base=(0, cy, z_sh + 0.03 * H),
        head_base=(0, cy, z0 + 0.865 * H), head_top=(0, cy, z1),
    )
    bones = []
    sg = 0.015 * H
    for name, par, h, t in HUMANOID_BONES:
        bones.append((name, par, lm[h], lm[t], 0, sg * (1.6 if name in ("spine1", "spine2", "chest") else 1.0)))
    for sd, sgn in (("L", 1.0), ("R", -1.0)):
        sh = np.array([sgn * sh_x, cy, z_sh])
        # arm direction: from the shoulder to the centroid of the outer arm (hand and forearm)
        sel = sgn * V[:, 0] > 0.30 * H
        if sel.sum() <= 20:  # arms held close to the body: whatever is furthest out
            high = V[:, 2] > z0 + 0.33 * H
            sel = high & (sgn * V[:, 0] >= np.percentile(sgn * V[high, 0], 98))
        if sel.sum() > 3:
            c = V[sel].mean(0)
            d = np.array([c[0] - sh[0], 0.0, c[2] - sh[2]])
        else:
            d = np.array([sgn, 0.0, 0.0])
        if G is not None:
            # the garment may have been draped on a differently posed avatar: follow ITS sleeve
            gs = G[sgn * G[:, 0] > 0.20 * H]
            if len(gs) > 50:
                dist = np.linalg.norm(gs[:, [0, 2]] - sh[[0, 2]], axis=1)
                far = gs[dist >= np.percentile(dist, 92)]
                c = far.mean(0)
                dg = np.array([c[0] - sh[0], 0.0, c[2] - sh[2]])
                if np.linalg.norm(dg) > 0.12 * H:
                    d = dg
        d /= max(np.linalg.norm(d), 1e-9)
        wr = sh + d * 0.33 * H
        el = sh + d * 0.33 * H * 0.55
        he = wr + d * 0.09 * H
        bones.append(("upperarm." + sd, "chest", tuple(sh), tuple(el), int(sgn), sg * 1.8))
        bones.append(("forearm." + sd, "upperarm." + sd, tuple(el), tuple(wr), int(sgn), sg))
        bones.append(("hand." + sd, "forearm." + sd, tuple(wr), tuple(he), int(sgn), sg))
        hip = (sgn * 0.05 * H, cy, z_hip)
        kn = (sgn * 0.05 * H, cy, z0 + 0.553 * (z_hip - z0))
        an = (sgn * 0.05 * H, cy, z0 + 0.05 * H)
        to = (sgn * 0.05 * H, cy - 0.09 * H, z0 + 0.02 * H)
        bones.append(("thigh." + sd, "pelvis", hip, kn, int(sgn), sg * 2.0))
        bones.append(("shin." + sd, "thigh." + sd, kn, an, int(sgn), sg * 1.4))
        bones.append(("foot." + sd, "shin." + sd, an, to, int(sgn), sg))
    return Skeleton(bones, H)


# ---------------------------------------------------------------------------- skinning weights

def _seg_dist(P, a, b):
    ab = b - a
    L2 = float(ab @ ab) or 1e-12
    t = np.clip(((P - a) @ ab) / L2, 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def skin_weights(V, skel, k=4, chunk=200000):
    """Soft weights from distance to the bone segments. Returns idx (n,k) int, w (n,k) float.
    Weight_b ~ exp(-(d_b - d_min)^2 / 2 sigma_b^2): the nearest bone dominates and neighbouring
    bones blend in within about sigma of the joint. Limb bones are side-aware: a vertex on the
    other side of the body plane is penalised, so legs/arms do not grab each other's cloth."""
    n = len(V)
    B = len(skel.names)
    D = np.empty((n, B))
    for b in range(B):
        D[:, b] = _seg_dist(V, skel.head[b], skel.tail[b])
        sd = skel.side[b]
        if sd:
            # penalise vertices on the wrong side (more than a small margin past the mid plane)
            wrong = np.maximum(0.0, -sd * V[:, 0] - 0.01 * skel.scale)
            D[:, b] += 4.0 * wrong
    dmin = D.min(1, keepdims=True)
    W = np.exp(-((D - dmin) ** 2) / (2.0 * skel.sigma[None, :] ** 2))
    idx = np.argsort(-W, axis=1)[:, :k]
    w = np.take_along_axis(W, idx, 1)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return idx.astype(np.int32), w


# ---------------------------------------------------------------------------- poses

def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def pose_library():
    """List of (name, {bone: [(axis, degrees), ...]}) in the canonical frame. Angles are for the
    LEFT (+X) side; the right side is mirrored automatically for 'both' poses (L_/R_ prefixed
    names drive one side only). Signs: arm down = +Y rotation on the left side, forward = -Z,
    spine/neck forward = +X, hip flex = -X, knee flex = +X."""
    P = []

    def both(name, spec, one_sided=False):
        """spec: {bone_base: [(axis, deg)]} with sided bones given as 'upperarm' etc."""
        full = {}
        for bone, rots in spec.items():
            if bone in ("upperarm", "forearm", "hand", "thigh", "shin", "foot"):
                for sd, sgn in (("L", 1), ("R", -1)):
                    # mirror: rotations about X are the same on both sides; about Y and Z flip
                    mr = []
                    for ax, deg in rots:
                        mr.append((ax, deg if (ax == "x" or sgn == 1) else -deg))
                    full[bone + "." + sd] = mr
            else:
                full[bone] = rots
        P.append((name, full))

    for sgn, tag in ((1, ""), (-1, "-")):
        both("arms down" + tag, {"upperarm": [("y", sgn * 75)]})
        both("arms up" + tag, {"upperarm": [("y", -sgn * 110)]})
        both("arms forward" + tag, {"upperarm": [("z", -sgn * 90)]})
        both("arms back" + tag, {"upperarm": [("z", sgn * 45)]})
        both("arm twist" + tag, {"upperarm": [("x", sgn * 70)]})
        both("elbow flex" + tag, {"forearm": [("z", -sgn * 135)]} if sgn > 0 else {"forearm": [("z", 8)]})
        both("wrist flex" + tag, {"hand": [("y", sgn * 60)]})
        both("wrist side" + tag, {"hand": [("z", sgn * 30)]})
        both("forearm twist" + tag, {"forearm": [("x", sgn * 80)]})
        both("spine forward" + tag, {"spine1": [("x", sgn * 18)], "spine2": [("x", sgn * 22)],
                                     "chest": [("x", sgn * 20)]})
        both("spine side" + tag, {"spine1": [("y", sgn * 10)], "spine2": [("y", sgn * 12)],
                                  "chest": [("y", sgn * 10)]})
        both("spine twist" + tag, {"spine1": [("z", sgn * 14)], "spine2": [("z", sgn * 14)],
                                   "chest": [("z", sgn * 14)]})
        both("neck forward" + tag, {"neck": [("x", sgn * 25)], "head": [("x", sgn * 20)]})
        both("neck turn" + tag, {"neck": [("z", sgn * 40)], "head": [("z", sgn * 35)]})
        both("neck tilt" + tag, {"neck": [("y", sgn * 18)], "head": [("y", sgn * 15)]})
        both("hip flex" + tag, {"thigh": [("x", -sgn * 100)]} if sgn > 0 else {"thigh": [("x", 20)]})
        both("hip abduct" + tag, {"thigh": [("y", -sgn * 40)]})
        both("hip twist" + tag, {"thigh": [("z", sgn * 35)]})
    drop = {"arms down-", "arms up-", "arms forward-", "arms back-", "hip abduct-"}
    P[:] = [p for p in P if p[0] not in drop]
    both("hip adduct", {"thigh": [("y", 15)]})
    both("knee flex", {"shin": [("x", 135)]})
    both("ankle", {"foot": [("x", 30)]})
    both("ankle -", {"foot": [("x", -30)]})
    # combined moves (what a game rig actually does)
    both("crouch", {"thigh": [("x", -105)], "shin": [("x", 125)], "spine1": [("x", 12)], "spine2": [("x", 14)],
                    "chest": [("x", 12)], "foot": [("x", -25)], "upperarm": [("y", 60), ("z", -35)]})
    both("reach up lean", {"upperarm": [("y", -120)], "spine1": [("x", -8), ("y", 8)],
                           "spine2": [("x", -10), ("y", 10)], "chest": [("x", -8), ("y", 8)],
                           "forearm": [("z", -15)]})
    P.append(("run", {
        "thigh.L": [("x", -70)], "thigh.R": [("x", 25)], "shin.L": [("x", 40)], "shin.R": [("x", 100)],
        "upperarm.L": [("y", 65), ("z", 40)], "upperarm.R": [("y", -65), ("z", -45)],
        "forearm.L": [("z", -85)], "forearm.R": [("z", 85)],
        "spine1": [("z", 10), ("x", 6)], "spine2": [("z", 10), ("x", 6)], "chest": [("z", 12), ("x", 6)]}))
    P.append(("climb", {
        "thigh.L": [("x", -95), ("y", 15)], "shin.L": [("x", 110)], "thigh.R": [("x", 10)],
        "upperarm.L": [("y", -110), ("z", -20)], "upperarm.R": [("y", 80), ("z", -50)],
        "forearm.R": [("z", 100)], "spine1": [("y", 8)], "spine2": [("y", 10)], "chest": [("y", 10)]}))
    P.append(("sit", {
        "thigh.L": [("x", -92)], "thigh.R": [("x", -92)], "shin.L": [("x", 92)], "shin.R": [("x", 92)],
        "upperarm.L": [("y", 70), ("z", -30)], "upperarm.R": [("y", -70), ("z", 30)],
        "forearm.L": [("z", -60)], "forearm.R": [("z", 60)]}))
    return P


def pose_matrices(skel, spec):
    """(B,4,4) skinning matrices for a pose: FK with each bone rotating about its own head."""
    B = len(skel.names)
    M = np.tile(np.eye(4), (B, 1, 1))
    done = [False] * B
    order = []
    # parents before children (bones are declared parent-first, but do not rely on it)
    while len(order) < B:
        for b in range(B):
            if not done[b] and (skel.parent[b] < 0 or done[skel.parent[b]]):
                order.append(b)
                done[b] = True
    for b in order:
        R = np.eye(3)
        for ax, deg in spec.get(skel.names[b], []):
            R = _rot(ax, deg) @ R
        L = np.eye(4)
        L[:3, :3] = R
        L[:3, 3] = skel.head[b] - R @ skel.head[b]      # rotate about the head
        p = skel.parent[b]
        M[b] = (M[p] @ L) if p >= 0 else L
    return M


def skin(V, idx, w, M):
    """Linear blend skinning. V (n,3); idx,w (n,k); M (B,4,4)."""
    R = M[:, :3, :3]
    t = M[:, :3, 3]
    out = np.zeros_like(V)
    for j in range(idx.shape[1]):
        bj = idx[:, j]
        out += w[:, j:j + 1] * (np.einsum("nab,nb->na", R[bj], V) + t[bj])
    return out


# ---------------------------------------------------------------------------- strain

def _tri_frames(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = b - a, c - a
    l1 = np.linalg.norm(e1, axis=1)
    x = e1 / np.maximum(l1, 1e-20)[:, None]
    n = np.cross(e1, e2)
    nn = np.linalg.norm(n, axis=1)
    n = n / np.maximum(nn, 1e-20)[:, None]
    y = np.cross(n, x)
    col0 = np.stack([l1, np.zeros_like(l1)], 1)                  # e1 in the triangle frame
    col1 = np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)       # e2 in the triangle frame
    A = np.stack([col0, col1], 2)                                # columns are the edge vectors
    return A, x, y, nn * 0.5


def strain(V0, V1, F):
    """Returns (s1, s2, ang, area0, x0, y0): principal stretches (s1 >= s2) of the rest -> pose map
    per triangle, the angle (in the rest triangle's tangent frame, from its first edge) of the
    direction of the largest stretch, rest areas, and the rest frame axes."""
    A0, x0, y0, ar0 = _tri_frames(V0, F)
    A1, _x1, _y1, _ar1 = _tri_frames(V1, F)
    ok = np.abs(A0[:, 0, 0] * A0[:, 1, 1]) > 1e-20
    det0 = A0[:, 0, 0] * A0[:, 1, 1] - A0[:, 0, 1] * A0[:, 1, 0]
    inv = np.zeros_like(A0)
    inv[:, 0, 0] = A0[:, 1, 1] / np.where(ok, det0, 1)
    inv[:, 1, 1] = A0[:, 0, 0] / np.where(ok, det0, 1)
    inv[:, 0, 1] = -A0[:, 0, 1] / np.where(ok, det0, 1)
    inv[:, 1, 0] = -A0[:, 1, 0] / np.where(ok, det0, 1)
    Fm = np.einsum("nab,nbc->nac", A1, inv)             # deformation gradient (frame to frame)
    C = np.einsum("nba,nbc->nac", Fm, Fm)               # F^T F
    p, q, r = C[:, 0, 0], C[:, 0, 1], C[:, 1, 1]
    tr = p + r
    disc = np.sqrt(np.maximum((p - r) ** 2 / 4.0 + q * q, 0.0))
    l1 = tr / 2.0 + disc
    l2 = np.maximum(tr / 2.0 - disc, 1e-12)
    s1, s2 = np.sqrt(np.maximum(l1, 1e-12)), np.sqrt(l2)
    ang = 0.5 * np.arctan2(2.0 * q, p - r)              # eigenvector angle of the larger eigenvalue
    s1 = np.where(ok, s1, 1.0)
    s2 = np.where(ok, s2, 1.0)
    return s1, s2, ang, ar0, x0, y0


def face_adjacency(F):
    """Pairs of triangles sharing an edge (nm,2) plus the shared edge's vertex ids."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    code = key[:, 0].astype(np.int64) * (int(F.max()) + 1) + key[:, 1]
    order = np.argsort(code, kind="stable")
    code_s = code[order]
    same = np.nonzero((code_s[1:] == code_s[:-1]))[0]
    a = fid[order[same]]
    b = fid[order[same + 1]]
    keep = a != b
    return np.stack([a[keep], b[keep]], 1), key[order[same]][keep]


def _normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]


def bend_change(V0, V1, F, adj):
    """Per-face max change of the dihedral angle to a neighbour (radians)."""
    n0, n1 = _normals(V0, F), _normals(V1, F)
    a, b = adj[:, 0], adj[:, 1]
    d0 = np.arccos(np.clip((n0[a] * n0[b]).sum(1), -1, 1))
    d1 = np.arccos(np.clip((n1[a] * n1[b]).sum(1), -1, 1))
    d = np.abs(d1 - d0)
    out = np.zeros(len(F))
    np.maximum.at(out, a, d)
    np.maximum.at(out, b, d)
    return out


# ---------------------------------------------------------------------------- analysis

def analyse(V, F, poses=None, log=None, front=(0.0, -1.0, 0.0), fit=None):
    """V (n,3) world-space vertices, F (m,3) triangles. Returns a dict of per-face / per-vertex maps
    (in the ORIGINAL frame): 'density' (>=1), 'aniso' (>=1), 'dir' (m,3 unit vectors, the principal
    stretch direction accumulated as a cross field), 'strain', 'bend', plus the skeleton."""
    t0 = time.time()
    log = log or (lambda *a: None)
    Rc = to_canonical(front)
    Vc = V @ Rc.T
    skel = (fit or fit_humanoid)(Vc)
    idx, w = skin_weights(Vc, skel)
    t_w = time.time() - t0
    P = poses or pose_library()
    adj, _ = face_adjacency(F)
    m = len(F)
    smax = np.zeros(m)                  # worst log-stretch / compression
    amax = np.zeros(m)                  # worst anisotropy log(s1/s2)
    bmax = np.zeros(m)
    acc = np.zeros(m, complex)          # 4-RoSy accumulation of the principal direction
    best_an = np.zeros(m)               # the pose with the strongest anisotropy decides the direction
    best_ang = np.zeros(m)
    per_pose = []
    for name, spec in P:
        M = pose_matrices(skel, spec)
        V1 = skin(Vc, idx, w, M)
        s1, s2, ang, ar, x0, y0 = strain(Vc, V1, F)
        st = np.maximum(np.log(s1), -np.log(s2))
        an = np.log(s1) - np.log(s2)
        bd = bend_change(Vc, V1, F, adj)
        smax = np.maximum(smax, st)
        amax = np.maximum(amax, an)
        bmax = np.maximum(bmax, bd)
        acc += (an * np.exp(4j * ang))              # weight by anisotropy, 4-RoSy (a line + its normal)
        upd = an > best_an
        best_an = np.where(upd, an, best_an)
        best_ang = np.where(upd, ang, best_ang)
        per_pose.append((name, float(np.percentile(st, 99)), float(st.max())))
    t_s = time.time() - t0 - t_w
    # accumulated direction back to 3D (rest frame of each triangle), then to the original frame
    th = best_ang                                  # worst-case direction (the average washes out)
    _A, x0, y0, _ar = _tri_frames(Vc, F)
    d = np.cos(th)[:, None] * x0 + np.sin(th)[:, None] * y0
    dirw = d @ Rc                                  # canonical -> original
    conf = np.abs(acc) / np.maximum(amax * len(P), 1e-9)     # how consistent the direction is
    # triangles that straddle the two legs (a skirt or a pair of trousers between the thighs) are
    # torn apart by any hip pose: that is a rigging problem (extra bones / cloth), not something
    # topology can fix, so they are reported separately and kept out of the density map
    bridge = _leg_bridge(F, idx, w, skel, adj)
    # need: strain beyond `cap` is a tear, not a request for more quads; bending counts a little
    cap = math.log(3.0)
    need = np.minimum(smax, cap) / cap * 0.85 + np.minimum(bmax, 1.0) * 0.15
    need = np.clip(need, 0.0, 1.0)
    # loose cloth (far from the bone it is skinned to, e.g. a flared skirt) is driven by cloth
    # physics in a game, so skinning strain says little about it: scale its need down
    loose = _looseness(Vc, F, idx, w, skel)
    need *= np.clip(1.0 - 0.6 * (loose - 1.5), 0.25, 1.0)
    need[bridge] = 0.0
    nrm = need
    out = dict(skeleton=skel, weights=(idx, w), strain=smax, aniso=np.exp(amax), bend=bmax, need=nrm,
               bridge=bridge, loose=loose,
               dir=dirw, dir_conf=conf, dir_strength=best_an, per_pose=per_pose, seconds_weights=t_w, seconds_strain=t_s,
               poses=len(P))
    log("deform: %d poses on %d tris in %.1fs (weights %.1fs)" % (len(P), m, time.time() - t0, t_w))
    return out


_RADIUS = {"pelvis": .14, "spine1": .14, "spine2": .14, "chest": .14, "neck": .04, "head": .08,
           "upperarm": .045, "forearm": .04, "hand": .035, "thigh": .07, "shin": .05, "foot": .05}


def _looseness(V, F, idx, w, skel):
    """Distance of each face to its dominant bone, in units of that bone's expected limb radius."""
    dom = idx[np.arange(len(idx)), np.argmax(w, 1)]
    d = np.empty(len(V))
    for b in np.unique(dom):
        m = dom == b
        d[m] = _seg_dist(V[m], skel.head[b], skel.tail[b])
    rad = np.array([_RADIUS.get(n.split(".")[0], .06) for n in skel.names]) * skel.scale
    ratio = d / rad[dom]
    return ratio[F].mean(1)


def _leg_bridge(F, idx, w, skel, adj, dilate=2):
    """Faces whose corners are dominated by a left-leg bone and a right-leg bone."""
    side = np.zeros(len(skel.names), int)
    for i, n in enumerate(skel.names):
        if n.startswith(("thigh", "shin", "foot")):
            side[i] = 1 if n.endswith(".L") else -1
    dom = idx[np.arange(len(idx)), np.argmax(w, 1)]
    vs = side[dom]
    fs = vs[F]
    br = (fs.max(1) > 0) & (fs.min(1) < 0)
    for _ in range(dilate):
        nb = np.zeros(len(F), bool)
        nb[adj[:, 0]] |= br[adj[:, 1]]
        nb[adj[:, 1]] |= br[adj[:, 0]]
        br = br | nb
    return br


def smooth_face_values(F, vals, adj, iters=4):
    """Average a per-face scalar with its edge neighbours (stays inside shells)."""
    v = vals.copy()
    cnt = np.bincount(adj[:, 0], minlength=len(F)) + np.bincount(adj[:, 1], minlength=len(F))
    for _ in range(iters):
        s = np.bincount(adj[:, 0], v[adj[:, 1]], minlength=len(F)) + np.bincount(adj[:, 1], v[adj[:, 0]], minlength=len(F))
        v = 0.5 * v + 0.5 * np.where(cnt > 0, s / np.maximum(cnt, 1), v)
    return v


def density_multiplier(need, lo=1.0, hi=3.0, gamma=0.8):
    """0..1 need -> density multiplier between lo and hi (quad size scales as 1/sqrt)."""
    return lo + (hi - lo) * np.power(np.clip(need, 0.0, 1.0), gamma)
