"""Read any moving body as a simple skeleton. No bpy.

A body is only its points, frame by frame, whatever moves them. The plain skeleton
from ``deform`` is laid into it, with the painted weights of the body's own rig if
it has one, and each bone's movement is read back from the points it carries.
"""

import numpy as np

from .. import deform

LIMBS = "upperarm", "forearm", "hand", "thigh", "shin", "foot"


def facing(verts):
    """The 4x4 that turns a standing body to face -Y with its arms along X, its middle
    at the origin. Quarter turns only; heights stay as they are."""
    z = verts[:, 2]
    low, tall = z.min(), max(np.ptp(z), 1e-6)
    trunk = verts[(z > low + 0.52 * tall) & (z < low + 0.68 * tall), :2]
    middle = np.median(trunk if len(trunk) else verts[:, :2], axis=0)
    upper = np.abs(verts[z > low + 0.35 * tall, :2] - middle)
    across = 0 if np.percentile(upper[:, 0], 99) >= np.percentile(upper[:, 1], 99) else 1
    ahead = 1 - across
    toes = verts[z < low + 0.025 * tall, ahead]
    ankles = verts[(z > low + 0.05 * tall) & (z < low + 0.08 * tall), ahead]
    front = np.zeros(3)
    front[ahead] = -1.0
    if len(toes) and len(ankles):
        front[ahead] = np.sign((toes.min() + toes.max()) / 2 - (ankles.min() + ankles.max()) / 2) or -1.0
    out = np.eye(4)
    out[:3, :3] = deform.to_canonical(front)
    out[:3, 3] = -out[:3, :3] @ np.array([*middle, 0.0])
    return out


def adopt(skeleton, weight, painted, names, parents, heads, verts):
    """Take over the weights and joints of a rig. ``painted`` has a column per rig bone,
    ``heads`` where those bones start; all in the space of the skeleton. Returns the
    weights per plain bone, or None if the rig is not that of a person."""
    count = len(skeleton.names)
    total = painted.sum(0)
    used = np.nonzero(total > 1e-6)[0]
    if len(used) < 8:
        return None
    middle = (painted.T[used] @ verts) / total[used, None]
    far = np.empty((len(used), count))
    for b in range(count):
        far[:, b] = deform._seg_dist(middle, skeleton.head[b], skeleton.tail[b])
        if skeleton.side[b]:
            far[:, b] += 4 * np.maximum(0, -skeleton.side[b] * middle[:, 0] - 0.01 * skeleton.scale)
    kind = np.full(len(names), -1)
    kind[used] = far.argmin(1)
    for b in used:  # collar bones lie nearer the arm than the chest they belong to
        plain = names[b].lower()
        if "clav" in plain or "collar" in plain or ("shoulder" in plain and "arm" not in plain):
            kind[b] = skeleton.index("chest")
    out = np.zeros((len(verts), count))
    for b in used:
        out[:, kind[b]] += painted[:, b]
    for limb in LIMBS[:2] + LIMBS[3:5]:
        for side in "LR":
            if not (kind == skeleton.index(f"{limb}.{side}")).any():
                return None
    bare = out.sum(1) < 1e-3
    out[bare] = weight[bare]
    # Joints where the rig has them: the first bone of each kind down the chain
    for limb in LIMBS:
        for side in "LR":
            k = skeleton.index(f"{limb}.{side}")
            tops = [b for b in np.nonzero(kind == k)[0] if parents[b] < 0 or kind[parents[b]] != k]
            if not tops:
                continue
            top = max(tops, key=lambda b: total[b])
            if np.linalg.norm(heads[top] - skeleton.head[k]) < 0.12 * skeleton.scale:
                skeleton.head[k] = heads[top]
                above = skeleton.parent[k]
                if skeleton.side[above]:
                    skeleton.tail[above] = heads[top]
    return out / out.sum(1, keepdims=True)


def movement(before, after, weight, parents):
    """The 4x4 that best takes each bone's points from ``before`` to ``after``."""
    count = weight.shape[1]
    out = np.tile(np.eye(4), (count, 1, 1))
    bare = []
    for b in range(count):
        w = weight[:, b] ** 2
        on = w > 1e-4
        if on.sum() < 8:
            bare.append(b)
            continue
        w, p, q = w[on] / w[on].sum(), before[on], after[on]
        a, c = w @ p, w @ q
        u, _s, vt = np.linalg.svd((p - a).T @ ((q - c) * w[:, None]))
        flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T)) or 1.0])
        out[b, :3, :3] = vt.T @ flip @ u.T
        out[b, :3, 3] = c - out[b, :3, :3] @ a
    # A bone without points goes along with its neighbour. Often that is the pelvis,
    # and the skirt hangs from it
    for b in sorted(bare, reverse=True):
        child = next((c for c in range(count) if parents[c] == b and c not in bare), None)
        if child is not None:
            out[b] = out[child]
            bare.remove(b)
    for b in bare:
        if parents[b] >= 0:
            out[b] = out[parents[b]]
    return out


def _part(turn, share):
    """``share`` of a rotation."""
    angle = np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1))
    if angle < 1e-7:
        return np.eye(3)
    if angle > np.pi - 1e-3:
        values, vectors = np.linalg.eigh((turn + turn.T) / 2)
        axis = vectors[:, int(np.argmax(values))]
    else:
        axis = np.array([turn[2, 1] - turn[1, 2], turn[0, 2] - turn[2, 0], turn[1, 0] - turn[0, 1]])
        axis = axis / (2 * np.sin(angle))
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = angle * share
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def between(change, heads, parents, share):
    """``share`` of the way into a pose, each joint turning by itself."""
    out = np.tile(np.eye(4), (len(change), 1, 1))
    for b, p in enumerate(parents):
        goal = change[b, :3, :3] @ heads[b] + change[b, :3, 3]
        if p < 0:
            turn, at = _part(change[b, :3, :3], share), heads[b] + (goal - heads[b]) * share
        else:
            up = change[p]
            turn = out[p, :3, :3] @ _part(up[:3, :3].T @ change[b, :3, :3], share)
            slip = up[:3, :3].T @ (goal - up[:3, 3]) - heads[b]
            at = out[p, :3, :3] @ (heads[b] + slip * share) + out[p, :3, 3]
        out[b, :3, :3] = turn
        out[b, :3, 3] = at - turn @ heads[b]
    return out
